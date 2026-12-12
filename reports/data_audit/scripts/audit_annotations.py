"""Audit source annotations against decoded image dimensions and collect review candidates."""

import argparse
import configparser
import csv
import gzip
import hashlib
import heapq
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scan_images import DATA, PROJECT, REPORT, STATS, groups

sys.path.insert(0, str(PROJECT))
from audit_datasets import iter_json_array

ISSUES = REPORT / "issues"
BDD_MAP = {"person": "pedestrian", "motor": "motorcycle", "car": "car", "bus": "bus", "truck": "truck"}
BDD_CLASSES = set(BDD_MAP) | {"rider", "bike", "train", "traffic light", "traffic sign", "lane", "drivable area"}
BDD_TRACK_CLASSES = {"pedestrian", "rider", "other person", "car", "bus", "truck", "train",
                     "trailer", "other vehicle", "motorcycle", "bicycle"}
VIS_NAMES = dict(enumerate(("ignored regions", "pedestrian", "people", "bicycle", "car", "van",
                            "truck", "tricycle", "awning-tricycle", "bus", "motor", "others")))
VIS_MAP = {1: "pedestrian", 4: "car", 6: "truck", 9: "bus", 10: "motorcycle"}
MOT_NAMES = dict(enumerate(("pedestrian", "person on vehicle", "car", "bicycle", "motorbike",
                            "non-motorized vehicle", "static person", "distractor", "occluder",
                            "occluder on the ground", "occluder full", "reflection", "crowd"), 1))
BIN_EDGES = (1, 2, 4, 8, 16, 32, 64, 96, 128, 256, 512, 1024, 2048, 4096)
SEVERITY = {
    "zero_byte_image": "HIGH", "decode_failed": "HIGH", "missing_jpeg_end_marker": "HIGH",
    "image_read_error": "HIGH", "annotation_parse_error": "HIGH", "zero_byte_annotation": "MEDIUM",
    "missing_annotation": "HIGH", "missing_image": "HIGH", "duplicate_image_record": "HIGH",
    "bad_class": "HIGH", "missing_class": "HIGH", "missing_box": "HIGH",
    "non_finite_box": "HIGH", "invalid_coordinate": "HIGH", "zero_side": "HIGH",
    "negative_side": "HIGH", "fully_outside": "HIGH", "partially_outside": "MEDIUM",
    "duplicate_geometry": "MEDIUM", "duplicate_id": "HIGH", "iou_ge_0_95": "MEDIUM",
    "unusual_box_size": "MEDIUM", "possible_normalized_box": "MEDIUM",
    "unexpected_flag": "MEDIUM", "seq_metadata_mismatch": "HIGH", "duplicate_filename": "MEDIUM",
}


def relative(path):
    return path.relative_to(PROJECT).as_posix() if isinstance(path, Path) else path


def json_lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def csv_rows(path, width, audit):
    if not path.stat().st_size:
        audit.issue("zero_byte_annotation", annotation=path)
    with path.open(encoding="utf-8-sig", newline="") as source:
        for number, row in enumerate(csv.reader(source), 1):
            if row and row[-1] == "":
                row.pop()
            if not row:
                continue
            if len(row) != width:
                audit.issue("annotation_parse_error", annotation=path, aid=number, detail=repr(row))
                continue
            yield number, row


def as_int(value):
    number = float(value)
    if not number.is_integer():
        raise ValueError(f"not an integer: {value}")
    return int(number)


def xywh(values):
    x, y, w, h = map(float, values)
    return x, y, x + w, y + h


class Audit:
    def __init__(self, dataset, component, split, folder, images, writer):
        self.dataset, self.component, self.split, self.folder = dataset, component, split, folder
        self.images, self.writer = images, writer
        self.seen = set()
        self.totals, self.items, self.classes, self.class_images = Counter(), Counter(), Counter(), Counter()
        self.targets, self.target_images, self.flags, self.non_box = Counter(), Counter(), Counter(), Counter()
        self.resolution, self.density, self.sizes = Counter(), Counter(), Counter()
        self.hist = {key: np.zeros(len(BIN_EDGES) + 1, dtype=np.int64)
                     for key in ("width", "height", "sqrt_area", "aspect_ratio_times_8")}
        self.examples = {}
        self.sequence_stats = {}
        self.sample_groups = defaultdict(list)
        self.file_paths = set()

    def issue(self, kind, image="", annotation="", aid="", detail=""):
        self.items[kind] += 1
        row = [self.dataset, self.component, self.split, relative(image), Path(image).stem if image else "",
               relative(annotation), aid, kind, SEVERITY[kind], detail]
        self.writer.writerow(row)
        examples = self.examples.setdefault(kind, [])
        if len(examples) < 6:
            examples.append(row[3:])

    def name(self, value):
        if self.dataset == "BDD100K":
            return str(value)
        return (VIS_NAMES if self.dataset == "VisDrone2019" else MOT_NAMES).get(value, "undefined")

    def mapping(self, value):
        if self.dataset == "BDD100K":
            if self.component == "MOT" and value in ("pedestrian", "motorcycle"):
                return value
            return BDD_MAP.get(value)
        if self.dataset == "VisDrone2019":
            return VIS_MAP.get(value)
        return "pedestrian" if value == 1 else None

    def metadata(self, image, annotation):
        self.totals["annotation_records"] += 1
        if image in self.seen:
            self.issue("duplicate_image_record", image, annotation)
        self.seen.add(image)
        if image not in self.images:
            self.issue("missing_image", image, annotation)
        return self.images.get(image, {}).get("wh")

    def frame(self, image, annotation, objects, tags=(), unique_ids=False):
        dimensions = self.metadata(image, annotation)
        values, labels, excluded, ids = [], [], [], []
        current_flags = set()
        seen_ids = set()
        for aid, label, coords, ignored, attrs, entity in objects:
            self.totals["box_rows"] += 1
            self.classes[str(label)] += 1
            if label is None:
                self.issue("missing_class", image, annotation, aid)
            elif not self.valid_class(label):
                self.issue("bad_class", image, annotation, aid, str(label))
            if unique_ids and entity is not None and entity in seen_ids:
                self.issue("duplicate_id", image, annotation, aid, str(entity))
            if entity is not None:
                seen_ids.add(entity)
            for field, value in attrs.items():
                self.flags[f"{field}={value}"] += 1
                if (field in {"occlusion", "truncation"} and value > 0
                    or field == "occluded" and value is True
                    or field == "visibility_flag" and value == "below_0.5"):
                    current_flags.add("occluded" if field != "truncation" else "truncated")
            if ignored:
                self.totals["ignored_box_rows"] += 1
            mapped = self.mapping(label) if not ignored else None
            if mapped:
                self.targets[mapped] += 1
            values.append(coords)
            labels.append(label)
            excluded.append(ignored)
            ids.append(aid)
        self.class_images.update({str(value) for value in labels})
        positive = {self.mapping(label) for label, ignore in zip(labels, excluded) if not ignore} - {None}
        self.target_images.update(positive)
        self.totals["images_without_target"] += not positive
        self.totals["images_with_zero_boxes"] += not values
        n = sum(not x for x in excluded)
        self.density[str(n)] += 1
        if not values:
            self.candidate(image, annotation, [], n, dimensions, {*tags, "empty"})
            return
        array = np.asarray(values, dtype=np.float64)
        start_issue_count = sum(self.items.values())
        events, size_strata = self.geometry(array, ids, labels, excluded, image, annotation, dimensions)
        if sum(self.items.values()) > start_issue_count:
            current_flags.update(events)
        self.candidate(image, annotation, list(zip(ids, labels, values, excluded)), n, dimensions,
                       {*tags, *current_flags, *positive, *size_strata} | ({"ignore"} if any(excluded) else set()))

    def valid_class(self, label):
        if self.dataset == "BDD100K":
            return label in (BDD_CLASSES if self.component == "DET" else BDD_TRACK_CLASSES)
        return label in (VIS_NAMES if self.dataset == "VisDrone2019" else MOT_NAMES)

    def geometry(self, array, ids, labels, excluded, image, annotation, dimensions):
        events = set()
        finite = np.isfinite(array).all(axis=1)
        with np.errstate(invalid="ignore"):
            sides = array[:, 2:] - array[:, :2]
            zero = finite & (sides == 0).any(axis=1)
            negative = finite & (sides < 0).any(axis=1)
        valid = finite & (sides > 0).all(axis=1)
        masks = {"non_finite_box": ~finite, "zero_side": zero, "negative_side": negative}
        if dimensions:
            width, height = dimensions
            outside = valid & ((array[:, 2:] <= 0).any(axis=1) | (array[:, :2] >= dimensions).any(axis=1))
            partly = valid & ~outside & ((array[:, :2] < 0).any(axis=1) | (array[:, 2:] > dimensions).any(axis=1))
            masks.update(fully_outside=outside, partially_outside=partly)
            self.totals["boxes_with_image_dimensions"] += len(array)
            ratio = np.divide(np.maximum(*sides.T), np.minimum(*sides.T),
                              where=valid, out=np.zeros(len(array)))
            masks["unusual_box_size"] = valid & ((sides.min(axis=1) < 1) | (ratio > 12)
                                                 | (sides.prod(axis=1) > .9 * width * height))
            masks["possible_normalized_box"] = valid & (array >= 0).all(axis=1) & (array <= 1).all(axis=1)
        for kind, mask in masks.items():
            for index in np.flatnonzero(mask):
                self.issue(kind, image, annotation, ids[index], str(array[index].tolist()))
                events.add(kind)
        positive = np.flatnonzero(valid & ~np.asarray(excluded))
        self.totals["positive_geometry_rows"] += len(positive)
        sizes = set()
        if len(positive):
            w, h = sides[positive].T
            area = w * h
            small = int(np.count_nonzero(area < 32**2))
            large = int(np.count_nonzero(area >= 96**2))
            for key, count in (("small", small), ("medium", len(area) - small - large), ("large", large)):
                self.sizes[key] += count
                if count:
                    sizes.add(key + "_box")
            for key, numbers in zip(self.hist, (w, h, np.sqrt(area), (w / h) * 8)):
                self.hist[key] += np.bincount(np.searchsorted(BIN_EDGES, numbers, side="right"),
                                             minlength=len(BIN_EDGES) + 1)
        self.overlap(array, valid, excluded, ids, labels, image, annotation, events)
        return events, sizes

    def overlap(self, array, valid, excluded, ids, labels, image, annotation, events):
        indexes = np.flatnonzero(valid)
        if len(indexes) < 2:
            return
        geometry = {}
        for index in indexes:
            key = tuple(array[index])
            if key in geometry:
                other = geometry[key]
                self.issue("duplicate_geometry", image, annotation, ids[index],
                           f"other={ids[other]}; classes={labels[index]}/{labels[other]}; ignore={excluded[index]}/{excluded[other]}")
                events.add("duplicate_geometry")
            else:
                geometry[key] = index
        # Order by x. Any pair with IoU >= .95 has very similar x extents.
        ordered = indexes[np.argsort(array[indexes, 0])]
        a = array[ordered]
        right = np.searchsorted(a[:, 0], a[:, 0] + .051 * (a[:, 2] - a[:, 0]), side="right")
        counts = right - np.arange(len(a)) - 1
        if not counts.any():
            return
        i = np.repeat(np.arange(len(a)), counts)
        j = i + np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts) + 1
        sizes = a[:, 2:] - a[:, :2]
        intersection = np.maximum(0, np.minimum(a[i, 2:], a[j, 2:]) - np.maximum(a[i, :2], a[j, :2])).prod(axis=1)
        area = sizes.prod(axis=1)
        ious = intersection / (area[i] + area[j] - intersection)
        for k in np.flatnonzero(ious >= .95):
            first, second = ordered[i[k]], ordered[j[k]]
            self.issue("iou_ge_0_95", image, annotation, ids[second],
                       f"other={ids[first]}; IoU={ious[k]:.6f}; classes={labels[first]}/{labels[second]}; ignore={excluded[first]}/{excluded[second]}")
            events.add("iou_ge_0_95")

    def candidate(self, image, annotation, rows, count, dimensions, tags):
        if not dimensions or (self.component != "DET" and self.dataset != "MOT20"):
            return
        if self.dataset == "MOT20":
            low, high = 70, 180
        elif self.dataset == "VisDrone2019":
            low, high = 15, 65
        else:
            low, high = 6, 22
        tags.add("low_density" if count < low else "high_density" if count >= high else "medium_density")
        if self.dataset == "MOT20":
            tags.add(Path(image).parent.parent.name)
        tags.add("random")
        priority = -int.from_bytes(hashlib.blake2b(f"125/{image}".encode(), digest_size=8).digest())
        payload = [image, relative(annotation), rows, sorted(tags), dimensions, count]
        for tag in tags:
            heap = self.sample_groups[tag]
            item = (priority, image, payload)
            if len(heap) < 30:
                heapq.heappush(heap, item)
            elif item[:2] > heap[0][:2]:
                heapq.heapreplace(heap, item)

    def finish(self, public_gt):
        names = Counter()
        for image, row in self.images.items():
            scope = Path(image).parent.as_posix() if self.component == "MOT" else ""
            key = scope, Path(image).name
            if names[key]:
                self.issue("duplicate_filename", image)
            names[key] += 1
            self.totals["zero_byte_images"] += row.get("bytes") == 0
            self.totals["image_bytes"] += row.get("bytes", 0)
            if "error" in row:
                self.issue(row["error"], image, detail=row.get("detail", ""))
            if "wh" in row:
                self.resolution["x".join(map(str, row["wh"]))] += 1
            if public_gt and image not in self.seen:
                self.issue("missing_annotation", image, detail="No frame/image annotation record")
        candidates = {}
        for tag, heap in self.sample_groups.items():
            candidates[tag] = [data for _, _, data in sorted(heap, reverse=True)]
        key = f"{self.dataset}_{self.component}_{self.split}"
        if candidates:
            (STATS / f"candidates_{key}.json").write_text(json.dumps(candidates, separators=(",", ":")), encoding="utf-8")
        return dict(images=len(self.images), public_gt=public_gt, annotation_files=sorted(self.file_paths),
                    counts=dict(self.totals), problems=dict(self.items), examples=self.examples,
                    source_classes={k: dict(name=self.name(k if self.dataset == "BDD100K" else int(k)) if k != "None" else "missing",
                                             boxes=v, images=self.class_images[k])
                                    for k, v in self.classes.items()},
                    target_boxes=dict(self.targets), images_by_target=dict(self.target_images),
                    non_box_labels=dict(self.non_box), flags=dict(self.flags), image_dimensions=dict(self.resolution),
                    density_non_ignore_boxes=dict(self.density), positive_sizes=dict(self.sizes),
                    histogram_edges=BIN_EDGES, histograms={k: v.tolist() for k, v in self.hist.items()},
                    sequence_stats=self.sequence_stats)


def read_bdd(audit):
    if audit.split == "test":
        return False
    if audit.component == "DET":
        locations = list((DATA / "BDD100K" / audit.split / "annotations").glob("*.json"))
    else:
        locations = list((DATA / "BDD100K/MOT/bdd100k/labels/box_track_20" / audit.split).glob("*.json"))
    for path in sorted(locations):
        audit.file_paths.add(relative(path))
        try:
            for record in iter_json_array(path):
                folder = audit.folder if audit.component == "DET" else audit.folder / path.stem
                image = relative(folder / Path(record["name"]).name)
                objects = []
                for number, label in enumerate(record.get("labels", ()), 1):
                    source_class = label.get("category")
                    aid = f"{number}:{label.get('id', '')}"
                    if "box2d" not in label:
                        audit.non_box[str(source_class)] += 1
                        if source_class not in ("lane", "drivable area"):
                            audit.issue("missing_box", image, path, aid, str(source_class))
                        continue
                    box = label["box2d"]
                    try:
                        coords = tuple(float(box[key]) for key in ("x1", "y1", "x2", "y2"))
                    except (KeyError, TypeError, ValueError):
                        audit.issue("invalid_coordinate", image, path, aid, repr(box))
                        coords = (math.nan,) * 4
                    attrs = label.get("attributes", {})
                    objects.append((aid, source_class, coords, bool(attrs.get("ignore") or attrs.get("crowd")),
                                    attrs, label.get("id")))
                tags = set(record.get("attributes", {}).values()) if audit.component == "DET" else ()
                audit.frame(image, path, objects, tags, unique_ids=True)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            audit.issue("annotation_parse_error", annotation=path, detail=str(exc))
    return audit.split in ("train", "val")


def read_vis(audit):
    folder = audit.folder.parent / "annotations"
    for path in sorted(folder.glob("*.txt")):
        audit.file_paths.add(relative(path))
        frames = defaultdict(list)
        tracking = audit.component == "MOT"
        if not tracking:
            frames[relative(audit.folder / f"{path.stem}.jpg")] = []
        for number, row in csv_rows(path, 10 if tracking else 8, audit):
            try:
                if tracking:
                    frame, entity = map(as_int, row[:2])
                    image = relative(audit.folder / path.stem / f"{frame:07d}.jpg")
                    row = row[2:]
                else:
                    image = relative(audit.folder / f"{path.stem}.jpg")
                    entity = None
                score, label, trunc, occ = map(as_int, row[4:])
                if score not in (0, 1) or trunc not in (0, 1, 2) or occ not in (0, 1, 2):
                    audit.issue("unexpected_flag", image, path, number, repr(row[4:]))
                frames[image].append((number, label, xywh(row[:4]), score == 0 or label in (0, 11),
                                      {"score": score, "truncation": trunc, "occlusion": occ},
                                      entity if entity and score else None))
            except (ValueError, OverflowError) as exc:
                audit.issue("annotation_parse_error", annotation=path, aid=number, detail=str(exc))
        if tracking:
            prefix = relative(audit.folder / path.stem) + "/"
            present = sum(key.startswith(prefix) for key in audit.images)
            audit.sequence_stats[path.stem] = dict(frames=present, frames_with_rows=len(frames))
            # In sequence-based TXT, a frame can have zero rows.
            for key in audit.images:
                if key.startswith(prefix):
                    frames.setdefault(key, [])
        for image, objects in frames.items():
            audit.frame(image, path, objects, unique_ids=tracking)
    return audit.split != "test-challenge"


def read_mot20(audit):
    for sequence in sorted(p for p in audit.folder.iterdir() if p.is_dir()):
        ini = sequence / "seqinfo.ini"
        config = configparser.ConfigParser()
        config.read(ini, encoding="utf-8-sig")
        meta = config["Sequence"]
        image_dir = sequence / meta["imDir"]
        paths = {key: row for key, row in audit.images.items()
                 if key.startswith(relative(image_dir) + "/")}
        expected = {relative(image_dir / f"{i:06d}{meta['imExt']}")
                    for i in range(1, meta.getint("seqLength") + 1)}
        wh = [meta.getint("imWidth"), meta.getint("imHeight")]
        audit.sequence_stats[sequence.name] = {"frames": len(paths), "expected_frames": len(expected),
                                               "dimensions": wh, "fps": meta.getint("frameRate")}
        for image in sorted(paths.keys() ^ expected):
            audit.issue("seq_metadata_mismatch", image, ini, detail="Frame set differs from seqLength")
        for image, row in paths.items():
            if row.get("wh") not in (None, wh):
                audit.issue("seq_metadata_mismatch", image, ini, detail=f"decoded {row['wh']} vs {wh}")
        det = sequence / "det/det.txt"
        for line, row in csv_rows(det, 10, audit):
            try:
                frame = as_int(row[0])
                numbers = [float(value) for value in row]
                if not all(map(math.isfinite, numbers)):
                    raise ValueError("non-finite detection field")
                audit.totals["public_detector_rows"] += 1
                image = relative(image_dir / f"{frame:06d}{meta['imExt']}")
                if image not in paths:
                    audit.issue("missing_image", image, det, line, "Detector proposal")
            except (ValueError, OverflowError) as exc:
                audit.issue("annotation_parse_error", annotation=det, aid=line, detail=str(exc))
        gt = sequence / "gt/gt.txt"
        if not gt.is_file():
            continue
        audit.file_paths.add(relative(gt))
        frames = defaultdict(list)
        sequence_classes = Counter()
        for line, row in csv_rows(gt, 9, audit):
            try:
                frame, entity = map(as_int, row[:2])
                mark, label = map(as_int, row[6:8])
                visibility = float(row[8])
                image = relative(image_dir / f"{frame:06d}{meta['imExt']}")
                if mark not in (0, 1) or not 0 <= visibility <= 1:
                    audit.issue("unexpected_flag", image, gt, line, repr(row[6:]))
                visibility_band = math.floor(visibility * 10) if math.isfinite(visibility) else "non_finite"
                x1, y1, x2, y2 = xywh(row[2:6])
                # MOT20 documents one-based image coordinates.
                coords = (x1 - 1, y1 - 1, x2 - 1, y2 - 1)
                frames[image].append((f"{line}:{entity}", label, coords, mark == 0 or label != 1,
                                      {"mark": mark, "visibility_band": visibility_band,
                                       "visibility_flag": "below_0.5" if visibility < .5 else "at_least_0.5"}, entity))
                sequence_classes[str(label)] += 1
            except (ValueError, OverflowError) as exc:
                audit.issue("annotation_parse_error", annotation=gt, aid=line, detail=str(exc))
        stats = audit.sequence_stats[sequence.name]
        stats.update({"frames_with_rows": len(frames), "class_boxes": sequence_classes})
        for image in sorted(paths.keys() | frames.keys()):
            audit.frame(image, gt, frames.get(image, ()), unique_ids=True,
                        tags=("night",) if sequence.name in ("MOT20-03", "MOT20-05") else ("indoor",))
    return audit.split == "train"


def audit_split(dataset, component, split, root):
    key = f"{dataset}_{component}_{split}"
    images = {row["path"]: row for row in json_lines(STATS / f"images_{key}.jsonl.gz")}
    with (ISSUES / f"{key}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("dataset", "component", "split", "image_path", "image_id", "annotation_path",
                         "annotation_id", "issue", "severity", "detail"))
        audit = Audit(dataset, component, split, root, images, writer)
        public_gt = {"BDD100K": read_bdd, "VisDrone2019": read_vis, "MOT20": read_mot20}[dataset](audit)
        result = audit.finish(public_gt)
    (STATS / f"annotations_{key}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{key}: {result['images']} images, {result['counts'].get('box_rows', 0)} GT rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("core", "supplemental", "all"), default="all")
    parser.add_argument("--only", help="Substring matching dataset_component_split")
    parser.add_argument("--reuse", action="store_true", help="Skip completed annotation statistics")
    args = parser.parse_args()
    ISSUES.mkdir(parents=True, exist_ok=True)
    for dataset, component, split, root in groups():
        key = f"{dataset}_{component}_{split}"
        is_core = component == "DET" or dataset == "MOT20"
        if args.scope != "all" and (args.scope == "core") != is_core:
            continue
        if args.only and args.only not in key:
            continue
        if args.reuse and (STATS / f"annotations_{key}.json").is_file():
            continue
        audit_split(dataset, component, split, root)


if __name__ == "__main__":
    main()
