"""Build, audit and verify the independent MOT20 S5 Kaggle release."""

import argparse
import base64
from collections import Counter, defaultdict
from configparser import ConfigParser
import gzip
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import shutil
from statistics import mean, median
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import numpy as np
from PIL import Image, ImageDraw

from detection_data.dataset import DetectionDataset, annotation_record, detection_collate, manifest_rows
from detection_data.prepare import BUCKETS, annotation_state, encode, shape_error, write_csv, write_json
from detection_data.sources import BDD, CLASSES, OUTPUT, ROOT, SPLITS, VIS
from kaggle_baselines.data import GROUPS, METADATA, RELEASE, selected_rows
from kaggle_baselines.tools.restore_mot20_annotations import restore, sha256

SLUG = "traffic-detection-mot20-s5"
DATASET = "mot20"
MODEL = "fasterrcnn_resnet50_fpn"
SEQUENCES = {
    "MOT20-03": ("train", 2405, 481), "MOT20-05": ("train", 3315, 663),
    "MOT20-01": ("val", 429, 86), "MOT20-02": ("val", 2782, 557),
}
NAMES = dict(enumerate((
    "pedestrian", "person on vehicle", "car", "bicycle", "motorbike", "non motorized vehicle",
    "static person", "distractor", "occluder", "occluder on the ground", "occluder full",
    "reflection", "crowd",
), 1))
DISTRACTOR = {2, 7, 8, 12}
REGION = {9, 10, 11, 13}
PAPER = "https://arxiv.org/abs/2003.09003"
BENCHMARK = "https://motchallenge.net/data/MOT20/"
LICENSE = "https://creativecommons.org/licenses/by-nc-sa/3.0/"
NUMERIC_BASE = 20_000_000
CHECKS = "checksums/dataset_integrity.json"
LOG_FIELDS = ("sequence", "frame", "line", "action", "reason", "raw_source")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def p04_reference(root):
    lock = root / "build_manifest.json"
    require(sha256(lock) == RELEASE, "Local P04 does not match the approved release")
    hashes = load_json(lock)["sha256"]
    for name in METADATA[1:]:
        require(sha256(root / name) == hashes[name], f"P04 SHA-256 differs: {name}")
    mapping = load_json(root / "class_mapping.json")
    require(mapping == json.loads(json.dumps(dict(classes=dict(enumerate(CLASSES)), bdd100k=BDD,
                                                   visdrone2019=VIS))), "P04 class mapping differs")
    rows = [row for dataset, splits in SPLITS.items() for split in splits
            for row in (selected_rows(root, dataset, split) if (dataset, split) in GROUPS
                        else manifest_rows(dataset, split, root))]
    # Also compare against excluded train rows, which remain available in the locked manifest.
    rows += [row for dataset, split in GROUPS for row in manifest_rows(dataset, split, root)
             if not row["included_in_split"]]
    for dataset, splits in SPLITS.items():
        for split in splits:
            name = f"{dataset}/manifests/{split}.jsonl"
            require(sha256(root / name) == hashes[name], f"P04 manifest SHA-256 differs: {name}")
    pins = load_json(ROOT / "kaggle_baselines/migration/source_pins.json")
    source_pins = {}
    for name, expected in pins["v2"]["files"].items():
        blob = (ROOT / name).read_bytes()
        source_pins[name] = ("byte_match" if hashlib.sha256(blob).hexdigest() == expected else
                             "normalized_lf_match" if hashlib.sha256(blob.replace(b"\r\n", b"\n")).hexdigest() == expected
                             else "different_local_source")
    return mapping, rows, dict(release_sha256=RELEASE, locked_metadata_files=len(METADATA),
                               sha256={name: hashes[name] for name in METADATA[1:]},
                               kaggle_v2_archive_sha256=pins["v2"]["archive_sha256"],
                               local_vs_kaggle_v2_pins=source_pins, live_kaggle_mount="not_verified")


def inventory(raw):
    sequences = {}
    for name, (_, frames, expected) in SEQUENCES.items():
        directory = raw / "train" / name
        ini = directory / "seqinfo.ini"
        settings = ConfigParser()
        with ini.open(encoding="utf-8-sig") as stream:
            settings.read_file(stream)
        info = settings["Sequence"]
        require(info["name"] == name and info.getint("seqLength") == frames
                and info["imExt"].lower() == ".jpg", f"Unexpected metadata for {name}")
        img_dir = directory / info["imDir"]
        paths = {int(path.stem): path for path in sorted(img_dir.glob("*.jpg"))
                 if path.stem.isascii() and path.stem.isdecimal()
                 and path.stem == f"{int(path.stem):06d}"}
        selected = range(1, frames + 1, 5)
        require(len(selected) == expected, f"Unexpected S5 schedule for {name}")
        gt = directory / "gt" / "gt.txt"
        sequences[name] = dict(frames=frames, selected=selected, images=paths,
                               width=info.getint("imWidth"), height=info.getint("imHeight"),
                               fps=info.getint("frameRate"), gt=gt, ini=ini)
    return sequences


def event(log, name, frame, line, action, reason, raw=""):
    log.append(dict(sequence=name, frame=frame, line=line, action=action, reason=reason, raw_source=raw))


def read_gt(sequence, info, log):
    groups = defaultdict(list)
    layout = Counter()
    with info["gt"].open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            raw = line.strip().split(",")
            try:
                frame = int(raw[0])
                require(1 <= frame <= info["frames"], "invalid_frame_id")
            except ValueError:
                event(log, sequence, "", number, "fatal", "invalid_frame_id", line.strip())
                continue
            layout["original_gt_rows"] += 1
            if frame not in info["images"]:
                layout["missing_image_gt_rows"] += 1
                if frame not in info["selected"]:
                    event(log, sequence, frame, number, "fatal", "missing_image", line.strip())
            if frame in info["selected"]:
                groups[frame].append((number, raw))
                layout["sampled_gt_rows"] += 1
    return groups, layout


def convert(raw, line, width, height, pedestrian):
    require(len(raw) == 9, "invalid_column_count")
    try:
        track, mark, cls = int(raw[1]), int(raw[6]), int(raw[7])
        left, top, w, h = map(float, raw[2:6])
        visibility = float(raw[8])
    except ValueError as exc:
        raise ValueError("invalid_number") from exc
    require(track >= 1 and mark in (0, 1) and cls in NAMES, "invalid_track_flag_or_class")
    require(all(map(math.isfinite, (left, top, w, h, visibility))), "non_finite")
    require(0 <= visibility <= 1, "invalid_visibility")
    require(w > 0 and h > 0, "non_positive_extent")
    x, y = left - 1, top - 1
    original = [x, y, x + w, y + h]
    require(all(map(math.isfinite, original)), "non_finite")
    box = [max(x, 0), max(y, 0), min(x + w, width), min(y + h, height)]
    require(shape_error(box, width, height) is None, "outside_image_or_degenerate")
    role = ("pedestrian" if cls == 1 else "distractor" if cls in DISTRACTOR else
            "occluder_or_crowd" if cls in REGION else "out_of_scope")
    item = dict(source_annotation_id=str(line), source_class_id=cls, source_class_name=NAMES[cls],
                source_score=mark, track_id=track, visibility=visibility, bbox_xyxy=box,
                mot20_role=role, occlusion=None, truncation=None, raw_source=raw)
    if cls == 1 and mark == 1:
        item["class_id"] = pedestrian
        bucket = "positive_annotations"
    elif mark == 0 or cls in (DISTRACTOR | REGION):
        require(box != [0, 0, width, height], "full_image_ignore")
        bucket = "ignore_regions"
    else:
        item["other_kind"] = "known_out_of_scope"
        bucket = "other_annotations"
    return bucket, item, box != original


def digest_image(blob, width, height):
    with Image.open(BytesIO(blob)) as image:
        require(image.format == "JPEG" and image.size == (width, height), "image_format_or_dimensions")
        image.verify()
    with Image.open(BytesIO(blob)) as image:
        image.load()
        reduced = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
        return int.from_bytes(np.packbits(reduced[:, 1:] > reduced[:, :-1]).tobytes(), "big")


def frame_statistics(record, width, height, hist):
    boxes, ignores = record["positive_annotations"], record["ignore_regions"]
    low, small, edge = 0, 0, 0
    for bucket in ("positive_annotations", "ignore_regions", "other_annotations"):
        for item in record[bucket]:
            x, y, X, Y = item["bbox_xyxy"]
            area = (X - x) * (Y - y)
            visibility = item["visibility"]
            size = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
            interval = ("0" if visibility == 0 else "(0,.25)" if visibility < .25 else
                        "[.25,.5)" if visibility < .5 else "[.5,.75)" if visibility < .75 else
                        "[.75,1)" if visibility < 1 else "1")
            hist[f"{bucket}.size"][size] += 1
            hist[f"{bucket}.visibility"][interval] += 1
            hist[f"{bucket}.source_class"][item["source_class_id"]] += 1
            hist[f"{bucket}.visibility_low"]["<0.5"] += visibility < .5
            if bucket == "positive_annotations":
                low += visibility < .5
                small += size == "small"
                edge += x == 0 or y == 0 or X == width or Y == height
    overlap = 0
    if boxes and ignores:
        positive = np.array([item["bbox_xyxy"] for item in boxes])[:, None, :]
        region = np.array([item["bbox_xyxy"] for item in ignores])[None, :, :]
        extent = np.minimum(positive[..., 2:], region[..., 2:]) - np.maximum(positive[..., :2], region[..., :2])
        overlap = int((extent > 0).all(axis=2).any(axis=1).sum())
    return dict(positive=len(boxes), ignores=len(ignores), others=len(record["other_annotations"]),
                low=low, small=small, edge=edge, overlap=overlap)


def emit(sequence, info, raw, destination, store, manifest, pedestrian, log):
    split, _, _ = SEQUENCES[sequence]
    width, height = info["width"], info["height"]
    groups, counts = read_gt(sequence, info, log)
    counts.update(original_frames=len(info["images"]), sampled_frames=len(info["selected"]))
    if set(info["images"]) != set(range(1, info["frames"] + 1)):
        for frame in sorted(set(range(1, info["frames"] + 1)) ^ set(info["images"])):
            event(log, sequence, frame, "", "fatal", "missing_or_unexpected_source_frame")
    hist = defaultdict(Counter)
    frames = []
    for frame in info["selected"]:
        source = info["images"].get(frame)
        try:
            require(source is not None, "missing_image")
            blob = source.read_bytes()
            perceptual = digest_image(blob, width, height)
        except (OSError, ValueError, SyntaxError) as exc:
            event(log, sequence, frame, "", "drop_frame", str(exc))
            counts["dropped_frames"] += 1
            for line, fields in groups[frame]:
                event(log, sequence, frame, line, "drop_annotation", "unusable_image", ",".join(fields))
            continue
        if not groups[frame]:
            event(log, sequence, frame, "", "fatal", "missing_frame_ground_truth")
        identifier = f"{DATASET}:{split}:{sequence}:{frame:06d}"
        annotation_file = info["gt"].relative_to(raw).as_posix()
        record = dict(image_id=identifier, source_annotation_file=annotation_file,
                      **{bucket: [] for bucket in BUCKETS})
        seen_rows, tracks = set(), {}
        for line, fields in groups[frame]:
            try:
                bucket, item, clipped = convert(fields, line, width, height, pedestrian)
                # Use semantic values so a formatting-only duplicate is still detected.
                key = (item["track_id"], item["source_class_id"], item["source_score"], item["visibility"],
                       *map(float, fields[2:6]))
                require(key not in seen_rows, "duplicate_row")
                require(item["track_id"] not in tracks, "conflicting_frame_track")
            except ValueError as exc:
                event(log, sequence, frame, line, "drop_annotation", str(exc), ",".join(fields))
                if str(exc) != "duplicate_row":
                    event(log, sequence, frame, line, "fatal", str(exc))
                continue
            seen_rows.add(key)
            tracks[item["track_id"]] = line
            if clipped:
                event(log, sequence, frame, line, "clip_annotation", "clip_to_image", ",".join(fields))
            record[bucket].append(item)
        filename = f"{sequence}_{frame:06d}.jpg"
        relative = f"images/{DATASET}/{split}/{filename}"
        (destination / relative).write_bytes(blob)
        member = gzip.compress((encode(record) + "\n").encode(), compresslevel=1, mtime=0)
        row = dict(image_id=identifier, numeric_image_id=NUMERIC_BASE + int(sequence[-2:]) * 100_000 + frame,
                   dataset=DATASET, split=split, source_image_path=relative,
                   width=width, height=height, sha256=hashlib.sha256(blob).hexdigest(),
                   annotation_status=annotation_state(record), status="accepted", included_in_split=True,
                   supervised_train=False, negative_eligible=False, needs_review=False,
                   source_annotation_file=annotation_file, cleaning_decision_ids=[],
                   annotation_offset=store.tell(), annotation_length=len(member),
                   sequence=sequence, frame_id=frame, original_image_path=source.relative_to(raw).as_posix(),
                   annotated_class_ids=[pedestrian])
        store.write(member)
        manifest.write(encode(row) + "\n")
        counts["jpeg_bytes"] += len(blob)
        hist["resolution"][f"{width}x{height}"] += 1
        metrics = frame_statistics(record, width, height, hist)
        frames.append(dict(row=row, dhash=perceptual, **metrics))
    return dict(frames=frames, counts=counts, hist=hist)


def summarize(parts, log):
    counts, hist = Counter(), defaultdict(Counter)
    frames = []
    for part in parts:
        counts.update(part["counts"])
        frames.extend(part["frames"])
        for name, values in part["hist"].items():
            hist[name].update(values)
    positive = [frame["positive"] for frame in frames]
    ignored = [frame["ignores"] for frame in frames]
    dropped = Counter(row["reason"] for row in log if row["action"] == "drop_annotation")
    frame_reasons = Counter(row["reason"] for row in log if row["action"] == "drop_frame")
    def dist(values):
        return dict(min=min(values), median=median(values), mean=mean(values), max=max(values)) if values else {}
    raw, sampled = counts["original_frames"], counts["sampled_frames"]
    raw_gt, sampled_gt = counts["original_gt_rows"], counts["sampled_gt_rows"]
    return dict(counts, kept_frames=len(frames), dropped_frames=sum(frame_reasons.values()),
                dropped_frame_reasons=frame_reasons, positives=sum(positive), ignores=sum(ignored),
                metadata_only=sum(frame["others"] for frame in frames),
                dropped_annotations=sum(dropped.values()), dropped_annotation_reasons=dropped,
                clipped=sum(row["action"] == "clip_annotation" for row in log), no_positives=positive.count(0),
                sampling_frame_loss=(raw - sampled) / max(raw, 1), cleaning_frame_loss=(sampled - len(frames)) / max(sampled, 1),
                sampling_annotation_loss=(raw_gt - sampled_gt) / max(raw_gt, 1),
                cleaning_annotation_loss=sum(dropped.values()) / max(sampled_gt, 1),
                positive_per_frame=dist(positive), ignore_per_frame=dist(ignored),
                active_boxes_per_frame=dist([a + b for a, b in zip(positive, ignored)]),
                positives_overlapping_ignore=sum(frame["overlap"] for frame in frames), distributions=hist)


def leakage(parts, p04_rows):
    by_split = {split: [entry["row"] for name, part in parts.items() if SEQUENCES[name][0] == split
                        for entry in part["frames"]] for split in ("train", "val")}
    hashes = {key: {row["sha256"] for row in rows} for key, rows in by_split.items()}
    p04_hash = {row["sha256"] for row in p04_rows}
    rows = by_split["train"] + by_split["val"]
    numeric_overlap = {row["numeric_image_id"] for row in rows} & {row["numeric_image_id"] for row in p04_rows}
    string_overlap = {row["image_id"] for row in rows} & {row["image_id"] for row in p04_rows}
    pairs = {}
    for train in ("MOT20-03", "MOT20-05"):
        for val in ("MOT20-01", "MOT20-02"):
            comparisons = ((a, b, (a["dhash"] ^ b["dhash"]).bit_count()) for a in parts[train]["frames"]
                           for b in parts[val]["frames"])
            near = Counter()
            closest = None
            for a, b, distance in comparisons:
                if distance <= 3:
                    near[distance] += 1
                if closest is None or distance < closest[0]:
                    closest = (distance, a["row"]["frame_id"], b["row"]["frame_id"])
            pairs[f"{train}/{val}"] = dict(dhash_distance_max_3=near, closest=closest)
    return dict(cross_split_sha256=len(hashes["train"] & hashes["val"]),
                duplicate_sha256={key: len(rows) - len(hashes[key]) for key, rows in by_split.items()},
                p04_sha256_overlap=sum(row["sha256"] in p04_hash for row in rows), p04_rows=len(p04_rows),
                p04_numeric_id_overlap=len(numeric_overlap), p04_string_id_overlap=len(string_overlap),
                cross_split_sequence=sorted({row["sequence"] for row in by_split["train"]} &
                                            {row["sequence"] for row in by_split["val"]}),
                cross_split_scene_screen=pairs,
                track_identity="track_id is sequence-local; individual identity across scenes is unverified")


def visualize(parts, dataset, output):
    output.mkdir()
    index = []
    for name, part in parts.items():
        frames = part["frames"]
        if not frames:
            continue
        picks = {}
        for field in ("positive", "ignores", "low", "small", "edge", "overlap"):
            best = max(frames, key=lambda frame: frame[field])
            if best[field]:
                picks.setdefault(best["row"]["frame_id"], []).append(f"max_{field}")
        low = min(frames, key=lambda frame: frame["positive"])
        picks.setdefault(low["row"]["frame_id"], []).append("min_positive")
        for i in range(10):
            frame = frames[i * (len(frames) - 1) // 9]["row"]["frame_id"]
            if len(picks) < 10:
                picks.setdefault(frame, []).append("temporal_coverage")
        require(len(picks) >= 10, f"Insufficient review frames: {name}")
        sheet = Image.new("RGB", (1500, ((len(picks) + 2) // 3) * 315), "#171c23")
        split = SEQUENCES[name][0]
        with (dataset / DATASET / "annotations" / f"{split}.jsonl.gz").open("rb") as annotations:
            selected = [frame for frame in frames if frame["row"]["frame_id"] in picks]
            for i, frame in enumerate(selected):
                row = frame["row"]
                reason = ",".join(picks[row["frame_id"]])
                ann = annotation_record(annotations, row)
                with Image.open(dataset / row["source_image_path"]) as factory:
                    panel = factory.convert("RGB")
                draw = ImageDraw.Draw(panel)
                for key, color in (("ignore_regions", "#ffae36"), ("positive_annotations", "#37e694")):
                    for item in ann[key]:
                        draw.rectangle(item["bbox_xyxy"], outline=color, width=2)
                draw.rectangle((0, 0, panel.width, 28), fill="#171c23")
                draw.text((8, 7), f"{name}  frame {row['frame_id']}  |  {reason}", fill="white")
                draw.text((8, panel.height - 32), f"GREEN pedestrian ({frame['positive']})",
                          fill="#37e694", stroke_width=2, stroke_fill="#171c23")
                draw.text((215, panel.height - 32), f"ORANGE ignore ({frame['ignores']})",
                          fill="#ffae36", stroke_width=2, stroke_fill="#171c23")
                filename = f"{name}_{row['frame_id']:06d}.jpg"
                panel.save(output / filename, quality=92)
                panel.thumbnail((490, 305))
                sheet.paste(panel, ((i % 3) * 500 + 5, (i // 3) * 315 + 5))
                index.append(dict(sequence=name, split=split, frame=row["frame_id"], file=filename,
                                  reasons=reason, **{key: frame[key] for key in
                                                    ("positive", "ignores", "low", "small", "edge", "overlap")}))
        sheet.save(output / f"{name}_contact.jpg", quality=91)
    write_csv(output / "index.csv", index, tuple(index[0]))
    return Counter(row["sequence"] for row in index)


def verify_annotations(mount, processed, schema, pedestrian):
    all_ids, numeric_ids = set(), set()
    results = {}
    for split in ("train", "val"):
        path = processed / DATASET / "annotations" / f"{split}.jsonl.gz"
        offset, counts = 0, Counter()
        with path.open("rb") as indexed, gzip.open(path, "rt", encoding="utf-8") as stream:
            for row in manifest_rows(DATASET, split, processed):
                identifier, numeric = row["image_id"], row["numeric_image_id"]
                relative = f"images/{DATASET}/{split}/{row['sequence']}_{row['frame_id']:06d}.jpg"
                require(row["source_image_path"] == relative and row["split"] == split and
                        SEQUENCES[row["sequence"]][0] == split and row["frame_id"] % 5 == 1,
                        f"Unexpected path or S5 membership: {identifier}")
                require(identifier not in all_ids and numeric not in numeric_ids, f"Duplicate ID: {identifier}")
                require(row["annotation_offset"] == offset and row["annotation_length"] > 0, f"Offset: {identifier}")
                require(sha256(mount / relative) == row["sha256"], f"JPEG checksum: {identifier}")
                all_ids.add(identifier)
                numeric_ids.add(numeric)
                annotation = annotation_record(indexed, row)
                require(annotation == json.loads(stream.readline()), f"Streaming/index mismatch: {identifier}")
                require(set(BUCKETS).issubset(annotation) and not annotation["invalid_annotations"],
                        f"Invalid annotation buckets: {identifier}")
                tracks = set()
                for bucket in ("positive_annotations", "ignore_regions", "other_annotations"):
                    for item in annotation[bucket]:
                        require(shape_error(item["bbox_xyxy"], row["width"], row["height"]) is None
                                and item["track_id"] not in tracks, f"Invalid box or track: {identifier}")
                        tracks.add(item["track_id"])
                        if bucket == "positive_annotations":
                            require(item["class_id"] in schema and item["class_id"] == pedestrian
                                    and item["source_class_id"] == 1 and item["source_score"] == 1,
                                    f"Unexpected positive: {identifier}")
                        else:
                            require("class_id" not in item, f"Foreground ID on non-positive: {identifier}")
                        counts[bucket] += 1
                counts["images"] += 1
                offset += row["annotation_length"]
            require(not stream.readline() and offset == path.stat().st_size, f"Extra annotation data: {split}")
        results[split] = counts
    return results


def smoke_test(mount, processed, parts, pedestrian):
    import torch
    import torchvision
    from kaggle_baselines.ignore import ignored_background
    from kaggle_baselines.models import load_config, make_model, prepare_batch
    from p05.evaluation import evaluate, image_record

    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)
    checked = []
    samples = {}
    for name, part in parts.items():
        split = SEQUENCES[name][0]
        loader = samples.setdefault(split, DetectionDataset(DATASET, split, MODEL, processed, mount))
        indices = {row["image_id"]: index for index, row in enumerate(loader.rows)}
        best = max(part["frames"], key=lambda f: (f["overlap"], f["ignores"]))
        sample = loader[indices[best["row"]["image_id"]]]
        image, target, metadata = sample
        positives = metadata["annotations"]["positive_annotations"]
        ignored = metadata["annotations"]["ignore_regions"]
        require(image.shape[0] == 3 and len(target["boxes"]) == len(positives)
                and target["labels"].eq(loader.profile.encode(pedestrian)).all()
                and torch.equal(target["boxes"], torch.tensor([item["bbox_xyxy"] for item in positives])),
                f"DetectionDataset target mismatch: {name}")
        images, targets = prepare_batch(detection_collate([sample]), torch.device("cpu"))
        require(torch.equal(targets[0]["ignore_boxes"], torch.tensor([item["bbox_xyxy"] for item in ignored])),
                f"IG03 tensor mismatch: {name}")
        checked.append((name, images, targets))
    config = load_config(MODEL)
    model = make_model(MODEL, config, pretrained=False).train()
    # Exercise the IG03 mask with identical geometry assigned as foreground and background.
    region = torch.tensor([[0., 0., 100., 100.]])
    boxes = torch.tensor([[10., 10., 20., 20.], [10., 10., 20., 20.], [100., 100., 110., 110.]])
    mask = ignored_background(boxes, torch.tensor([False, True, True]), {"ignore_boxes": region})
    require(mask.tolist() == [False, True, False], "IG03 did not protect positive or remove background")
    fixture = {"boxes": boxes[:1], "labels": torch.tensor([pedestrian + 1]), "ignore_boxes": region}
    anchors = [boxes[[0, 2]].clone()]
    anchors[0][1] = torch.tensor([75., 75., 85., 85.])
    labels, _ = model.rpn.assign_targets_to_anchors(anchors, [fixture])
    require(labels[0].tolist() == [1., -1.], "IG03 RPN assignment incorrect")
    _, _, roi_labels, _ = model.roi_heads.select_training_samples(anchors, [fixture])
    require(len(roi_labels[0]) == 2 and roi_labels[0].eq(pedestrian + 1).all(), "IG03 RoI assignment incorrect")
    _, images, targets = checked[0]
    with torch.no_grad():
        losses = model(images, targets)
    require(set(losses) == {"loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"}
            and all(torch.isfinite(value).item() for value in losses.values()), "Faster R-CNN non-finite losses")
    # The evaluator consumes P04 IDs, with predictions restricted to pedestrian before the detection cap.
    _, _, targets = checked[-1]
    target = targets[0]
    count = len(target["boxes"])
    reference = dict(boxes=target["boxes"], scores=torch.ones(count), labels=target["labels"] - 1)
    metric = evaluate({"fixture": image_record(reference, target["boxes"], target["labels"] - 1,
                                              target["ignore_boxes"], config["max_detections"])},
                      config["operating_score"])["all"]
    require(metric["TP"] == count and metric["FP"] == 0 and metric["FN"] == 0
            and metric["AP_by_class"]["pedestrian"] == 1.0, "P05 pedestrian fixture failed")
    return dict(status="PASS", torch=torch.__version__, torchvision=torchvision.__version__, device="cpu",
                sequences=[name for name, _, _ in checked], fasterrcnn_label=pedestrian + 1,
                ig03_mask=mask.tolist(), rpn_labels=labels[0].tolist(), roi_labels=roi_labels[0].tolist(),
                fasterrcnn_forward_losses={key: value.item() for key, value in losses.items()},
                prediction_fixture="ground truth as predictions; verifies evaluation wiring only",
                p05_pedestrian_ap=metric["AP_by_class"]["pedestrian"])


def zip_payload(dataset, archive, work):
    hashes = {}
    with ZipFile(archive, "x", allowZip64=True) as zipfile:
        for path in sorted(dataset.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(dataset).as_posix()
            source = path
            if relative.endswith(".jsonl.gz"):
                relative = relative.removesuffix(".gz") + ".b64"
                source = work / relative.replace("/", "_")
                with path.open("rb") as inp, source.open("wb") as out:
                    for block in iter(lambda: inp.read(3 * 1024 * 1024), b""):
                        out.write(base64.b64encode(block))
            hashes[relative] = sha256(source)
            info = ZipInfo(relative)
            info.compress_type = ZIP_STORED if relative.endswith(".jpg") else ZIP_DEFLATED
            with source.open("rb") as inp, zipfile.open(info, "w", force_zip64=True) as out:
                shutil.copyfileobj(inp, out)
    return hashes


def checksums(path, hashes):
    path.write_text("".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items())), encoding="utf-8", newline="\n")


def audit_markdown(stats, source_files, p04):
    lines = [
        "# Audit MOT20 S5",
        "",
        "MOT20 phục vụ đánh giá pedestrian trên validation riêng. Tích hợp loss năm lớp cần "
        "supervision theo nguồn vì bốn lớp xe chưa có độ phủ nhãn. IG03 loại background theo "
        "hình học vùng ignore, còn RoI dùng softmax chung sáu nhãn và RPN có objectness chung.",
        "",
        "| Phạm vi | Frame gốc | S5 | Giữ | GT S5 | Pedestrian | Ignore | Bỏ | Clip | JPEG MiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in stats["groups"].items():
        lines.append(f"| {name} | {row['original_frames']} | {row['sampled_frames']} | {row['kept_frames']} | "
                     f"{row['sampled_gt_rows']} | {row['positives']} | {row['ignores']} | "
                     f"{row['dropped_annotations']} | {row['clipped']} | {row['jpeg_bytes']/1024**2:.2f} |")
    lines.extend([
        "", "## Quy tắc chuyển đổi", "",
        "- Đọc 9 cột trong `gt/gt.txt`. Ghép frame theo `seqinfo.ini`, bắt đầu từ 1, bước 5.",
        "- Trừ 1 ở left và top, sau đó cộng nguyên width và height để ra xyxy. "
        "Clip vào miền ảnh khi còn giao có diện tích dương. Kiểm tra hình học, NaN/Inf và trùng track trong frame.",
        "- Class 1 và mark 1 là pedestrian. Các vùng có mark 0, distractor, occluder hoặc crowd hợp lệ "
        "đi vào `ignore_regions`. ID 6 mark 0 thuộc nhóm phương tiện ngoài phạm vi nhưng vẫn được giữ "
        "như vùng bị loại khỏi supervision theo cờ nguồn. Giữ class, mark, track ID và visibility gốc. "
        "Ngưỡng visibility 0,5 chỉ dùng để đếm.",
        "- Giữ ảnh JPEG theo byte và tách mọi overlay khỏi gói upload.",
        "", "## Leakage và giới hạn", "",
        f"- SHA-256 trùng xuyên split: {stats['leakage']['cross_split_sha256']}. "
        f"SHA-256 trùng P04: {stats['leakage']['p04_sha256_overlap']} trên {stats['leakage']['p04_rows']:,} dòng manifest.",
        f"- ID chuỗi và ID số giao với P04: {stats['leakage']['p04_string_id_overlap']} và "
        f"{stats['leakage']['p04_numeric_id_overlap']}. Sequence giao: {stats['leakage']['cross_split_sequence']}.",
        "- MOT20-01/02 cùng bối cảnh ga và cùng nằm ở validation. MOT20-03/05 là "
        "hai cảnh ngoài trời ban đêm. Phân bố ánh sáng, độ phân giải và mật độ khác nhau giữa hai split.",
        "- Thống kê dHash trong JSON gồm cặp gần nhất và số cặp Hamming ≤3. Track ID chỉ có nghĩa trong "
        "một sequence. Không có định danh người xuyên sequence để xác minh tái xuất hiện.",
        "", "## Nguồn và kiểm thử", "",
        f"- P04 release `{p04['release_sha256']}`. Bốn nhóm Kaggle khớp lock cục bộ. "
        "Đã đối chiếu checksum source V2 trong repository. Trạng thái bản đang gắn trên Kaggle cần được xác nhận ở runtime.",
        "- `statistics.json` chứa tỉ lệ giảm do sampling, cleaning, phân bố bbox/visibility, số đối tượng và dung lượng.",
        "- `cleaning_log.csv` ghi đến số dòng GT. `source_lock.json` ghi hash SHA-256 của nguồn GT và seqinfo.",
        "- Kết quả giải nén và smoke test nằm cạnh ZIP trong `test_results.json`.",
        "",
        f"Attribution: Patrick Dendorfer, Hamid Rezatofighi, Anton Milan, Javen Shi, Daniel Cremers, "
        f"Ian Reid, Stefan Roth, Konrad Schindler và Laura Leal-Taixé. [MOT20]({PAPER}) · "
        f"[MOTChallenge]({BENCHMARK}) · [CC BY-NC-SA 3.0]({LICENSE}).",
        "",
    ])
    return "\n".join(lines)


def build(raw, output, p04_root):
    require(not any(output.is_relative_to(path) or path.is_relative_to(output) for path in (raw, p04_root)),
            "Use a separate output outside the original datasets")
    mapping, p04_rows, p04 = p04_reference(p04_root)
    pedestrian = next(int(key) for key, name in mapping["classes"].items() if name == "pedestrian")
    sequences = inventory(raw)
    payload = sum(path.stat().st_size for info in sequences.values() for frame, path in info["images"].items()
                  if frame in info["selected"])
    require(shutil.disk_usage(output.parent).free >= 3 * payload + 1024**3, "Insufficient staging space")
    output.mkdir()
    dataset = output / SLUG
    parts, log = {}, []
    for split in ("train", "val"):
        for directory in (f"{DATASET}/manifests", f"{DATASET}/annotations", f"images/{DATASET}/{split}"):
            (dataset / directory).mkdir(parents=True, exist_ok=True)
        with (dataset / DATASET / "annotations" / f"{split}.jsonl.gz").open("wb") as store, \
                (dataset / DATASET / "manifests" / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as manifest:
            for name, info in sequences.items():
                if SEQUENCES[name][0] == split:
                    print(f"Processing {name} ({split})", flush=True)
                    parts[name] = emit(name, info, raw, dataset, store, manifest, pedestrian, log)
    write_csv(dataset / "cleaning_log.csv", log, LOG_FIELDS)
    groups = {name: summarize([part], [row for row in log if row["sequence"] == name])
              for name, part in parts.items()}
    for split in ("train", "val"):
        names = {name for name in parts if SEQUENCES[name][0] == split}
        groups[split] = summarize([part for name, part in parts.items() if name in names],
                                  [row for row in log if row["sequence"] in names])
    groups["total"] = summarize(parts.values(), log)
    stats = dict(groups=groups, leakage=leakage(parts, p04_rows))
    stats["fatal_events"] = sum(row["action"] == "fatal" for row in log)
    write_json(dataset / "statistics.json", stats)
    findings = stats["leakage"]
    require(not stats["fatal_events"] and all(groups[name]["kept_frames"] == expected
            for name, (_, _, expected) in SEQUENCES.items()) and not findings["cross_split_sha256"]
            and not any(findings["duplicate_sha256"].values()) and not findings["p04_sha256_overlap"]
            and not findings["p04_numeric_id_overlap"] and not findings["p04_string_id_overlap"]
            and not findings["cross_split_sequence"], f"Fatal audit findings. See {dataset}")
    source_files = {f"{name}/{kind}": dict(path=info[kind].relative_to(raw).as_posix(),
                                          sha256=sha256(info[kind]), bytes=info[kind].stat().st_size)
                    for name, info in sequences.items() for kind in ("gt", "ini")}
    write_json(dataset / "source_lock.json", dict(source="MOTChallenge MOT20", files=source_files,
               sampled_jpeg_lock="sha256 and original_image_path on each manifest row",
               builder_sha256=sha256(Path(__file__)), p04=p04))
    write_json(dataset / "class_mapping.json", dict(classes=mapping["classes"], mot20={1: pedestrian}))
    schema = load_json(p04_root / "dataset_schema.json")
    schema.update(manifest="One JSONL object per retained frame; paths relative to the image mount or MOT20 source root.",
                  source_annotation_id="1-based MOT20 gt.txt line; track_id scoped to sequence.",
                  ignore={"mot20_mark_0_or_distractor_or_region": "ignore_regions",
                          "loss_policy": "IG03 matcher background only, with a center inside the region"},
                  eligibility="included_in_split selects rows for the pedestrian task; supervised_train denotes full P04 supervision.")
    write_json(dataset / "dataset_schema.json", schema)
    write_json(dataset / "dataset_metadata.json", dict(slug=SLUG, sequences=SEQUENCES, frame_start=1, stride=5,
               annotated_class_ids=[pedestrian], unverified_class_ids=[int(key) for key in mapping["classes"]
                                                                      if int(key) != pedestrian],
               val_metrics="pedestrian_only", joint_five_class_training_ready=False,
               license="CC BY-NC-SA 3.0", license_url=LICENSE, source_url=BENCHMARK,
               source_class_names=NAMES))
    (dataset / "AUDIT.md").write_text(audit_markdown(stats, source_files, p04), encoding="utf-8")
    shutil.copyfile(Path(__file__).with_name("MOT20_KAGGLE_README.md"), dataset / "README.md")
    shutil.copyfile(Path(__file__).with_name("restore_mot20_annotations.py"), dataset / "restore_mot20_annotations.py")
    vis = visualize(parts, dataset, output / "visualizations")
    file_hashes = {path.relative_to(dataset).as_posix(): sha256(path) for path in dataset.rglob("*") if path.is_file()}
    write_json(dataset / "build_manifest.json", dict(slug=SLUG, sha256=file_hashes))
    file_hashes["build_manifest.json"] = sha256(dataset / "build_manifest.json")
    write_json(dataset / CHECKS, dict(sha256=file_hashes, jpeg_count=groups["total"]["kept_frames"]))
    checksums(dataset / "SHA256SUMS.txt", dict(file_hashes, **{CHECKS: sha256(dataset / CHECKS)}))
    archive = output / f"{SLUG}.zip"
    partial = archive.with_suffix(".partial")
    print("Packaging and verifying the extracted Kaggle mount", flush=True)
    with TemporaryDirectory(prefix="verify-", dir=output) as work:
        directory = Path(work)
        members = zip_payload(dataset, partial, directory)
        with ZipFile(partial) as zipfile:
            require(sorted(zipfile.namelist()) == sorted(members) and zipfile.testzip() is None,
                    "ZIP member count, names or CRC failed")
            mount = directory / "kaggle" / "input" / SLUG
            zipfile.extractall(mount)
        extracted = {path.relative_to(mount).as_posix(): sha256(path) for path in mount.rglob("*") if path.is_file()}
        require(extracted == members, "Extracted files differ from packed files")
        overlay = restore(mount, directory / "kaggle" / "working" / "mot20-restored")
        require(all(sha256(overlay / name) == digest for name, digest in file_hashes.items()
                    if name.startswith("mot20/")), "Restored annotation checksum failed")
        categories = {int(key) for key in mapping["classes"]}
        result = verify_annotations(mount, overlay, categories, pedestrian)
        for split, counts in result.items():
            require((counts["images"], counts["positive_annotations"], counts["ignore_regions"]) ==
                    (groups[split]["kept_frames"], groups[split]["positives"], groups[split]["ignores"]),
                    f"Annotation counts differ after extraction: {split}")
        smoke = smoke_test(mount, overlay, parts, pedestrian)
    archive_hash = sha256(partial)
    tests = dict(status="PASS", archive_crc="PASS", extracted_sha256="PASS", extracted_members=len(members),
                 annotation_gzip_full_and_indexed="PASS", annotation_counts=result, mock_kaggle_mount="PASS",
                 visualizations=vis, smoke=smoke, p04=p04, cross_split_and_p04_leakage="PASS",
                 archive_bytes=partial.stat().st_size, archive_sha256=archive_hash,
                 joint_five_class_training="BLOCKED_PARTIAL_LABELS", live_kaggle_mount="NOT_RUN")
    write_json(output / "test_results.json", tests)
    checksums(output / "ZIP.sha256", {archive.name: archive_hash})
    checksums(output / "KAGGLE_SHA256SUMS.txt", members)
    partial.replace(archive)
    print(json.dumps(tests, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/MOT20")
    parser.add_argument("--p04", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, required=True, help="A new staging directory with an existing parent")
    opts = parser.parse_args()
    build(opts.raw.resolve(), opts.output.resolve(), opts.p04.resolve())
