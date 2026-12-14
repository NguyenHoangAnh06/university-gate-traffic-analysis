"""Produce reproducible P03/P04 manifests and standardized DET records."""

import csv
import gzip
import json
import math
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from uuid import uuid4

from detection_data.closing_policy import apply_closing_policy
from detection_data.decisions import BAD_CAR, EMPTY_IGNORES, REPRESENTATIVES, excluded
from detection_data.integrity import snapshot
from detection_data.reviews import build_reviews
from detection_data.sources import (
    AUDIT, BDD, CLASSES, OUTPUT, REPORTS, ROOT, VIS, VIS_NAMES, audit_key, bdd_rows,
    groups, locations, raw_bbox, read_csv, rel, sha256, source_items, vis_rows, xyxy,
)

BUCKETS = ("positive_annotations", "ignore_regions", "other_annotations", "invalid_annotations")
STATUS = ("accepted", "excluded", "quarantined", "pending_review", "missing_gt", "unlabeled_test")


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n",
                    encoding="utf-8")


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fields} for row in rows)


def shape_error(coords, width, height):
    if coords is None:
        return None
    if any(not math.isfinite(value) for value in coords):
        return "non_finite"
    x, y, X, Y = coords
    if X <= x or Y <= y:
        return "non_positive_extent"
    if not (0 <= x < X <= width and 0 <= y < Y <= height):
        return "outside_image"
    return None


def standardize(dataset, payload, width, height):
    record = {bucket: [] for bucket in BUCKETS}
    if dataset == "bdd100k":
        record["source_image_metadata"] = {k: v for k, v in payload.items() if k != "labels"}
    for aid, category, score, raw in source_items(dataset, payload):
        bbox = xyxy(dataset, raw_bbox(dataset, raw))
        bdd = dataset == "bdd100k"
        mapping = BDD if bdd else VIS
        target = mapping.get(category)
        is_target, is_ignore = target is not None and score in (None, 1), category == 0 and score == 0 and not bdd
        attrs = raw.get("attributes", {}) if bdd else {"truncated": int(raw[6]), "occluded": int(raw[7])}
        source_name = category if bdd else VIS_NAMES[category] if 0 <= category < len(VIS_NAMES) else None
        error = shape_error(bbox, width, height)
        if bbox is None and (is_target or is_ignore):
            error = "missing_bbox"
        annotation = dict(source_annotation_id=aid, source_class_id=None if bdd else category,
                          source_class_name=source_name, source_score=score, bbox_xyxy=bbox,
                          occlusion=attrs.get("occluded"), truncation=attrs.get("truncated"),
                          raw_source=raw)
        if error:
            annotation.update(geometry_error=error, source_role="target" if is_target else "ignore" if is_ignore else "other")
            if is_target:
                annotation["class_id"] = target
            bucket = "invalid_annotations"
        elif is_target:
            annotation["class_id"] = target
            bucket = "positive_annotations"
        elif is_ignore:
            bucket = "ignore_regions"
        else:
            annotation["other_kind"] = ("unspecified_others" if not bdd and category == 11 else
                                        "known_out_of_scope" if source_name else "unidentified")
            bucket = "other_annotations"
        record[bucket].append(annotation)
    return record


def annotation_state(record):
    positive, region, other, invalid = (record[bucket] for bucket in BUCKETS)
    uncertain = invalid or any(row["other_kind"] in ("unidentified", "unspecified_others") for row in other)
    if region and not positive and not other and not any(row["source_role"] != "ignore" for row in invalid):
        return "ignore_only"
    if region or uncertain:
        return "partial_gt"
    return "labeled" if positive else "no_target"


def metrics(row, record, table):
    table["images"] += 1
    table["statuses"][row["status"]] += 1
    table["annotation_statuses"][row["annotation_status"]] += 1
    table["pending_review_images"] += row["needs_review"]
    if record is None:
        return
    positive, ignore, other, invalid = (record[bucket] for bucket in BUCKETS)
    table["target_boxes_total_including_invalid"] += len(positive) + sum(a["source_role"] == "target" for a in invalid)
    table["valid_target_boxes"] += len(positive)
    table["ignore_source_regions"] += len(ignore) + sum(a["source_role"] == "ignore" for a in invalid)
    table["valid_ignore_regions"] += len(ignore)
    table["images_with_valid_ignore"] += bool(ignore)
    table["other_annotations"] += len(other)
    table["others_id_11"] += sum(a["source_class_id"] == 11 for a in other)
    table["invalid_annotations"] += len(invalid)
    table["source_bbox_rows"] += sum(a["bbox_xyxy"] is not None for bucket in BUCKETS for a in record[bucket])
    table["source_annotation_rows"] += sum(len(record[bucket]) for bucket in BUCKETS)
    table["valid_negative_images"] += row["annotation_status"] == "no_target"
    table["target_images_by_class"].update({CLASSES[a["class_id"]] for a in positive})
    for a in positive:
        table["target_boxes_by_class"][CLASSES[a["class_id"]]] += 1
        x, y, X, Y = a["bbox_xyxy"]
        area = (X - x) * (Y - y)
        table["target_area_bins"]["small" if area < 32**2 else "medium" if area < 96**2 else "large"] += 1


def empty_metrics():
    table = Counter({key: 0 for key in (
        "images", "pending_review_images", "target_boxes_total_including_invalid", "valid_target_boxes",
        "ignore_source_regions", "valid_ignore_regions", "images_with_valid_ignore", "other_annotations",
        "others_id_11", "invalid_annotations", "source_bbox_rows", "source_annotation_rows", "valid_negative_images",
    )})
    for key in ("statuses", "annotation_statuses", "target_images_by_class", "target_boxes_by_class", "target_area_bins"):
        table[key] = Counter()
    return table


def emit_group(dataset, split, index_base, inventory, output, reviews, pending, decisions):
    _, gt = locations(dataset, split)
    by_name = {Path(item["path"]).name: item for item in inventory}
    ids = {name: index_base + i for i, name in enumerate(sorted(by_name), 1)}
    root = output / dataset
    dest_manifest = root / f"manifests/{split}.jsonl"
    dest_records = root / f"annotations/{split}.jsonl.gz"
    dest_manifest.parent.mkdir(parents=True, exist_ok=True)
    dest_records.parent.mkdir(parents=True, exist_ok=True)
    state = {name: None for name in by_name}
    before, after = empty_metrics(), empty_metrics()
    missed = set()
    flagged_invalid = set()
    with dest_records.open("wb") as store:
        def set_record(name, payload, source):
            if name not in state or state[name] is not None:
                raise ValueError(f"Missing image or duplicated GT record: {name} in {source}")
            item = by_name[name]
            stem = Path(name).stem
            image_id = f"{dataset}:{split}:{stem}"
            width, height = item["wh"]
            usage = "pending_review" if item["path"] in pending else "accepted"
            links = []
            should_use = True
            image_review = reviews.get(item["path"], ())
            if payload is None:
                if gt is None:
                    annotation_status, usage = "unlabeled_test", "unlabeled_test"
                else:
                    annotation_status, usage = "missing_gt", "missing_gt"
                    should_use = False
                    missed.add(stem)
                    links.append("D01")
                    decisions.append(decision(dataset, split, image_id, item["path"], "D01", "excluded",
                                              "missing_gt", rel(gt), evidence="P02 missing annotation difference"))
                record = None
                offset = size = None
            else:
                record = standardize(dataset, payload, width, height)
                for annotation in record["invalid_annotations"]:
                    aid = annotation["source_annotation_id"]
                    flagged_invalid.add((stem, aid))
                    if (stem, aid) in EMPTY_IGNORES:
                        action = "preserve_raw_ignore_invalid_geometry"
                    elif stem == BAD_CAR and aid == "12":
                        action = "quarantine_image_invalid_target"
                    else:
                        raise ValueError(f"Unexpected geometry discrepancy: {name}:{aid}")
                    links.append("D04")
                    decisions.append(decision(dataset, split, image_id, item["path"], "D04", "logged", action,
                                              source, aid=aid, evidence="reports/data_cleaning/visualizations/invalid_geometry_locations.jpg"))
                annotation_status = annotation_state(record)
                positive_drop = excluded(stem) if split == "train" else None
                if positive_drop:
                    key, reason, kept, evidence = positive_drop
                    usage, should_use = "excluded", False
                    links.append(key)
                    detail = REPRESENTATIVES[stem][2] if stem in REPRESENTATIVES else "Preserve official evaluation image."
                    decisions.append(decision(dataset, split, image_id, item["path"], key, usage, reason, source,
                                              related=kept, evidence=evidence, detail=detail))
                if split == "train" and stem == BAD_CAR:
                    usage, should_use = "quarantined", False
                    decisions.append(decision(dataset, split, image_id, item["path"], "D04", usage, "degenerate_car",
                                              source, aid="12",
                                              evidence="reports/data_cleaning/visualizations/invalid_geometry_locations.jpg"))
                if any(record[bucket] for bucket in ("ignore_regions", "invalid_annotations")):
                    links.append("D05")
                if any(a["source_class_id"] == 11 for a in record["other_annotations"]):
                    links.append("D06")
                record.update(image_id=image_id, source_annotation_file=source)
                compressed = gzip.compress((encode(record) + "\n").encode("utf-8"), compresslevel=1, mtime=0)
                offset, size = store.tell(), len(compressed)
                store.write(compressed)

            detail = dict(image_id=image_id, numeric_image_id=ids[name], dataset=dataset, split=split,
                          source_image_path=item["path"], width=width, height=height, sha256=item["sha256"],
                          annotation_status=annotation_status, status=usage,
                          included_in_split=should_use, supervised_train=should_use and split == "train",
                          negative_eligible=payload is not None and should_use and annotation_status == "no_target",
                          needs_review=item["path"] in pending, source_annotation_file=source,
                          cleaning_decision_ids=sorted(set(links + ["D07", "D08", "D09", "D10"])),
                          annotation_offset=offset, annotation_length=size)
            state[name] = detail
            metrics(detail, record, before)
            if should_use:
                metrics(detail, record, after)
            if record and image_review:
                by_id = {a["source_annotation_id"]: a for bucket in BUCKETS for a in record[bucket]}
                for review in image_review:
                    aid = review["source_annotation_id"]
                    review["source_annotation_file"] = source
                    if aid and aid in by_id:
                        review["original_annotation"] = encode(by_id[aid]["raw_source"])
                    if aid and aid not in by_id:
                        raise ValueError(f"Review annotation ID no longer resolves: {name}:{aid}")
                    if not aid:
                        review["original_annotation"] = encode({"source_file": source, "source_image_name": name})

        if dataset == "bdd100k" and gt is not None:
            for name, payload in bdd_rows(gt):
                set_record(name, payload, rel(gt))
        else:
            for name in sorted(by_name):
                source = (gt / Path(name).with_suffix(".txt")) if gt is not None else None
                set_record(name, list(vis_rows(source)) if source is not None and source.is_file() else None,
                           rel(source) if source is not None and source.is_file() else None)
        for name, record in state.items():
            if record is None:
                set_record(name, None, None)

    audited_missing = {row["image_id"] for row in read_csv(AUDIT / f"issues/{audit_key(dataset, split)}.csv")
                       if row["issue"] == "missing_annotation"}
    expected_invalid = EMPTY_IGNORES | {(BAD_CAR, "12")} if dataset == "visdrone2019" and split == "train" else set()
    if missed != audited_missing or flagged_invalid != expected_invalid:
        raise ValueError(f"Source validation differs from audit for {dataset}/{split}")
    with dest_manifest.open("w", encoding="utf-8", newline="\n") as stream:
        for name in sorted(state):
            stream.write(encode(state[name]) + "\n")
    audit = json.loads((AUDIT / f"statistics/annotations_{audit_key(dataset, split)}.json").read_text(encoding="utf-8"))
    if (before["images"], before["source_bbox_rows"], before["target_boxes_total_including_invalid"]) != (
        audit["images"], audit["counts"].get("box_rows", 0), sum(audit["target_boxes"].values())
    ):
        raise RuntimeError(f"Source totals differ from P02 for {dataset}/{split}")
    stats = {"before": before, "after": after}
    write_json(root / f"metadata/{split}_statistics.json", stats)
    print(f"Prepared {dataset}/{split}: {after['images']:,} images, {after['valid_target_boxes']:,} target boxes", flush=True)
    return stats, list(state.values())


def decision(dataset, split, image_id, path, key, status, action, source=None, aid="", related="", evidence="", detail=""):
    return dict(dataset=dataset, split=split, image_id=image_id, image_path=path, decision_id=key,
                status=status, action=action, source_annotation_file=source, source_annotation_id=aid,
                related_image=related, evidence=evidence, detail=detail)


def publish_file(file, target):
    """Create the replacement under the destination so it inherits its ACL."""
    target.parent.mkdir(parents=True, exist_ok=True)
    sibling = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    try:
        with file.open("rb") as source, sibling.open("xb") as destination:
            shutil.copyfileobj(source, destination, length=4 * 1024 * 1024)
        os.replace(sibling, target)
    finally:
        sibling.unlink(missing_ok=True)


def publish(source, destination, last=""):
    files = sorted((file for file in source.rglob("*") if file.is_file()), key=lambda f: (f.name == last, f))
    for file in files:
        publish_file(file, destination / file.relative_to(source))


def main():
    first, inventories = snapshot()
    previous_lock = OUTPUT / "source_lock.json"
    if previous_lock.is_file() and first != json.loads(previous_lock.read_text(encoding="utf-8")):
        raise RuntimeError("Source differs from the last verified release")
    queue, pairs, pending, checks = build_reviews(inventories)
    keyed_reviews = defaultdict(list)
    for row in queue:
        keyed_reviews[row["image_path"]].append(row)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".detection-build-", dir=OUTPUT.parent) as temp:
        output, report = Path(temp) / "dataset", Path(temp) / "report"
        decisions, rows, stats = [], [], {}
        for index, (dataset, split) in enumerate(groups()):
            key = f"{dataset}/{split}"
            stats[key], frames = emit_group(dataset, split, index * 1_000_000,
                                            inventories[dataset, split], output, keyed_reviews, pending, decisions)
            rows.extend(frames)
        closure = apply_closing_policy(output, rows, stats, pairs, queue, decisions,
                                       metric=metrics, empty=empty_metrics, make_decision=decision)
        for dataset, split in groups():
            if split != "train":
                continue
            train = sorted((row for row in rows if row["dataset"] == dataset and row["split"] == split),
                           key=lambda row: row["source_image_path"])
            with (output / dataset / "manifests/train.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
                for row in train:
                    stream.write(encode(row) + "\n")
            write_json(output / dataset / "metadata/train_statistics.json", stats[f"{dataset}/train"])
        protected = {r["sha256"] for r in rows if r["split"] != "train"}
        if any(r["supervised_train"] and r["sha256"] in protected for r in rows):
            raise RuntimeError("Confirmed SHA-256 leakage remains in supervised train")
        write_json(output / "class_mapping.json", {
            "classes": {str(index): name for index, name in enumerate(CLASSES)},
            "bdd100k": BDD, "visdrone2019": {str(source): target for source, target in VIS.items()},
        })
        write_json(output / "dataset_schema.json", {
            "version": 1, "bbox": "absolute pixel xyxy, continuous edges, no rounding",
            "statuses": STATUS, "buckets": BUCKETS,
            "manifest": "One JSON object per original image; paths relative to project root; unique image_id and numeric_image_id.",
            "annotation_storage": "Independent gzip JSONL members in annotations/<split>.jsonl.gz; manifest offset/length in bytes, null for absent ground truth.",
            "source_annotation_id": "BDD: 1-based record label ordinal and original id. VisDrone: 1-based TXT row.",
            "ignore": {"valid_source_id_0": "ignore_regions", "degenerate_source_id_0": "invalid_annotations, source_role=ignore",
                       "source_id_11": "other_annotations, other_kind=unspecified_others", "loss_policy": None},
            "eligibility": "Use supervised_train or included_in_split; pending review is an orthogonal flag and does not imply exclusion.",
            "sliding_window_preparation": "Record carries source image identity, split, positives, invalid/unknown geometry and ignore. A future patch inherits source split; choose negative windows only with usable GT and per-window eligibility checks.",
        })
        second, _ = snapshot()
        if first != second:
            raise RuntimeError("Source lock changed during P03/P04")
        write_json(output / "source_lock.json", first)
        facts = {"splits": stats, "source_before_after_match": True, "review_counts": checks,
                 "review_rows": len(queue), "closure": closure}
        write_json(report / "statistics/summary.json", facts)
        write_json(report / "statistics/source_lock_summary.json", {
            key: {"images": v["images"], "annotation_files": len(v["annotation_sha256"]),
                  "image_inventory_digest": v["ordered_image_path_sha256_digest"]}
            for key, v in first.items()
        })
        decision_fields = tuple(decisions[0])
        write_csv(report / "decision_log.csv", decisions, decision_fields)
        write_csv(report / "excluded_images.csv", (r for r in decisions if r["status"] == "excluded"), decision_fields)
        write_csv(report / "quarantined_images.csv", (r for r in decisions if r["status"] == "quarantined"), decision_fields)
        write_csv(report / "review_queue.csv", queue, tuple(queue[0]))
        write_csv(report / "leakage_cases.csv", pairs, tuple(pairs[0]))
        derived_hashes = {file.relative_to(output).as_posix(): sha256(file)
                          for file in sorted(output.rglob("*")) if file.is_file()}
        prior = OUTPUT / "build_manifest.json"
        if prior.is_file():
            previous_hashes = json.loads(prior.read_text(encoding="utf-8"))["sha256"]
            for path, digest in derived_hashes.items():
                if path.endswith(("/manifests/train.jsonl", "/metadata/train_statistics.json")):
                    continue
                if digest != previous_hashes.get(path):
                    raise RuntimeError(f"Closing policy changed a protected artifact: {path}")
        write_json(output / "build_manifest.json", {
            "schema_version": 1,
            "sha256": derived_hashes,
        })
        publish(output, OUTPUT, last="build_manifest.json")
        publish(report, REPORTS)


if __name__ == "__main__":
    main()
