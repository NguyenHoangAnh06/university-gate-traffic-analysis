"""Validate the full derived release and smoke-test the data readers on CPU."""

import argparse
import json
from collections import Counter
from pathlib import Path

from detection_data.closing_policy import GROUPS, loss_budget
from detection_data.dataset import DetectionDataset, PROFILES, annotation_record, detection_collate, manifest_rows, torchvision_target, window_context
from detection_data.decisions import BAD_CAR, BDD_LEAK, EMPTY_IGNORES, REPRESENTATIVES, VIS_LEAK
from detection_data.prepare import BUCKETS, shape_error, write_csv, write_json
from detection_data.sources import AUDIT, BDD, CLASSES, OUTPUT, REPORTS, ROOT, VIS, groups, image_inventory, read_csv, raw_bbox, sha256


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def validate_records():
    seen, numeric = set(), set()
    sha_by_split = {"train": set(), "evaluation": set()}
    found_invalid = set()
    summary = json.loads((REPORTS / "statistics/summary.json").read_text(encoding="utf-8"))
    facts = summary["splits"]
    train_paths = set()
    decision_rows = list(read_csv(REPORTS / "decision_log.csv"))
    quarantine_log = {(row["dataset"], row["image_path"]): row["action"] for row in decision_rows
                      if row["status"] == "quarantined"}
    class_roundtrips, coordinates, records, ignored = 0, 0, 0, 0
    for dataset, split in groups():
        mapping = BDD if dataset == "bdd100k" else VIS
        root = OUTPUT / dataset
        audited = {item["path"]: item for item in image_inventory(dataset, split)}
        current_paths = set()
        selected_boxes = Counter()
        selected_small = 0
        selected_images = 0
        missing, excluded, quarantined = set(), set(), set()
        ranges = []
        with (root / f"annotations/{split}.jsonl.gz").open("rb") as stream:
            for row in manifest_rows(dataset, split):
                image_id, numeric_id = row["image_id"], row["numeric_image_id"]
                path = row["source_image_path"]
                stem = Path(path).stem
                check(image_id not in seen and numeric_id not in numeric, f"Duplicate image identity {image_id}")
                seen.add(image_id)
                numeric.add(numeric_id)
                current_paths.add(path)
                check(row["dataset"] == dataset and row["split"] == split and (ROOT / path).is_file(), path)
                src = audited[path]
                check(row["sha256"] == src["sha256"] and [row["width"], row["height"]] == src["wh"], path)
                use = row["included_in_split"]
                check(row["supervised_train"] == (split == "train" and use), image_id)
                if split != "train":
                    check(use, f"Evaluation membership changed: {image_id}")
                if use:
                    selected_images += 1
                    if split == "train":
                        check(row["sha256"] not in sha_by_split["train"], f"Remaining exact train duplicate: {path}")
                        train_paths.add(path)
                    sha_by_split["train" if split == "train" else "evaluation"].add(row["sha256"])
                annotation = annotation_record(stream, row)
                if row["status"] == "excluded":
                    excluded.add(stem)
                if row["status"] == "quarantined":
                    check(not use and not row["negative_eligible"], f"Quarantined image was selected: {path}")
                    check((dataset, path) in quarantine_log, f"Missing quarantine decision: {path}")
                    quarantined.add(stem)
                if annotation is None:
                    check(not row["supervised_train"] and not row["negative_eligible"], image_id)
                    check(row["annotation_offset"] is None and row["annotation_length"] is None, image_id)
                    if row["status"] == "missing_gt":
                        check(not use and split == "train", image_id)
                        missing.add(stem)
                    else:
                        check(row["status"] == "unlabeled_test" and use, image_id)
                    continue
                check(row["source_annotation_file"] == annotation["source_annotation_file"]
                      and (ROOT / row["source_annotation_file"]).is_file(), image_id)
                check(not row["negative_eligible"] or (use and row["annotation_status"] == "no_target"
                                                      and not annotation["positive_annotations"]
                                                      and not annotation["ignore_regions"]
                                                      and not annotation["invalid_annotations"]), image_id)
                ranges.append((row["annotation_offset"], row["annotation_length"]))
                records += 1
                ids = set()
                for bucket in BUCKETS:
                    for entry in annotation[bucket]:
                        aid = entry["source_annotation_id"]
                        check(aid not in ids, f"Duplicate annotation ID: {image_id}:{aid}")
                        ids.add(aid)
                        xy = entry["bbox_xyxy"]
                        error = shape_error(xy, row["width"], row["height"])
                        check(bool(error) == (bucket == "invalid_annotations"), f"{image_id}:{aid}")
                        raw = entry["raw_source"]
                        orig = raw_bbox(dataset, raw)
                        restored = [xy[0], xy[1], xy[2] - xy[0], xy[3] - xy[1]] if xy is not None and dataset == "visdrone2019" else xy
                        check(restored == orig, f"Coordinate round-trip: {image_id}:{aid}")
                        coordinates += orig is not None
                        cls = raw.get("category") if dataset == "bdd100k" else int(raw[5])
                        score = None if dataset == "bdd100k" else int(raw[4])
                        check((entry["source_class_name"] if dataset == "bdd100k" else entry["source_class_id"]) == cls
                              and entry["source_score"] == score, f"Source class changed: {image_id}:{aid}")
                        target = mapping.get(cls)
                        if bucket == "positive_annotations":
                            check(target is not None and entry["class_id"] == target and score in (None, 1), image_id)
                            check(0 <= target < len(CLASSES), image_id)
                            class_roundtrips += 1
                            if use:
                                selected_boxes[CLASSES[target]] += 1
                                selected_small += (xy[2] - xy[0]) * (xy[3] - xy[1]) < 32**2
                        if cls == 0 and dataset == "visdrone2019":
                            check(bucket in ("ignore_regions", "invalid_annotations") and score == 0, image_id)
                            ignored += 1
                        if cls == 11 and dataset == "visdrone2019":
                            check(bucket == "other_annotations" and entry["other_kind"] == "unspecified_others", image_id)
                        if bucket == "invalid_annotations":
                            found_invalid.add((stem, aid))
                            check(not (use and entry["source_role"] == "target"), image_id)
                            if (stem, aid) in EMPTY_IGNORES:
                                check(use and entry["source_role"] == "ignore",
                                      f"Degenerate ignore changed source image eligibility: {image_id}:{aid}")
                if stem == BAD_CAR:
                    check(row["status"] == "quarantined", image_id)
            offset = 0
            for start, size in sorted(ranges):
                check(start == offset and size > 0, f"Annotation span incorrect: {dataset}/{split}")
                offset += size
            check(offset == (root / f"annotations/{split}.jsonl.gz").stat().st_size, "Unreferenced annotation bytes")
        check(current_paths == set(audited), f"Audit image membership changed: {dataset}/{split}")
        audited_missing = {item["image_id"] for item in read_csv(
            AUDIT / f"issues/{'BDD100K' if dataset == 'bdd100k' else 'VisDrone2019'}_DET_{split}.csv")
                           if item["issue"] == "missing_annotation"}
        check(missing == audited_missing, f"Wrong missing-GT set for {dataset}/{split}")
        expected = set()
        if split == "train":
            expected = {BDD_LEAK, "6e09762a-bab508de"} if dataset == "bdd100k" else {VIS_LEAK, "9999950_00000_d_0000079"}
            check(all(stem in REPRESENTATIVES or stem in (BDD_LEAK, VIS_LEAK) for stem in expected), "Train decisions")
        check(excluded == expected, f"Unrecorded image exclusion for {dataset}/{split}")
        logged = {Path(path).stem for (source, path), reason in quarantine_log.items()
                  if source == dataset and reason in (*GROUPS, "degenerate_car")} if split == "train" else set()
        check(quarantined == logged, f"Quarantine manifest and log differ for {dataset}/{split}")
        after = facts[f"{dataset}/{split}"]["after"]
        check(selected_images == after["images"] and selected_boxes == after["target_boxes_by_class"]
              and selected_small == after["target_area_bins"].get("small", 0), "Statistics differ")
        if split == "train":
            actual = {"images": selected_images, "valid_target_boxes": sum(selected_boxes.values()),
                      "target_boxes_by_class": selected_boxes, "target_area_bins": {"small": selected_small}}
            impact = loss_budget(facts[f"{dataset}/train"]["before"], actual)
            check(not impact["over_limit"], f"Published train exceeds budget: {dataset}")
            check(impact == summary["closure"][dataset]["final"], f"Final budget differs: {dataset}")
        print(f"Validated {dataset}/{split}: {len(current_paths):,} source images", flush=True)
    check(found_invalid == EMPTY_IGNORES | {(BAD_CAR, "12")}, "Geometry decisions differ from P02")
    check(not (sha_by_split["train"] & sha_by_split["evaluation"]), "Remaining exact cross-split leakage")
    expected_ignores = sum(f["before"]["ignore_source_regions"] for f in facts.values())
    check(ignored == expected_ignores == 12371, "Ignore provenance count differs")
    held_links = 0
    for pair in read_csv(REPORTS / "leakage_cases.csv"):
        disposition = pair["disposition"]
        if disposition in ("train_quarantined_precaution", "quarantined_exact_gt_conflict"):
            check(not ({pair["first_image"], pair["second_image"]} & train_paths),
                  f"Quarantined leakage pair is still in train: {pair}")
            if disposition == "train_quarantined_precaution":
                check(pair["classification"] == "unresolved", "Precaution classified as confirmed")
        elif disposition == "held_over_loss_limit":
            check(bool({pair["first_image"], pair["second_image"]} & train_paths), "Held link has no train member")
            held_links += 1
    return dict(images=len(seen), gt_records=records, bbox_roundtrips=coordinates, class_roundtrips=class_roundtrips,
                ignore_regions_recoverable=ignored, exact_train_evaluation_groups=0, exact_train_duplicate_groups=0,
                precautionary_links_held_over_limit=held_links)


def smoke_test():
    import torch
    import torchvision

    profiles = {}
    for name, profile in PROFILES.items():
        labels = [profile.encode(i) for i in range(len(CLASSES))]
        check(labels == sorted(set(labels)) and all(n < profile.num_classes for n in labels), name)
        check(profile.background_label not in labels, name)
        check([profile.decode(n) for n in labels] == list(range(len(CLASSES))), name)
        if profile.background_label is not None:
            try:
                profile.decode(profile.background_label)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Accepted background as detection label: {name}")
        fixture = {"positive_annotations": [{"bbox_xyxy": [1, 2, 10, 22], "class_id": i} for i in range(len(CLASSES))]}
        target = torchvision_target({"numeric_image_id": 7}, fixture, profile)
        check(target["labels"].tolist() == labels and target["area"].tolist() == [180.0] * len(CLASSES), name)
        profiles[name] = dict(model_labels=labels, num_classes=profile.num_classes, background=profile.background_label)
        if name == "sliding_window":
            item = next(window_context("visdrone2019", "train"))
            check(item["image"]["split"] == "train" and item["has_ground_truth"] and
                  item["background_class_id"] == 5, "Sliding Window metadata")
            continue
        data = DetectionDataset("visdrone2019", "train", name)
        index = next(i for i, row in enumerate(data.rows) if row["annotation_status"] == "partial_gt")
        first = data[index]
        second = data[index + 1]
        images, targets, metadata = detection_collate([first, second])
        image, labels, meta = images[0], targets[0], metadata[0]
        check(image.dtype == torch.float32 and image.shape[0] == 3 and image.min() >= 0 and image.max() <= 1, name)
        check(labels["boxes"].ndim == 2 and labels["boxes"].shape[1] == 4 and labels["labels"].dtype == torch.int64, name)
        check(meta["annotations"]["image_id"] == meta["image"]["image_id"], name)
        check(all(profile.decode(idx) in range(5) for idx in labels["labels"].tolist()), name)
    data = DetectionDataset("bdd100k", "train", "ssd300_vgg16")
    i = next(i for i, row in enumerate(data.rows) if row["negative_eligible"])
    _, target, _ = data[i]
    check(target["boxes"].shape == (0, 4) and target["labels"].numel() == 0, "Verified negative")
    test = DetectionDataset("visdrone2019", "test-challenge", "retinanet_resnet50_fpn")
    _, target, meta = test[0]
    check(target is None and meta["image"]["status"] == "unlabeled_test", "Withheld GT must not look like a negative")
    return {"torch": torch.__version__, "torchvision": torchvision.__version__, "profiles": profiles}


def export_statistics():
    folder = REPORTS / "statistics"
    facts = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["splits"]
    splits, classes = [], []
    for key, counts in facts.items():
        dataset, split = key.split("/")
        for phase, metrics in counts.items():
            values = metrics["target_boxes_by_class"]
            sizes = metrics["target_area_bins"]
            common = {"dataset": dataset, "split": split, "phase": phase}
            splits.append(dict(**common, images=metrics["images"], pending_review=metrics["pending_review_images"],
                               accepted=metrics["statuses"].get("accepted", 0),
                               excluded=metrics["statuses"].get("excluded", 0),
                               quarantined=metrics["statuses"].get("quarantined", 0),
                               missing_gt=metrics["statuses"].get("missing_gt", 0),
                               unlabeled_test=metrics["statuses"].get("unlabeled_test", 0),
                               source_bbox_rows=metrics["source_bbox_rows"],
                               raw_target_rows=metrics["target_boxes_total_including_invalid"],
                               valid_targets=metrics["valid_target_boxes"],
                               negatives=metrics["valid_negative_images"],
                               source_ignore_rows=metrics["ignore_source_regions"],
                               valid_ignore_regions=metrics["valid_ignore_regions"],
                               images_with_ignore=metrics["images_with_valid_ignore"],
                               other_annotations=metrics["other_annotations"],
                               others_id_11=metrics["others_id_11"], invalid=metrics["invalid_annotations"],
                               small=sizes.get("small", 0), medium=sizes.get("medium", 0), large=sizes.get("large", 0),
                               max_min_class_ratio=round(max(values.values()) / min(values.values()), 4)
                               if len(values) == len(CLASSES) else ""))
            for index, name in enumerate(CLASSES):
                classes.append(dict(**common, class_id=index, class_name=name,
                                    boxes=values.get(name, 0), images=metrics["target_images_by_class"].get(name, 0)))
    write_csv(folder / "split_summary.csv", splits, tuple(splits[0]))
    write_csv(folder / "class_distribution.csv", classes, tuple(classes[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readers-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((OUTPUT / "build_manifest.json").read_text(encoding="utf-8"))
    if not args.readers_only:
        for path, expected in manifest["sha256"].items():
            check(sha256(OUTPUT / path) == expected, f"Derived hash differs: {path}")
    result = {"status": "PASS", "cpu_readers": smoke_test()}
    if not args.readers_only:
        result["full_validation"] = validate_records()
        result["build_manifest_sha256"] = sha256(OUTPUT / "build_manifest.json")
        export_statistics()
        write_json(REPORTS / "statistics/validation.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
