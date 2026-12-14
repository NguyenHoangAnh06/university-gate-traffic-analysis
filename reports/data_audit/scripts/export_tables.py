"""Export source-class distributions and split summaries from audit JSON."""

import csv
import json
from pathlib import Path

from audit_annotations import BDD_MAP, VIS_MAP
from scan_images import STATS


def target(dataset, component, label):
    if dataset == "BDD100K":
        if component == "MOT" and label in ("pedestrian", "motorcycle"):
            return label
        return BDD_MAP.get(label, "")
    if dataset == "VisDrone2019":
        return VIS_MAP.get(int(label), "") if label != "None" else ""
    return "pedestrian" if label == "1" else ""


def main():
    with (STATS / "class_counts.csv").open("w", encoding="utf-8", newline="") as f, (
        STATS / "split_summary.csv"
    ).open("w", encoding="utf-8", newline="") as g:
        classes, splits = csv.writer(f), csv.writer(g)
        classes.writerow(("dataset", "component", "split", "source_label", "source_class_id",
                          "proposed_target_label", "box_rows", "images_containing_class", "non_box_rows"))
        splits.writerow(("dataset", "component", "split", "images", "images_with_gt_record",
                         "gt_boxes", "ignored_rows_for_this_task", "boxes_per_gt_record",
                         "images_with_gt_record_but_no_target", "images_with_gt_record_but_no_boxes",
                         "annotation_files", "resolution_counts"))
        for path in sorted(STATS.glob("annotations_*.json")):
            dataset, component, split = path.stem.removeprefix("annotations_").split("_", 2)
            s = json.loads(path.read_text(encoding="utf-8"))
            counts = s["counts"]
            records, boxes = counts.get("annotation_records", 0), counts.get("box_rows", 0)
            splits.writerow((dataset, component, split, s["images"], records, boxes, counts.get("ignored_box_rows", 0),
                             round(boxes / records, 3) if records else "",
                             counts.get("images_without_target", "") if records else "",
                             counts.get("images_with_zero_boxes", "") if records else "",
                             len(s["annotation_files"]), json.dumps(s["image_dimensions"], sort_keys=True)))
            for code, entry in sorted(s["source_classes"].items()):
                classes.writerow((dataset, component, split, entry["name"], "" if dataset == "BDD100K" else code,
                                  target(dataset, component, code), entry["boxes"], entry["images"], ""))
            for name, count in sorted(s["non_box_labels"].items()):
                classes.writerow((dataset, component, split, name, "", "", 0, "", count))


if __name__ == "__main__":
    main()
