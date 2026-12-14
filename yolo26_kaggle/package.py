"""Export the locked P04 annotations and YOLO26 Kaggle runtime."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from detection_data.sources import CLASSES, OUTPUT, ROOT, sha256
from kaggle_baselines.data import GROUPS, RELEASE, ImageRoots, reader, release_files, selected_rows
from kaggle_baselines.package_dataset import image_name


def export(images, output):
    release_files(OUTPUT)
    reference = json.loads(images.with_name("dataset_integrity.json").read_text(encoding="utf-8"))
    image_digest = sha256(images)
    if reference["release_sha256"] != RELEASE or reference["archive_sha256"] != image_digest:
        raise ValueError("The image archive differs from the verified P04 release")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    pending = output.with_suffix(".partial")

    with ZipFile(images) as source_zip, ZipFile(pending, "x", ZIP_DEFLATED) as package:
        archived = {name for name in source_zip.namelist() if name.startswith("images/") and not name.endswith("/")}
        seen = set()
        stats = {}
        records_sha256 = {}
        for split in ("train", "val"):
            digest = hashlib.sha256()
            with package.open(f"{split}.jsonl", "w") as target:
                for source, group_split in GROUPS:
                    if group_split != split:
                        continue
                    rows = selected_rows(OUTPUT, source, split)
                    dataset = reader(source, split, "retinanet_resnet50_fpn", OUTPUT,
                                     ImageRoots.local(), include_riders=True)
                    boxes, regions, with_ignore, promoted = Counter(), 0, 0, 0
                    with dataset.annotations.open("rb") as stream:
                        for row in rows:
                            name = image_name(source, split, row)
                            if name not in archived or name in seen:
                                raise ValueError(f"Missing or duplicate P04 image: {name}")
                            seen.add(name)
                            record = dataset.read_annotation(stream, row)
                            gt = [[*item["bbox_xyxy"], item["class_id"]]
                                  for item in record["positive_annotations"]]
                            ignore = [item["bbox_xyxy"] for item in record["ignore_regions"]]
                            height, width = row["height"], row["width"]
                            for x1, y1, x2, y2, *_ in (*gt, *ignore):
                                if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                                    raise ValueError(f"Invalid P04 box: {name}")
                            promoted += sum(item["source_class_name"] == dataset.additional_pedestrian_label
                                            for item in record["positive_annotations"])
                            boxes.update(CLASSES[item[4]] for item in gt)
                            regions += len(ignore)
                            with_ignore += bool(ignore)
                            item = [name, height, width, gt, ignore]
                            line = (json.dumps(item, separators=(",", ":")) + "\n").encode()
                            digest.update(line)
                            target.write(line)
                    stats[f"{source}/{split}"] = dict(images=len(rows), classes=dict(boxes),
                                                     promoted_pedestrians=promoted, ignore_regions=regions,
                                                     images_with_ignore=with_ignore)
            records_sha256[split] = digest.hexdigest()
        if seen != archived:
            raise ValueError("Unexpected extra image in the P04 archive")

        manifest = dict(schema=1, p04_release_sha256=RELEASE, p04_image_archive_sha256=image_digest,
                        classes=CLASSES, include_riders=True, splits=stats, records_sha256=records_sha256)
        package.writestr("yolo26_data_manifest.json", json.dumps(manifest, indent=2) + "\n")
        for name in ("yolo26_kaggle/runtime.py", "p05/evaluation.py", "detection_data/sources.py",
                     "audit_datasets.py", "dataset_status.py"):
            package.write(ROOT / name, name)
    with ZipFile(pending) as package:
        corrupt = package.testzip()
        if corrupt:
            raise ValueError(f"ZIP CRC failed: {corrupt}")
    pending.replace(output)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.images, args.output)
