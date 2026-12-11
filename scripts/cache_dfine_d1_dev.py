"""Run cached D-FINE COCO on the exact external D1 evaluation frames."""
import argparse
import json
import os
from pathlib import Path
import sys

from PIL import Image
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--more-cameras", action="store_true")
    args = parser.parse_args()
    base = Path(os.environ["LOCALAPPDATA"]) / "CampusFlow-GroundingDINO"
    sys.path.insert(0, str(base / "python-packages"))
    os.environ["HF_HOME"] = str(base / "hf-cache")
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    from cache_d1_micro_f1_dev import REPORT, ROOT
    from predict_frozen_campusflow import CLASSES
    import csv

    if args.more_cameras:
        with (REPORT / "rlivit_more_cameras/manifest.csv").open(encoding="utf8") as stream:
            paths = {(f"location_{row['location']}", Path(row["image"]).stem): Path(row["image"])
                     for row in csv.DictReader(stream)}
    else:
        source = Path(json.loads((ROOT / "materialized.json").read_text())["dataset"]).parent
        paths = {(group, Path(path).stem): Path(path) for group in ("day", "night")
                 for path in (source / f"dev_{group}.txt").read_text().splitlines()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    progress = args.output.parent / "PROGRESS.md"
    repo = "ustc-community/dfine-xlarge-coco"
    revision = "ea4f6be7350bbe3c199ec6febc74168346cb5a68"
    processor = AutoImageProcessor.from_pretrained(repo, revision=revision, local_files_only=True)
    model = AutoModelForObjectDetection.from_pretrained(
        repo, revision=revision, local_files_only=True, use_safetensors=True).to("cuda").eval()
    progress.write_text(f"D-FINE {revision}: 0/{len(paths)} frames\n", encoding="utf8")
    pending = args.output.with_suffix(".part")
    with args.reference.open(encoding="utf8") as reference, pending.open("w", encoding="utf8") as out:
        for i, line in enumerate(reference, 1):
            sample = json.loads(line)
            path = paths.pop((sample["group"], sample["frame"]))
            with Image.open(path) as image:
                image = image.convert("RGB")
                inputs = processor(images=image, return_tensors="pt").to("cuda")
                with torch.inference_mode():
                    result = processor.post_process_object_detection(
                        model(**inputs), threshold=.001, target_sizes=[image.size[::-1]])[0]
            predictions = []
            for xyxy, cid, conf in zip(result["boxes"].tolist(), result["labels"].tolist(),
                                       result["scores"].tolist(), strict=True):
                name = model.config.id2label[cid].lower()
                name = "motorcycle" if name == "motorbike" else name
                if name in CLASSES:
                    predictions.append(dict(label=name, conf=conf, xyxy=xyxy))
            sample.pop("before_merge", None)
            sample["predictions"] = predictions
            out.write(json.dumps(sample) + "\n")
            if i % 20 == 0:
                with progress.open("a", encoding="utf8") as log:
                    log.write(f"{i}/{i + len(paths)} frames\n")
    if paths:
        raise ValueError(f"Missing {len(paths)} frames")
    pending.replace(args.output)
    with progress.open("a", encoding="utf8") as log:
        log.write(f"Complete: {i} frames\n")


if __name__ == "__main__":
    main()
