"""Build and read a small, locked Train and Validation sample for batch trials."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

from torch.utils.data import ConcatDataset

from combined_dataset_retinanet_baseline.data import MODEL, verify_artifacts
from detection_data.dataset import DetectionDataset, annotation_record
from detection_data.sources import CLASSES, ROOT, sha256
from p05.pipeline import RELEASE

COUNTS = {"train": {"bdd100k": 1464, "visdrone2019": 136},
          "val": {"bdd100k": 300, "visdrone2019": 160}}
SEED = 42


def manifest_name(source, split):
    return f"{source}-{split}.jsonl"


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def build(directory):
    """Sample uniform random membership within each source and split."""
    references = verify_artifacts()
    selected = {}
    source_files = {}
    counts = {}
    image_ids, numeric_ids, train_hashes, validation_hashes = set(), set(), set(), set()
    for split, sources in COUNTS.items():
        counts[split] = {}
        for source, size in sources.items():
            dataset = DetectionDataset(source, split, MODEL)
            rng = random.Random(f"{SEED}:{source}:{split}")
            rows = rng.sample(dataset.rows, size)
            classes = Counter()
            ignored_images = 0
            filename = manifest_name(source, split)
            with dataset.annotations.open("rb") as stream:
                for row in rows:
                    image_id, numeric_id = row["image_id"], row["numeric_image_id"]
                    if image_id in image_ids or numeric_id in numeric_ids:
                        raise ValueError(f"Duplicate image identity: {image_id}")
                    image_ids.add(image_id)
                    numeric_ids.add(numeric_id)
                    (train_hashes if split == "train" else validation_hashes).add(row["sha256"])
                    if not (ROOT / row["source_image_path"]).is_file():
                        raise FileNotFoundError(row["source_image_path"])
                    annotation = annotation_record(stream, row)
                    if annotation is None:
                        raise ValueError(f"Missing annotation: {image_id}")
                    classes.update(box["class_id"] for box in annotation["positive_annotations"])
                    ignored_images += bool(annotation["ignore_regions"])
            if set(classes) != set(range(len(CLASSES))):
                raise ValueError(f"Sample {source}/{split} lacks a required class")
            if source == "visdrone2019" and not 0 < ignored_images < size:
                raise ValueError(f"Sample {source}/{split} needs images both with and without Ignore regions")
            selected[filename] = rows
            counts[split][source] = {
                "images": size,
                "positive_boxes": sum(classes.values()),
                "gt_by_class": {name: classes[i] for i, name in enumerate(CLASSES)},
                "images_with_ignore": ignored_images,
            }
            for name in (f"{source}/manifests/{split}.jsonl", f"{source}/annotations/{split}.jsonl.gz"):
                source_files[name] = references[name]
    if overlap := train_hashes & validation_hashes:
        raise ValueError(f"Train and Validation share {len(overlap)} image hashes")

    directory.mkdir(parents=True, exist_ok=False)
    files = {}
    for filename, rows in selected.items():
        path = directory / filename
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        files[filename] = sha256(path)
    metadata = dict(seed=SEED, release_sha256=RELEASE, project_root=str(ROOT), counts=counts,
                    sampling="uniform_without_replacement_per_source_and_split",
                    exact_train_validation_hash_overlap=0, image_files_copied=0,
                    manifest_sha256=files, source_files=source_files)
    (directory / "sample.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def load(directory):
    """Return the existing detection readers with only the locked sample rows."""
    metadata = json.loads((directory / "sample.json").read_text(encoding="utf-8"))
    references = verify_artifacts()
    if metadata["release_sha256"] != RELEASE or any(references[name]["sha256"] != ref["sha256"]
                                                     for name, ref in metadata["source_files"].items()):
        raise ValueError("Batch sample was prepared against different source artifacts")
    datasets = {}
    for split, sources in COUNTS.items():
        datasets[split] = {}
        for source in sources:
            filename = manifest_name(source, split)
            path = directory / filename
            if sha256(path) != metadata["manifest_sha256"][filename]:
                raise ValueError(f"Batch sample manifest changed: {filename}")
            dataset = DetectionDataset(source, split, MODEL)
            rows = read_jsonl(path)
            approved = {row["image_id"]: row for row in dataset.rows}
            if (len(rows) != metadata["counts"][split][source]["images"] or
                    any(approved.get(row["image_id"]) != row for row in rows)):
                raise ValueError(f"Batch sample no longer matches the approved split: {filename}")
            dataset.rows = rows
            datasets[split][source] = dataset
    return ConcatDataset(list(datasets["train"].values())), datasets["val"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    metadata = build(args.directory)
    train, val = load(args.directory)
    for dataset in [*train.datasets, *val.values()]:
        image, target, meta = dataset[0]
        assert image.ndim == 3 and target["boxes"].ndim == 2
        assert meta["image"]["image_id"] == dataset.rows[0]["image_id"]
    print(json.dumps(metadata["counts"], indent=2))


if __name__ == "__main__":
    main()
