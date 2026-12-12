"""Portable access to the exact P04 train/val release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PureWindowsPath

from detection_data.dataset import DetectionDataset, manifest_rows
from detection_data.sources import BDD, CLASSES, OUTPUT, ROOT, VIS, sha256

GROUPS = {(source, split): counts[i] for source, counts in {
    "bdd100k": (69437, 10000), "visdrone2019": (6458, 548),
}.items() for i, split in enumerate(("train", "val"))}
EXCLUDED = {("bdd100k", "train"): 563, ("visdrone2019", "train"): 13}
RELEASE = "e32be0bef66e8561af6a94856fa234db33669683bda9044bbba065a040b83b0c"
METADATA = ("build_manifest.json", "class_mapping.json", "dataset_schema.json", "source_lock.json",
            *(f"{source}/{kind}/{split}.{extension}"
              for source, split in GROUPS for kind, extension in
              (("manifests", "jsonl"), ("annotations", "jsonl.gz"))))
SOURCE = ("audit_datasets.py", "dataset_status.py", "detection_data/dataset.py", "detection_data/sources.py",
          "p05/model.py", "p05/evaluation.py", "p05/pipeline.py", "p05/numerics.py",
          "p05/storage.py", "p05/config.json", "tests/test_kaggle_baselines.py")
SOURCE_DIR = ROOT / "kaggle_baselines"


@dataclass(frozen=True)
class ImageRoots:
    """Paths point to the four actual directories containing JPEGs."""
    folders: dict

    @classmethod
    def local(cls):
        from detection_data.sources import locations

        return cls({group: locations(*group)[0] for group in GROUPS})

@dataclass(frozen=True)
class ImageDirectory:
    folder: Path

    def __truediv__(self, manifest_path):
        # Preserve the locked manifest. Source and split select this directory.
        return self.folder / PureWindowsPath(manifest_path).name


def reader(source, split, model, root, images, *, include_riders=False):
    profile = "retinanet_resnet50_fpn" if model == "sliding_window" else model
    return DetectionDataset(source, split, profile, root, ImageDirectory(images.folders[source, split]),
                            include_riders=include_riders)


def release_files(root):
    lock = root / METADATA[0]
    if sha256(lock) != RELEASE:
        raise ValueError("Build manifest differs from the approved P04/RetinaNet release")
    hashes = json.loads(lock.read_text(encoding="utf-8"))["sha256"]
    result = {}
    for name in METADATA:
        digest = sha256(root / name)
        if digest != (RELEASE if name == METADATA[0] else hashes[name]):
            raise ValueError(f"Locked file differs: {name}")
        result[name] = {"sha256": digest, "bytes": (root / name).stat().st_size}
    expected = {"classes": dict(enumerate(CLASSES)), "bdd100k": BDD, "visdrone2019": VIS}
    if json.loads((root / "class_mapping.json").read_text(encoding="utf-8")) != json.loads(json.dumps(expected)):
        raise ValueError("Unexpected class mapping")
    return result


def selected_rows(root, source, split):
    all_rows = list(manifest_rows(source, split, root))
    rows = [row for row in all_rows if row["included_in_split"]]
    group = source, split
    if len(rows) != GROUPS[group] or len(all_rows) - len(rows) != EXCLUDED.get(group, 0):
        raise ValueError(f"Unexpected membership for {source}/{split}: {len(rows)}/{len(all_rows)}")
    if split == "train" and rows != [row for row in all_rows if row["supervised_train"]]:
        raise ValueError(f"Train membership differs from supervised membership: {source}")
    if any(row["annotation_offset"] is None for row in rows):
        raise ValueError(f"Unexpected unlabeled row for {source}/{split}")
    return rows


def verify(root, images, *, hash_images=True, workers=2, references=None):
    files = release_files(root)
    if references:
        running = json.loads(references.read_text(encoding="utf-8"))
        if running["release_sha256"] != RELEASE:
            raise ValueError("The running RetinaNet uses a different release")
        for name, ref in running["files"].items():
            if name in files and (files[name]["sha256"] != ref["sha256"] or
                                  sha256(Path(ref["path"])) != ref["sha256"]):
                raise ValueError(f"RetinaNet artifact differs: {name}")

    results = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for (source, split), expected in GROUPS.items():
            rows = selected_rows(root, source, split)
            folder = ImageDirectory(images.folders[source, split])
            paths = [folder / row["source_image_path"] for row in rows]
            if len(set(paths)) != expected:
                raise ValueError(f"Duplicate image filenames: {source}/{split}")

            def inspect(pair):
                path, row = pair
                size = path.stat().st_size
                if hash_images and sha256(path) != row["sha256"]:
                    raise ValueError(f"JPEG SHA-256 mismatch: {path}")
                return size

            size = sum(pool.map(inspect, zip(paths, rows, strict=True)))
            digest = hashlib.sha256()
            for row in rows:
                digest.update(f"{row['image_id']} {row['sha256']}\n".encode())
            results[f"{source}/{split}"] = dict(images=expected, bytes=size,
                excluded=EXCLUDED.get((source, split), 0), directory=str(folder.folder),
                ordered_id_sha256=digest.hexdigest())
    return dict(release_sha256=RELEASE, verified_jpeg_sha256=hash_images,
                files=files, splits=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=OUTPUT)
    parser.add_argument("--dataset", type=Path, help="Root of an extracted Kaggle Dataset")
    for source, split in GROUPS:
        parser.add_argument(f"--{source}-{split}", type=Path)
    parser.add_argument("--retinanet-references", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    images = (ImageRoots({(source, split): args.dataset / "images" / source / split
                         for source, split in GROUPS}) if args.dataset else ImageRoots.local())
    for group in GROUPS:
        images.folders[group] = getattr(args, "_".join(group)) or images.folders[group]
    evidence = verify(args.dataset or args.processed, images, references=args.retinanet_references)
    report = json.dumps(evidence, indent=2) + "\n"
    if args.report:
        args.report.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
