"""Read the audited DET releases without writing under their source paths."""

import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from audit_datasets import iter_json_array

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "reports/data_audit"
OUTPUT = ROOT / "data/processed/detection"
REPORTS = ROOT / "reports/data_cleaning"
CLASSES = ("pedestrian", "motorcycle", "car", "bus", "truck")
BDD = {"person": 0, "motor": 1, "car": 2, "bus": 3, "truck": 4}
VIS = {1: 0, 10: 1, 4: 2, 9: 3, 6: 4}
VIS_NAMES = ("ignored regions", "pedestrian", "people", "bicycle", "car", "van",
             "truck", "tricycle", "awning-tricycle", "bus", "motor", "others")
SPLITS = {"bdd100k": ("train", "val", "test"),
          "visdrone2019": ("train", "val", "test-dev", "test-challenge")}
AUDIT_NAMES = {"bdd100k": "BDD100K", "visdrone2019": "VisDrone2019"}


def groups():
    for dataset, splits in SPLITS.items():
        for split in splits:
            yield dataset, split


def locations(dataset, split):
    if dataset == "bdd100k":
        folder = ROOT / "data/BDD100K" / split
        if split == "test":
            return folder, None
        return folder / "images", folder / f"annotations/bdd100k_labels_images_{split}.json"
    folder = ROOT / f"data/VisDrone2019/VisDrone2019-DET-{split}"
    return folder / "images", None if split == "test-challenge" else folder / "annotations"


def audit_key(dataset, split):
    return f"{AUDIT_NAMES[dataset]}_DET_{split}"


def rel(path):
    return path.relative_to(ROOT).as_posix()


def json_lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def image_inventory(dataset, split):
    return list(json_lines(AUDIT / f"statistics/images_{audit_key(dataset, split)}.jsonl.gz"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bdd_rows(path):
    for record in iter_json_array(path):
        yield record["name"], record


def vis_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for line, raw in enumerate(csv.reader(stream), 1):
            if not raw:
                continue
            if raw[-1] == "":
                raw.pop()
            if len(raw) != 8:
                raise ValueError(f"Expected eight VisDrone fields in {path}:{line}")
            yield line, raw, tuple(map(int, raw))


def raw_bbox(dataset, raw):
    if dataset == "bdd100k":
        box = raw.get("box2d")
        return [box[k] for k in ("x1", "y1", "x2", "y2")] if box is not None else None
    return list(map(int, raw[:4]))


def xyxy(dataset, coords):
    if coords is None:
        return None
    x, y, u, v = coords
    return [x, y, x + u, y + v] if dataset == "visdrone2019" else list(coords)


def source_items(dataset, payload):
    if dataset == "bdd100k":
        for index, row in enumerate(payload.get("labels", []), 1):
            yield f"{index}:{row.get('id', '')}", row.get("category"), None, row
    else:
        for index, raw, fields in payload:
            yield str(index), fields[5], fields[4], raw


def exact_groups():
    by_hash = defaultdict(list)
    for row in read_csv(AUDIT / "issues/exact_duplicates_core.csv"):
        by_hash[row["sha256"]].append(row["image_path"])
    return by_hash
