"""Decode local source images and record geometry and fingerprints."""

import argparse
import gzip
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

REPORT = Path(__file__).resolve().parents[1]
PROJECT = REPORT.parents[1]
DATA = PROJECT / "data"
STATS = REPORT / "statistics"


def groups():
    for split in ("train", "val", "test"):
        root = DATA / "BDD100K" / split
        yield "BDD100K", "DET", split, root if split == "test" else root / "images"
    for split in ("train", "val", "test-dev", "test-challenge"):
        yield "VisDrone2019", "DET", split, DATA / f"VisDrone2019/VisDrone2019-DET-{split}/images"
    for split in ("train", "test"):
        yield "MOT20", "MOT", split, DATA / "MOT20" / split
    for split in ("train", "val", "test", "test-dev"):
        bdd = DATA / "BDD100K/MOT/bdd100k/images/track" / split
        vis = DATA / f"VisDrone2019/MOT/VisDrone2019-MOT-{split}/sequences"
        for dataset, root in (("BDD100K", bdd), ("VisDrone2019", vis)):
            if root.is_dir():
                yield dataset, "MOT", split, root


def scan_image(path):
    key = path.relative_to(PROJECT).as_posix()
    row = {"path": key}
    try:
        data = path.read_bytes()
        row["bytes"] = len(data)
        if not data:
            row["error"] = "zero_byte_image"
            return row
        row["sha256"] = hashlib.sha256(data).hexdigest()
        height, width = jpeg_size(data)
        gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        if gray is None:
            row["error"] = "decode_failed"
            return row
        row["wh"] = [width, height]
        mini = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
        row["dhash"] = np.packbits((mini[:, 1:] > mini[:, :-1]).ravel()).tobytes().hex()
        if data[:2] == b"\xff\xd8" and data.rfind(b"\xff\xd9") < 0:
            row["error"] = "missing_jpeg_end_marker"
    except (OSError, ValueError, cv2.error) as exc:
        row.update(error="image_read_error", detail=str(exc))
    return row


def jpeg_size(data):
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("JPEG start marker absent")
    pos = 2
    while pos + 9 < len(data):
        if data[pos] != 255:
            break
        while data[pos] == 255:
            pos += 1
        marker = data[pos]
        pos += 1
        length = int.from_bytes(data[pos:pos + 2], "big")
        if marker in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
            height = int.from_bytes(data[pos + 3:pos + 5], "big")
            width = int.from_bytes(data[pos + 5:pos + 7], "big")
            if width > 0 and height > 0:
                return height, width
            break
        if length < 2 or marker == 0xDA:
            break
        pos += length
    raise ValueError("JPEG dimensions could not be read")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("core", "supplemental", "all"), default="all")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    parser.add_argument("--reuse", action="store_true", help="Keep completed image manifests")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    STATS.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for dataset, component, split, directory in groups():
            is_core = component == "DET" or dataset == "MOT20"
            if args.scope != "all" and (args.scope == "core") != is_core:
                continue
            name = f"{dataset}_{component}_{split}"
            target = STATS / f"images_{name}.jsonl.gz"
            if args.reuse and target.is_file():
                continue
            paths = sorted(directory.rglob("*.jpg"))
            temporary = target.with_suffix(".tmp")
            with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as output:
                for start in range(0, len(paths), 1024):
                    for row in pool.map(scan_image, paths[start:start + 1024]):
                        output.write(json.dumps(row, separators=(",", ":")) + "\n")
                    if start % 10240 == 0:
                        print(f"{name}: {min(start + 1024, len(paths))}/{len(paths)}", flush=True)
            temporary.replace(target)
            print(f"Completed {name}: {len(paths)}", flush=True)


if __name__ == "__main__":
    main()
