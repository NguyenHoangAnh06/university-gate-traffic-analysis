"""Render exact duplicates and selected near-hash and source-name pairs for review."""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from leakage import load
from make_visuals import FIGURES, place, read_image, write_image
from scan_images import PROJECT, REPORT, STATS


def pairs():
    result = []
    with (REPORT / "issues/exact_duplicates_core.csv").open(encoding="utf-8", newline="") as source:
        digests = defaultdict(list)
        for row in csv.DictReader(source):
            digests[row["sha256"]].append(row["image_path"])
    for paths in digests.values():
        result.append(("same SHA-256", *paths))
    with gzip.open(REPORT / "issues/near_examples_core.csv.gz", "rt", encoding="utf-8", newline="") as source:
        groups = defaultdict(list)
        for row in csv.DictReader(source):
            first, second = row["comparison"].split(" | ")
            if first == second:
                continue
            a, b = row["first_image"], row["second_image"]
            if any(a in entries and b in entries for entries in digests.values()):
                continue
            group = groups[row["comparison"]]
            if len(group) < 4:
                group.append((f"dHash distance {row['hamming_distance']}", a, b))
        for group in groups.values():
            result.extend(group)
    return result


def named_visdrone_pairs():
    all_data = json.loads((STATS / "leakage_all.json").read_text(encoding="utf-8"))
    candidates = set()
    for key, record in all_data["sequence_or_source_name_overlap"].items():
        if "VisDrone2019" in key:
            candidates.update(record["examples"])
    buckets = defaultdict(lambda: defaultdict(list))
    for group, row, sequence, _ in load("all"):
        if group.startswith("VisDrone2019/") and sequence in candidates and row.get("dhash"):
            buckets[sequence][group].append((int(row["dhash"], 16), row["path"]))
    for name, groups in sorted(buckets.items()):
        for first, first_images in groups.items():
            if "/DET/" not in first:
                continue
            for second, second_images in groups.items():
                if "/MOT/" not in second:
                    continue
                distance, a, b = min(((ash ^ bsh).bit_count(), a, b)
                                     for ash, a in first_images for bsh, b in second_images)
                yield f"VisDrone source {name}; dHash {distance}", a, b


def main():
    FIGURES.mkdir(exist_ok=True)
    comparisons = pairs() + list(named_visdrone_pairs())
    with (REPORT / "issues/similarity_review_pairs.csv").open("w", encoding="utf-8", newline="") as source:
        writer = csv.writer(source)
        writer.writerow(("pair_id", "reason", "first_image", "second_image"))
        for i, (reason, a, b) in enumerate(comparisons, 1):
            writer.writerow((i, reason, a, b))
    for start in range(0, len(comparisons), 5):
        rows = comparisons[start:start + 5]
        canvas = np.full((len(rows) * 210, 970, 3), 25, dtype=np.uint8)
        for i, (reason, a, b) in enumerate(rows):
            top = i * 210
            cv2.putText(canvas, f"{start + i + 1:02d} | {reason}", (12, top + 18), 0, .5, (255, 255, 255), 1)
            for column, file in enumerate((a, b)):
                left = column * 485
                path = PurePosixPath(file)
                text = f"{path.parent.name if 'VisDrone' not in file else str(path).split('/')[2]} / {path.stem}"
                cv2.putText(canvas, text, (left + 12, top + 202), 0, .40, (235, 235, 235), 1)
                place(canvas, read_image(PROJECT / Path(file)), left + 5, top + 25, 475, 160)
        write_image(FIGURES / f"similarity_review_{start // 5 + 1:02d}.jpg", canvas)


if __name__ == "__main__":
    main()
