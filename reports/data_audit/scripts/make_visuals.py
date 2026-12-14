"""Write deterministic review samples, contact sheets and distribution charts."""

import argparse
import csv
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from audit_annotations import BDD_MAP, MOT_NAMES, VIS_MAP, VIS_NAMES, json_lines
from scan_images import PROJECT, REPORT, STATS

FIGURES = REPORT / "visualizations"
SAMPLES = REPORT / "samples"
TARGETS = ("pedestrian", "motorcycle", "car", "bus", "truck")
COLORS = ((50, 250, 125), (255, 168, 55), (0, 205, 255), (230, 155, 250), (55, 115, 250))


def read_image(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def write_image(path, image):
    ok, result = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 89])
    if not ok:
        raise ValueError(f"Cannot encode {path}")
    path.write_bytes(result.tobytes())


def label_for(dataset, label):
    if dataset == "BDD100K":
        goal = BDD_MAP.get(label)
        return str(label), goal
    if dataset == "VisDrone2019":
        return f"{label} {VIS_NAMES.get(label, 'undefined')}", VIS_MAP.get(label)
    return f"{label} {MOT_NAMES.get(label, 'undefined')}", "pedestrian" if label == 1 else None


def overlay(image, dataset, rows):
    result = image.copy()
    for attributes in sorted(rows, key=lambda row: not row[3]):
        _, source, coordinates, ignore = attributes
        if not all(math.isfinite(v) for v in coordinates):
            continue
        label, goal = label_for(dataset, source)
        color = (255, 90, 220) if ignore else COLORS[TARGETS.index(goal)] if goal else (185, 185, 185)
        x, y, x2, y2 = (int(np.clip(round(v), -2**20, 2**20)) for v in coordinates)
        if x2 < x or y2 < y:
            continue
        cv2.rectangle(result, (x, y), (x2, y2), color, 1 if dataset == "MOT20" else 2)
        caption = ("IGN " if ignore else "") + label
        if dataset == "BDD100K" and goal:
            caption += f" [{TARGETS.index(goal)}]"
        size = .32 if dataset == "MOT20" else .45
        origin = (max(x, 0), max(10, y - 3))
        cv2.putText(result, caption, origin, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(result, caption, origin, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
    return result


def candidates(dataset):
    sources = sorted(STATS.glob(f"candidates_{dataset}_*.json"))
    data = [(path.stem.partition(f"_{dataset}_")[2].split("_", 1)[1],
             json.loads(path.read_text(encoding="utf-8"))) for path in sources]
    selected = {}

    def pick(tag, quota, split=None):
        pools = [groups.get(tag, []) for group, groups in data if split is None or group == split]
        count = 0
        for i in range(max(map(len, pools), default=0)):
            for pool in pools:
                if i >= len(pool):
                    continue
                row = pool[i]
                if row[0] in selected:
                    continue
                selected[row[0]] = (row, tag)
                count += 1
                if count == quota:
                    return

    for issue in ("fully_outside", "zero_side", "negative_side", "iou_ge_0_95",
                  "duplicate_geometry", "partially_outside", "unusual_box_size"):
        pick(issue, 3)
    if dataset == "MOT20":
        for sequence in ("MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"):
            pick(sequence, 12)
    for tag in ("low_density", "medium_density", "high_density", "small_box", "medium_box", "large_box",
                "occluded", "truncated", "ignore", "night", "dawn/dusk", "bus", "truck", "motorcycle"):
        if len(selected) < 80:
            pick(tag, 3)
    if dataset == "MOT20":
        test = list(json_lines(STATS / "images_MOT20_MOT_test.jsonl.gz"))
        for sequence in ("MOT20-04", "MOT20-06", "MOT20-07", "MOT20-08"):
            rows = [row for row in test if f"/{sequence}/" in row["path"] and "wh" in row]
            for i in (len(rows) // 4, len(rows) * 3 // 4):
                entry = rows[i]
                selected[entry["path"]] = ([entry["path"], "", [], ["private_GT"], entry["wh"], 0], "private_GT")
        for sequence in ("MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"):
            if len(selected) < 100:
                pick(sequence, min(5, 100 - len(selected)))
    if dataset != "MOT20":
        for split in ("train", "val", "test-dev"):
            if len(selected) < 100:
                pick("random", min(6, 100 - len(selected)), split)
    if len(selected) < 100:
        pick("random", 100 - len(selected))
    for tag in sorted({tag for _, groups in data for tag in groups}):
        if len(selected) == 100:
            break
        pick(tag, min(4, 100 - len(selected)))
    for tag in sorted({tag for _, groups in data for tag in groups}):
        if len(selected) == 100:
            break
        pick(tag, 100 - len(selected))
    if len(selected) != 100:
        raise ValueError(f"{dataset}: selected {len(selected)} review samples")
    return selected


def place(canvas, image, left, top, width, height):
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    y = top + (height - resized.shape[0]) // 2
    x = left + (width - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized


def contact_sheets(dataset, cards, views):
    width, height, cols, rows = 420, 245, 4, 4
    panel_count = cols * rows
    for start in range(0, len(cards), panel_count):
        canvas = np.full((height * rows, width * cols, 3), 24, dtype=np.uint8)
        for i, (name, reason, gt) in enumerate(cards[start:start + panel_count]):
            col, row = i % cols, i // cols
            x, y = col * width, row * height
            cv2.putText(canvas, f"{name} | {reason}" + (" | GT withheld" if not gt else ""),
                        (x + 9, y + 17), 0, .48, (255, 255, 255), 1, cv2.LINE_AA)
            place(canvas, read_image(views / f"{name}.jpg"), x + 4, y + 25, width - 8, height - 29)
        write_image(FIGURES / f"{dataset}_review_{start // panel_count + 1:02d}.jpg", canvas)


def make_samples(dataset):
    folder = SAMPLES / dataset
    raw, views = folder / "original", folder / "overlay"
    for directory in (raw, views):
        directory.mkdir(parents=True, exist_ok=True)
    cards = []
    with (folder / "index.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("sample_id", "source_path", "annotation_path", "selection", "tags", "width", "height",
                         "non_ignored_boxes", "gt_available"))
        for number, (row, reason) in enumerate(candidates(dataset).values(), 1):
            path, annotation, boxes, tags, dimensions, count = row
            name = f"{number:03d}"
            image = PROJECT / path
            shutil.copyfile(image, raw / f"{name}.jpg")
            write_image(views / f"{name}.jpg", overlay(read_image(image), dataset, boxes))
            cards.append((name, reason, bool(annotation)))
            writer.writerow((name, path, annotation, reason, "|".join(tags), *dimensions, count,
                             "yes" if annotation else "no"))
    contact_sheets(dataset, cards, views)


def charts():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"BDD100K": "BDD100K DET", "VisDrone2019": "VisDrone2019 DET", "MOT20": "MOT20"}
    data = [json.loads((STATS / f"annotations_{group}.json").read_text(encoding="utf-8"))
            for group in ("BDD100K_DET_train", "VisDrone2019_DET_train", "MOT20_MOT_train")]
    colors = ("#3a6a91", "#2b8877", "#be6f48")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    for index, (stats, label, color) in enumerate(zip(data, names.values(), colors)):
        for ax, key, categories in ((axes[0], "target_boxes", TARGETS),
                                    (axes[1], "positive_sizes", ("small", "medium", "large"))):
            numbers = [stats[key].get(k, 0) for k in categories]
            if key == "positive_sizes":
                numbers = [100 * n / sum(numbers) for n in numbers]
            ax.bar(np.arange(len(categories)) + (index - 1) * .24, numbers, .23, color=color, label=label)
            ax.set_xticks(np.arange(len(categories)), categories)
            ax.grid(axis="y", alpha=.24)
            ax.set_axisbelow(True)
    axes[0].set_title("Target boxes by class")
    axes[0].set_ylabel("Box count (log scale)")
    axes[0].set_yscale("log")
    axes[1].set_title("Native-pixel box area")
    axes[1].set_ylabel("Share of non-ignored valid-size boxes (%)")
    axes[1].legend(loc="upper right")
    fig.suptitle("Source train splits")
    fig.savefig(FIGURES / "train_distributions.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    titles = (
        ("width", "Width (px)"),
        ("height", "Height (px)"),
        ("sqrt_area", "Square root of area (px)"),
        ("aspect_ratio_times_8", "Aspect ratio (width / height)"),
    )
    for ax, (key, title) in zip(axes.flat, titles):
        factor = 8 if key == "aspect_ratio_times_8" else 1
        for stats, label, color in zip(data, names.values(), colors):
            limits = np.asarray(stats["histogram_edges"]) / factor
            edges = np.r_[limits[0] / 2, limits, limits[-1] * 2]
            counts = np.array(stats["histograms"][key])
            ax.stairs(100 * counts / counts.sum(), edges, color=color, label=label, linewidth=2)
        ax.set_xscale("log", base=2)
        ax.set_title(title)
        ax.set_ylabel("Share of boxes (%)")
        ax.grid(axis="y", alpha=.24)
    axes[0, 0].legend()
    fig.suptitle("Train box geometry at source resolution")
    fig.savefig(FIGURES / "train_box_geometry.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("BDD100K", "VisDrone2019", "MOT20"))
    args = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    for dataset in (args.only,) if args.only else ("BDD100K", "VisDrone2019", "MOT20"):
        make_samples(dataset)
        print(f"Completed 100 {dataset} samples", flush=True)
    if not args.only:
        charts()


if __name__ == "__main__":
    main()
