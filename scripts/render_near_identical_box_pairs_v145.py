"""Render a visual audit gallery for persistent near-identical V145 boxes."""

import argparse
import csv
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw


PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT / "data" / "manifest.csv"
MAP_DIR = PROJECT / "data" / "frame_mapping_sampled" / "candidate"


def choose_frame(group):
    start, end = max(group["overlap_runs"], key=lambda run: run[1] - run[0])
    return start + (end - start) // 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, default=145)
    args = parser.parse_args()
    audit_path = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / f"near_identical_box_pairs_v{args.version}.json"
    out = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / f"near_identical_box_pairs_v{args.version}_review"
    out.mkdir(parents=True, exist_ok=True)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    manifests = {row["video_id"]: row for row in csv.DictReader(MANIFEST.open(encoding="utf-8-sig", newline=""))}
    # Review recurrent class-conflict and same-class duplicate patterns first.
    wanted = {
        ("bicycle", "motorcycle"): 12,
        ("car", "motorcycle"): 8,
        ("car", "truck"): 10,
        ("bus", "truck"): 8,
        ("bus", "car"): 5,
        ("car", "car"): 5,
        ("motorcycle", "person"): 12,
    }
    chosen = []
    for class_pair, limit in wanted.items():
        matches = [g for g in audit["pairs"]
                   if tuple(sorted((g["track_a"]["class"], g["track_b"]["class"]))) == class_pair
                   and g["overlap_frames"] >= 3]
        chosen.extend(sorted(matches, key=lambda g: (g["overlap_frames"], g["iou_median"]), reverse=True)[:limit])
    # Deduplicate while preserving ranked order.
    unique = {}
    for group in chosen:
        key = (group["video"], group["track_a"]["id"], group["track_a"]["class"],
               group["track_b"]["id"], group["track_b"]["class"])
        unique[key] = group
    chosen = list(unique.values())

    needed_frames = {}
    for group in chosen:
        needed_frames.setdefault(group["video"], set()).add(choose_frame(group))

    # Mapping tables keep the sampled label frame aligned to its exact source frame.
    maps = {}
    for video in {g["video"] for g in chosen}:
        with (MAP_DIR / f"{video}.csv").open(encoding="utf-8-sig", newline="") as stream:
            maps[video] = {int(row["canonical_frame_index"]): int(row["source_frame_idx"])
                           for row in csv.DictReader(stream)}

    frame_data = {}
    label_dir = PROJECT / "review" / "tracker_all13" / f"botsort_by_class_60_repaired_v{args.version}"
    for video, requested in needed_frames.items():
        frame_data[video] = {}
        with (label_dir / f"{video}.jsonl").open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                if frame in requested:
                    frame_data[video][frame] = json.loads(line)["detections"]
                if frame > max(requested):
                    break

    panels = []
    for index, group in enumerate(chosen, start=1):
        video = group["video"]
        frame = choose_frame(group)
        source = PROJECT.parent / manifests[video]["source_path"]
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source video: {source}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, maps[video][frame])
        ok, bgr = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"Cannot read {video}:{frame} source frame {maps[video][frame]}")
        image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        labels = frame_data[video][frame]
        pair = [(group["track_a"]["id"], group["track_a"]["class"], (0, 255, 90)),
                (group["track_b"]["id"], group["track_b"]["class"], (255, 150, 0))]
        draw = ImageDraw.Draw(image)
        selected_boxes = []
        for tid, cls, color in pair:
            match = next((row for row in labels if row.get("track_id") == tid and row.get("class") == cls), None)
            if match:
                box = match["xyxy"]
                draw.rectangle(box, outline=color, width=4)
                draw.text((box[0], max(0, box[1] - 22)), f"{cls} {tid}", fill=color, stroke_width=2, stroke_fill="black")
                selected_boxes.append(box)
        if selected_boxes:
            x1 = min(box[0] for box in selected_boxes); y1 = min(box[1] for box in selected_boxes)
            x2 = max(box[2] for box in selected_boxes); y2 = max(box[3] for box in selected_boxes)
            pad_x = max(60, (x2 - x1) * 1.5); pad_y = max(50, (y2 - y1) * 1.5)
            crop = image.crop((max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y)),
                               min(image.width, int(x2 + pad_x)), min(image.height, int(y2 + pad_y))))
        else:
            crop = image
        crop.thumbnail((460, 260))
        panel = Image.new("RGB", (480, 310), (32, 32, 32))
        panel.paste(crop, ((480 - crop.width) // 2, 38 + (260 - crop.height) // 2))
        draw = ImageDraw.Draw(panel)
        title = (f"{index:02d} {video} f{frame} | "
                 f"{group['track_a']['class']}:{group['track_a']['id']} ↔ "
                 f"{group['track_b']['class']}:{group['track_b']['id']} | "
                 f"n={group['overlap_frames']} IoU={group['iou_median']:.2f}")
        draw.text((6, 5), title, fill="white")
        panels.append(panel)

    for start in range(0, len(panels), 12):
        page = panels[start:start + 12]
        canvas = Image.new("RGB", (1920, 930), (22, 22, 22))
        for offset, panel in enumerate(page):
            canvas.paste(panel, ((offset % 4) * 480, (offset // 4) * 310))
        canvas.save(out / f"page_{start // 12 + 1:02d}.jpg", quality=92)
    (out / "manifest.json").write_text(json.dumps({
        "source_audit": str(audit_path.relative_to(PROJECT)),
        "source_version": args.version,
        "selected_pairs": len(chosen),
        "selection": {"min_overlap_frames": 3,
                      "per_class_pair_limit": {f"{a}|{b}": n for (a, b), n in wanted.items()}},
        "pairs": [{"index": i + 1, "video": g["video"], "frame": choose_frame(g),
                   "track_a": g["track_a"], "track_b": g["track_b"],
                   "overlap_frames": g["overlap_frames"], "iou_median": g["iou_median"]}
                  for i, g in enumerate(chosen)],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Rendered {len(chosen)} pairs to {out}")


if __name__ == "__main__":
    main()
