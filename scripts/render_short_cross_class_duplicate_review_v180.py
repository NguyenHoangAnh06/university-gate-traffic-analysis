"""Render the highest-IoU short-track cross-class vehicle pairs in V180."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
AUDIT = ROOT / "gap_redetection_review" / "near_identical_box_pairs_v180.json"
LABELS = ROOT / "botsort_by_class_60_repaired_v180"
MANIFEST = PROJECT / "data" / "manifest.csv"
MAP_DIR = PROJECT / "data" / "frame_mapping_sampled" / "candidate"
OUT = ROOT / "gap_redetection_review" / "short_cross_class_duplicate_review_v180"
VEHICLE_CLASSES = {"motorcycle", "bicycle", "car", "truck", "bus"}
MIN_IOU = 0.98
MAX_SHORT_TRACK = 5


def choose_frames(group):
    frames = sorted({frame for start, end in group["overlap_runs"] for frame in range(start, end + 1)})
    if len(frames) <= 3:
        return frames
    return sorted({frames[0], frames[len(frames) // 2], frames[-1]})


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    OUT.mkdir(parents=True)
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    candidates = []
    for group in audit["pairs"]:
        a, b = group["track_a"], group["track_b"]
        if a["class"] == b["class"] or a["class"] not in VEHICLE_CLASSES or b["class"] not in VEHICLE_CLASSES:
            continue
        if min(a["count"], b["count"]) > MAX_SHORT_TRACK:
            continue
        if group["overlap_frames"] < 2 or group["iou_median"] < MIN_IOU:
            continue
        group["selected_frames"] = choose_frames(group)
        candidates.append(group)
    candidates.sort(key=lambda g: (g["iou_median"], g["overlap_frames"], -min(g["track_a"]["count"], g["track_b"]["count"])), reverse=True)

    manifests = {r["video_id"]: r for r in csv.DictReader(MANIFEST.open(encoding="utf-8-sig", newline=""))}
    maps = {}
    for video in {g["video"] for g in candidates}:
        with (MAP_DIR / f"{video}.csv").open(encoding="utf-8-sig", newline="") as stream:
            maps[video] = {int(r["canonical_frame_index"]): int(r["source_frame_idx"]) for r in csv.DictReader(stream)}

    frame_labels = {}
    for video, requested in {
        v: {f for g in candidates if g["video"] == v for f in g["selected_frames"]}
        for v in {g["video"] for g in candidates}
    }.items():
        frame_labels[video] = {}
        with (LABELS / f"{video}.jsonl").open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                if frame in requested:
                    frame_labels[video][frame] = json.loads(line)["detections"]
                if frame > max(requested):
                    break

    caps = {}
    panels = []
    manifest_rows = []
    try:
        for index, group in enumerate(candidates, 1):
            video = group["video"]
            a, b = group["track_a"], group["track_b"]
            mini_frames = []
            for frame in group["selected_frames"]:
                if video not in caps:
                    source = PROJECT.parent / manifests[video]["source_path"]
                    cap = cv2.VideoCapture(str(source))
                    if not cap.isOpened():
                        raise RuntimeError(f"Cannot open {source}")
                    caps[video] = cap
                cap = caps[video]
                cap.set(cv2.CAP_PROP_POS_FRAMES, maps[video][frame])
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError(f"Cannot read {video}:{frame} source frame {maps[video][frame]}")
                image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(image)
                selected = []
                for track, color in ((a, (30, 240, 100)), (b, (255, 165, 20))):
                    row = next((r for r in frame_labels[video].get(frame, [])
                                if r.get("track_id") == track["id"] and r.get("class") == track["class"]), None)
                    if row is None:
                        continue
                    box = row["xyxy"]
                    draw.rectangle(box, outline=color, width=5)
                    draw.text((box[0], max(0, box[1] - 24)), f"{track['class']} ID{track['id']}", fill=color, stroke_width=2, stroke_fill="black")
                    selected.append(box)
                if selected:
                    x1 = min(x[0] for x in selected); y1 = min(x[1] for x in selected)
                    x2 = max(x[2] for x in selected); y2 = max(x[3] for x in selected)
                    padx = max(80, (x2 - x1) * 1.25); pady = max(70, (y2 - y1) * 1.25)
                    image = image.crop((max(0, int(x1 - padx)), max(0, int(y1 - pady)),
                                        min(image.width, int(x2 + padx)), min(image.height, int(y2 + pady))))
                image.thumbnail((300, 240))
                tile = Image.new("RGB", (310, 270), (35, 35, 35))
                tile.paste(image, ((310 - image.width) // 2, 26 + (240 - image.height) // 2))
                ImageDraw.Draw(tile).text((8, 5), f"frame {frame}", fill="white")
                mini_frames.append(tile)

            while len(mini_frames) < 3:
                mini_frames.append(Image.new("RGB", (310, 270), (35, 35, 35)))
            panel = Image.new("RGB", (960, 330), (22, 22, 22))
            title = (f"{index:02d} {video} | {a['class']}:{a['id']} n={a['count']}  vs  "
                     f"{b['class']}:{b['id']} n={b['count']} | overlap={group['overlap_frames']} IoU={group['iou_median']:.3f}")
            ImageDraw.Draw(panel).text((8, 5), title, fill="white")
            for j, tile in enumerate(mini_frames[:3]):
                panel.paste(tile, (j * 315, 35))
            panels.append(panel)
            manifest_rows.append({
                "index": index, "video": video, "selected_frames": group["selected_frames"],
                "track_a": a, "track_b": b, "overlap_frames": group["overlap_frames"],
                "iou_median": group["iou_median"], "overlap_runs": group["overlap_runs"],
                "sample_boxes_first_5": group["sample_boxes_first_5"],
            })
    finally:
        for cap in caps.values():
            cap.release()

    for start in range(0, len(panels), 8):
        page = Image.new("RGB", (1920, 1320), (18, 18, 18))
        for i, panel in enumerate(panels[start:start + 8]):
            page.paste(panel, ((i % 2) * 960, (i // 2) * 330))
        page.save(OUT / f"page_{start // 8 + 1:02d}.jpg", quality=93)
    (OUT / "manifest.json").write_text(json.dumps({
        "source_audit": str(AUDIT.relative_to(PROJECT)), "source_version": 180,
        "selection": {"classes": sorted(VEHICLE_CLASSES), "min_iou_median": MIN_IOU,
                      "min_overlap_frames": 2, "max_short_track_length": MAX_SHORT_TRACK},
        "candidate_count": len(manifest_rows), "candidates": manifest_rows,
        "warning": "High-overlap pairs are review candidates only; bicycle/motorcycle class ambiguity and valid object occlusion must be checked visually.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"candidate_count": len(manifest_rows), "output": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
