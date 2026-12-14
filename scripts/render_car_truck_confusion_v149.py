"""Render recurrent same-box car/truck pairs from V149 for source review."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
from PIL import Image, ImageDraw


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
LABELS = ROOT / "botsort_by_class_60_repaired_v149"
MANIFEST = PROJECT / "data" / "manifest.csv"
MAP_DIR = PROJECT / "data" / "frame_mapping_sampled" / "candidate"
OUT = ROOT / "gap_redetection_review" / "car_truck_confusion_v149_review"
OUT.mkdir(parents=True, exist_ok=True)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-9)


def main():
    groups = defaultdict(list)
    videos = sorted(LABELS.glob("*.jsonl"))
    if len(videos) != 13:
        raise AssertionError(f"Expected 13 videos, found {len(videos)}")
    for path in videos:
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                rows = json.loads(line)["detections"]
                cars = [r for r in rows if r.get("track_id") is not None and r["class"] == "car"]
                trucks = [r for r in rows if r.get("track_id") is not None and r["class"] == "truck"]
                for car in cars:
                    for truck in trucks:
                        overlap = iou(car["xyxy"], truck["xyxy"])
                        if overlap >= 0.90:
                            key = (path.stem, car["track_id"], truck["track_id"])
                            groups[key].append((frame, overlap, car["xyxy"], truck["xyxy"]))

    candidates = [
        {"video": video, "bus_id": bus_id, "truck_id": truck_id,
         "rows": sorted(rows), "n": len(rows),
         "median_iou": sorted(x[1] for x in rows)[len(rows) // 2]}
        for (video, bus_id, truck_id), rows in groups.items() if len(rows) >= 3
    ]
    candidates.sort(key=lambda x: (-x["n"], -x["median_iou"], x["video"], x["bus_id"]))

    manifest = {row["video_id"]: row for row in csv.DictReader(
        MANIFEST.open(encoding="utf-8-sig", newline=""))}
    frame_maps = {}
    frame_records = {}
    requested = defaultdict(set)
    for item in candidates:
        rows = item["rows"]
        picks = sorted(set((rows[0][0], rows[len(rows) // 2][0], rows[-1][0])))
        item["sample_frames"] = picks
        requested[item["video"]].update(picks)

    for video, wanted in requested.items():
        with (MAP_DIR / f"{video}.csv").open(encoding="utf-8-sig", newline="") as stream:
            frame_maps[video] = {int(r["canonical_frame_index"]): int(r["source_frame_idx"])
                                 for r in csv.DictReader(stream) if int(r["canonical_frame_index"]) in wanted}
        frame_records[video] = {}
        path = LABELS / f"{video}.jsonl"
        with path.open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                if frame in wanted:
                    frame_records[video][frame] = json.loads(line)["detections"]
                if frame > max(wanted):
                    break

    images = []
    for item in candidates:
        video = item["video"]
        video_path = PROJECT.parent / manifest[video]["source_path"]
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {video_path}")
        for frame in item["sample_frames"]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_maps[video][frame])
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError(f"Cannot read {video} frame {frame}")
            full = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            rows = frame_records[video][frame]
            pair = []
            for cls, tid, color in (("car", item["bus_id"], (0, 255, 80)),
                                    ("truck", item["truck_id"], (255, 160, 0))):
                row = next((r for r in rows if r.get("track_id") == tid and r["class"] == cls), None)
                if row:
                    pair.append((cls, tid, row["xyxy"], color))
            if not pair:
                continue
            for cls, tid, box, color in pair:
                ImageDraw.Draw(full).rectangle(box, outline=color, width=5)
                ImageDraw.Draw(full).text((box[0], max(0, box[1] - 24)), f"{cls} {tid}",
                                          fill=color, stroke_width=2, stroke_fill="black")
            x1 = min(p[2][0] for p in pair); y1 = min(p[2][1] for p in pair)
            x2 = max(p[2][2] for p in pair); y2 = max(p[2][3] for p in pair)
            padx, pady = max(130, (x2 - x1) * 1.5), max(100, (y2 - y1) * 1.4)
            crop = full.crop((max(0, int(x1 - padx)), max(0, int(y1 - pady)),
                              min(full.width, int(x2 + padx)), min(full.height, int(y2 + pady))))
            crop.thumbnail((590, 280))
            panel = Image.new("RGB", (620, 325), (28, 32, 38))
            panel.paste(crop, ((620 - crop.width) // 2, 36 + (280 - crop.height) // 2))
            draw = ImageDraw.Draw(panel)
            draw.text((8, 8), f"{video} f{frame} car:{item['bus_id']} truck:{item['truck_id']} "
                               f"n={item['n']} IoU~{item['median_iou']:.2f}", fill="white")
            images.append(panel)
        cap.release()

    for start in range(0, len(images), 9):
        page = images[start:start + 9]
        sheet = Image.new("RGB", (1860, 975), (18, 20, 24))
        for offset, panel in enumerate(page):
            sheet.paste(panel, ((offset % 3) * 620, (offset // 3) * 325))
        sheet.save(OUT / f"page_{start // 9 + 1:02d}.jpg", quality=92)
    (OUT / "manifest.json").write_text(json.dumps({
        "source_version": 147,
        "method": "same-frame car/truck pairs with IoU >= 0.90 on at least three frames",
        "candidates": [{k: v for k, v in item.items() if k != "rows"} for item in candidates],
        "warning": "Candidates need source-video review; overlap alone does not prove a class error.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"rendered {len(images)} source-frame panels for {len(candidates)} candidate pairs to {OUT}")


if __name__ == "__main__":
    main()
