"""Render one representative visual check per video/class for nested tracks."""

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
REPORT = ROOT / "gap_redetection_review" / "nested_same_class_track_pairs_v112.json"
LABELS = ROOT / "botsort_by_class_60_repaired_v112"
OUT = ROOT / "gap_redetection_review" / "nested_same_class_review_v112"
IMAGE_CACHE = OUT / "source_frames"
BASE_URL = "http://127.0.0.1:8774"
PANEL_W, PANEL_H = 360, 220


def select_cases(report):
    cases = []
    for video, candidates in report["videos"].items():
        by_class = {}
        for row in candidates:
            key = row["class"]
            if key not in by_class or (
                row["nested_frames"], row["nested_share"], row["longest_nested_run"]
            ) > (
                by_class[key]["nested_frames"], by_class[key]["nested_share"],
                by_class[key]["longest_nested_run"],
            ):
                by_class[key] = row
        for row in by_class.values():
            cases.append({"video": video, **row})
    # Keep the already visually identified NEU_001 partial-tail pair explicit,
    # even if it is not the longest candidate in that video/class.
    target = next((row for row in report["videos"]["neu_001"]
                   if row["larger_track_id"] == 66265 and row["smaller_track_id"] == 66577), None)
    if target and not any(c["video"] == "neu_001" and c["larger_track_id"] == 66265 for c in cases):
        cases.append({"video": "neu_001", **target})
    return sorted(cases, key=lambda c: (c["class"], c["video"], -c["nested_frames"]))


def read_rows(video, frame):
    with (LABELS / f"{video}.jsonl").open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            if i == frame:
                return json.loads(line)["detections"]
            if i > frame:
                break
    raise IndexError(f"Missing {video}:{frame}")


def fetch_image(video, frame):
    IMAGE_CACHE.mkdir(parents=True, exist_ok=True)
    path = IMAGE_CACHE / f"{video}_{frame:05d}.jpg"
    if not path.exists():
        with urllib.request.urlopen(f"{BASE_URL}/api/image/{video}/{frame}.jpg", timeout=60) as response:
            path.write_bytes(response.read())
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Could not decode {path}")
    return image


def sample_frames(case):
    frames = case["nested_frames_list"]
    return list(dict.fromkeys((frames[0], frames[len(frames) // 2], frames[-1])))


def render_panel(case, frame):
    image = fetch_image(case["video"], frame)
    rows = read_rows(case["video"], frame)
    big = next(r for r in rows if r.get("track_id") == case["larger_track_id"])
    small = next(r for r in rows if r.get("track_id") == case["smaller_track_id"])
    a, b = big["xyxy"], small["xyxy"]
    x1, y1 = min(a[0], b[0]), min(a[1], b[1])
    x2, y2 = max(a[2], b[2]), max(a[3], b[3])
    pad = max(65, int(max(x2 - x1, y2 - y1) * 0.9))
    h, w = image.shape[:2]
    xa, ya = max(0, int(x1 - pad)), max(0, int(y1 - pad))
    xb, yb = min(w, int(x2 + pad)), min(h, int(y2 + pad))
    crop = image[ya:yb, xa:xb].copy()
    if crop.size == 0:
        crop = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
    scale = min(PANEL_W / crop.shape[1], (PANEL_H - 22) / crop.shape[0])
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)),
                             max(1, int(crop.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    panel = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
    ox, oy = (PANEL_W - crop.shape[1]) // 2, 22 + (PANEL_H - 22 - crop.shape[0]) // 2
    panel[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    factor = scale
    for box, color, label in ((a, (50, 240, 50), f"L {case['larger_track_id']}"),
                              (b, (0, 165, 255), f"S {case['smaller_track_id']}")):
        x1b, y1b, x2b, y2b = box
        p1 = (int(ox + (x1b - xa) * factor), int(oy + (y1b - ya) * factor))
        p2 = (int(ox + (x2b - xa) * factor), int(oy + (y2b - ya) * factor))
        cv2.rectangle(panel, p1, p2, color, 2)
        cv2.putText(panel, label, (max(0, p1[0]), max(18, p1[1] - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    title = f"{case['video']} {case['class']} f{frame}"
    cv2.putText(panel, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def main():
    if not REPORT.is_file():
        raise FileNotFoundError(REPORT)
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    cases = select_cases(report)
    rendered = []
    for case in cases:
        frames = sample_frames(case)
        rendered.append((case, frames))
    panels = []
    for case, frames in rendered:
        for frame in frames:
            panels.append(render_panel(case, frame))
    OUT.mkdir(parents=True, exist_ok=True)
    chunk_size = 5
    for chunk_index, start in enumerate(range(0, len(rendered), chunk_size), 1):
        chunk = rendered[start:start + chunk_size]
        chunk_panels = panels[start * 3:(start + len(chunk)) * 3]
        sheet = np.vstack([np.hstack(chunk_panels[i:i + 3])
                           for i in range(0, len(chunk_panels), 3)])
        target = OUT / f"page_{chunk_index:02d}.jpg"
        cv2.imwrite(str(target), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(target)
    # Keep a compact machine-readable index with the precise candidate IDs/frames.
    (OUT / "review_cases.json").write_text(json.dumps([
        {"video": case["video"], "class": case["class"],
         "larger_track_id": case["larger_track_id"],
         "smaller_track_id": case["smaller_track_id"],
         "nested_frames": case["nested_frames"],
         "co_present_frames": case["co_present_frames"],
         "larger_track_observations": case["larger_track_observations"],
         "smaller_track_observations": case["smaller_track_observations"],
         "sample_frames": frames}
        for case, frames in rendered
    ], ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"cases={len(rendered)} panels={len(panels)} output={OUT}")


if __name__ == "__main__":
    main()
