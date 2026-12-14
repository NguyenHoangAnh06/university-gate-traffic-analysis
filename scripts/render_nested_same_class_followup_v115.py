"""Render new high-confidence nested-pair candidates after prior reviews."""

import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
REPORT = GAP / "nested_same_class_track_pairs_v115.json"
LABELS = ROOT / "botsort_by_class_60_repaired_v115"
OUT = GAP / "nested_same_class_followup_v115"
IMAGE_CACHE = OUT / "source_frames"
BASE_URL = "http://127.0.0.1:8774"
W, H = 360, 220


def select(report):
    seen = set()
    for name in ("nested_same_class_review_v112/review_cases.json",
                 "nested_same_class_followup_v113/review_cases.json",
                 "nested_same_class_followup_v114/review_cases.json"):
        for row in json.loads((GAP / name).read_text(encoding="utf-8")):
            seen.add((row["video"], row["larger_track_id"], row["smaller_track_id"]))
    result = []
    for video, candidates in report["videos"].items():
        for row in candidates:
            key = (video, row["larger_track_id"], row["smaller_track_id"])
            qualifies = (
                row["nested_frames"] >= 25 and row["nested_share"] >= 0.95
                and row["longest_nested_run"] >= 12
                and row["median_small_box_coverage"] >= 0.99
                and 1.8 <= row["median_area_ratio"] <= 3.5
            )
            if qualifies and key not in seen:
                result.append({"video": video, **row})
    return sorted(result, key=lambda c: (c["video"], -c["nested_frames"]))


def read_rows(video, frame):
    with (LABELS / f"{video}.jsonl").open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            if i == frame:
                return json.loads(line)["detections"]
            if i > frame:
                break
    raise IndexError(f"Missing {video}:{frame}")


def fetch(video, frame):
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
    image = fetch(case["video"], frame)
    rows = read_rows(case["video"], frame)
    big = next(r for r in rows if r.get("track_id") == case["larger_track_id"])
    small = next(r for r in rows if r.get("track_id") == case["smaller_track_id"])
    a, b = big["xyxy"], small["xyxy"]
    x1, y1, x2, y2 = min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])
    pad = max(70, int(max(x2 - x1, y2 - y1) * 0.9))
    ih, iw = image.shape[:2]
    xa, ya, xb, yb = max(0, int(x1 - pad)), max(0, int(y1 - pad)), min(iw, int(x2 + pad)), min(ih, int(y2 + pad))
    crop = image[ya:yb, xa:xb]
    scale = min(W / crop.shape[1], (H - 22) / crop.shape[0])
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    out = np.zeros((H, W, 3), np.uint8)
    ox, oy = (W - crop.shape[1]) // 2, 22 + (H - 22 - crop.shape[0]) // 2
    out[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    for box, color, name, track_id in ((a, (50, 240, 50), "L", case["larger_track_id"]),
                                       (b, (0, 165, 255), "S", case["smaller_track_id"])):
        p1 = (int(ox + (box[0] - xa) * scale), int(oy + (box[1] - ya) * scale))
        p2 = (int(ox + (box[2] - xa) * scale), int(oy + (box[3] - ya) * scale))
        cv2.rectangle(out, p1, p2, color, 2)
        cv2.putText(out, f"{name}{track_id}", (max(0, p1[0]), max(18, p1[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.39, color, 1, cv2.LINE_AA)
    title = f"{case['video']} {case['class']} f{frame} n{case['nested_frames']}"
    cv2.putText(out, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    cases = select(report)
    rendered = [(case, sample_frames(case)) for case in cases]
    panels = [render_panel(case, frame) for case, frames in rendered for frame in frames]
    OUT.mkdir(parents=True, exist_ok=True)
    per_page = 4
    for page_i, start in enumerate(range(0, len(rendered), per_page), 1):
        chunk = rendered[start:start + per_page]
        block = panels[start * 3:(start + len(chunk)) * 3]
        sheet = np.vstack([np.hstack(block[i:i + 3]) for i in range(0, len(block), 3)])
        path = OUT / f"page_{page_i:02d}.jpg"
        cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(path)
    (OUT / "review_cases.json").write_text(json.dumps([
        {"video": c["video"], "class": c["class"],
         "larger_track_id": c["larger_track_id"], "smaller_track_id": c["smaller_track_id"],
         "nested_frames": c["nested_frames"], "co_present_frames": c["co_present_frames"],
         "larger_track_observations": c["larger_track_observations"],
         "smaller_track_observations": c["smaller_track_observations"],
         "median_area_ratio": c["median_area_ratio"], "nested_share": c["nested_share"],
         "sample_frames": fs}
        for c, fs in rendered
    ], ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"cases={len(rendered)} panels={len(panels)}")


if __name__ == "__main__":
    main()
