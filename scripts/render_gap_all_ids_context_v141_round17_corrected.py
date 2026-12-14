"""Render full-label context panels for the V141 gap review (read-only)."""
import json
import importlib.util
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
REVIEW = ROOT / "gap_redetection_review" / "internal_gap_visual_review_v141_round17_corrected"
REPORT = ROOT / "gap_redetection_review" / "long_gap_reacquisition_all_classes_v141.json"
LABELS = ROOT / "botsort_by_class_60_repaired_v141"
SOURCE_CACHE = REVIEW / "source_frames"
OUT = REVIEW / "all_ids_context"

spec = importlib.util.spec_from_file_location(
    "review_renderer", PROJECT / "scripts" / "render_internal_gap_visual_review_v141_round17_corrected.py")
renderer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)


def draw_panel(video, frame, case, report, records):
    image = cv2.imread(str(SOURCE_CACHE / f"{video}_{frame:05d}.jpg"))
    if image is None:
        raise FileNotFoundError(f"Missing cached source frame {video}:{frame}")
    record = records[video][frame]
    target_boxes = [d["xyxy"] for d in record["detections"]
                    if d.get("track_id") in (case["old_id"], case["alternate_id"])]
    if not target_boxes:
        target_boxes = case["endpoint_boxes"]
    x1 = min(float(b[0]) for b in target_boxes)
    y1 = min(float(b[1]) for b in target_boxes)
    x2 = max(float(b[2]) for b in target_boxes)
    y2 = max(float(b[3]) for b in target_boxes)
    pad = max(100, int(max(x2 - x1, y2 - y1) * 2.5))
    h, w = image.shape[:2]
    xa, ya = max(0, int(x1 - pad)), max(0, int(y1 - pad))
    xb, yb = min(w, int(x2 + pad)), min(h, int(y2 + pad))
    crop = image[ya:yb, xa:xb].copy()
    colors = {"person": (0, 220, 0), "motorcycle": (0, 165, 255),
              "bicycle": (255, 210, 40), "car": (40, 80, 255),
              "truck": (255, 125, 50), "bus": (200, 70, 255)}
    # Show every overlapping label in the crop, with focus identities emphasized.
    for det in record["detections"]:
        bx1, by1, bx2, by2 = map(float, det["xyxy"])
        if bx2 < xa or bx1 > xb or by2 < ya or by1 > yb:
            continue
        tid = det.get("track_id")
        klass = det.get("class", "?")
        color = colors.get(klass, (220, 220, 220))
        focused = tid in (case["old_id"], case["alternate_id"])
        thickness = 3 if focused else 1
        cv2.rectangle(crop, (int(bx1-xa), int(by1-ya)), (int(bx2-xa), int(by2-ya)), color, thickness)
        label = f"{klass} {tid if tid is not None else 'noID'}"
        cv2.putText(crop, label, (max(0, int(bx1-xa)), max(12, int(by1-ya)-2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38 if focused else 0.30,
                    color, 2 if focused else 1, cv2.LINE_AA)
    crop = cv2.resize(crop, (440, 280), interpolation=cv2.INTER_AREA)
    header = np.zeros((25, 440, 3), dtype=np.uint8)
    caption = f"{video} f{frame} focus {case['old_id']}->{case['alternate_id']}"
    cv2.putText(header, caption, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([header, crop])


def main():
    summary = json.loads((REVIEW / "summary.json").read_text(encoding="utf-8"))
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    _, cases = renderer.select_candidates(report)
    wanted = {(c["video"], c["class"], c["old_id"], c["alternate_id"], c["left_frame"], c["right_frame"])
              for c in summary["candidates"]}
    cases = [c for c in cases if (c["video"], c["class"], c["old_id"], c["alternate_id"], c["left_frame"], c["right_frame"]) in wanted]
    records = renderer.load_records(cases)
    OUT.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(cases), 4):
        rows = []
        for case in cases[start:start+4]:
            alt = case["alt_frames"]
            frames = list(dict.fromkeys([case["left_frame"], alt[0]["frame"],
                                         alt[len(alt)//2]["frame"], alt[-1]["frame"], case["right_frame"]]))
            panels = [draw_panel(case["video"], f, case, report, records) for f in frames]
            while len(panels) < 5:
                panels.append(np.zeros_like(panels[0]))
            rows.append(np.hstack(panels))
        cv2.imwrite(str(OUT / f"all_ids_page_{start//4+1:02d}.jpg"), np.vstack(rows))
    print(json.dumps({"cases": len(cases), "out": str(OUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

