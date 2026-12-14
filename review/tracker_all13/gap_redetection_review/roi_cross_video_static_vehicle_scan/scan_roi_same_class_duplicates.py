"""Find recurring same-class box duplicates in the editable draft inside ROI."""
from __future__ import annotations

import importlib.util
import itertools
import json
import sqlite3
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCANNER = HERE / "scan_current_draft.py"
SOURCE = ROOT / "botsort_by_class_60_repaired_v268"
ROI_PATH = ROOT / "roi_config_v268.json"
DB_PATH = ROOT / "label_editor_v268" / "draft" / "annotations.sqlite3"
OUT_PATH = ROOT / "gap_redetection_review" / "roi_same_class_duplicate_pairs_latest.json"
MIN_IOU = 0.75
MIN_REPEATED_FRAMES = 5


def box_iou(a: list[float], b: list[float]) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return intersection / max(1, area_a + area_b - intersection)


def main() -> None:
    spec = importlib.util.spec_from_file_location("roi_static_scan", SCANNER)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    rois = json.loads(ROI_PATH.read_text(encoding="utf-8-sig"))["videos"]
    with sqlite3.connect(DB_PATH) as con:
        patches = {(v, frame): json.loads(data) for v, frame, data in con.execute(
            "SELECT video_id, frame_index, detections_json FROM frame_patches"
        )}

    pair_frames = defaultdict(list)
    for path in sorted(SOURCE.glob("*.jsonl")):
        video = path.stem
        if video not in rois:
            continue
        with path.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream):
                rec = json.loads(line)
                frame = int(rec.get("frame_index", line_no))
                detections = patches.get((video, frame), rec.get("detections", []))
                polygons = module.regions_at(rois[video], frame)
                visible = []
                for det in detections:
                    box = det.get("xyxy")
                    if not box or det.get("class") not in module.VEHICLES:
                        continue
                    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                    if any(module.point_inside(cx, cy, poly) for poly in polygons):
                        visible.append(det)
                for a, b in itertools.combinations(visible, 2):
                    if a.get("class") != b.get("class") or a.get("track_id") == b.get("track_id"):
                        continue
                    if a.get("track_id") is None and b.get("track_id") is None:
                        continue
                    score = box_iou(a["xyxy"], b["xyxy"])
                    if score < MIN_IOU:
                        continue
                    ids = tuple(sorted((str(a.get("track_id")), str(b.get("track_id"))),
                                       key=lambda x: (x == "None", int(x) if x.isdigit() else x)))
                    pair_frames[(video, a["class"], *ids)].append({
                        "frame": frame, "iou": round(score, 4),
                        "a": a["xyxy"], "b": b["xyxy"],
                        "conf_a": a.get("conf"), "conf_b": b.get("conf"),
                    })

    pairs = []
    for (video, cls, id_a, id_b), observations in pair_frames.items():
        frames = sorted({item["frame"] for item in observations})
        if len(frames) < MIN_REPEATED_FRAMES:
            continue
        sample_frames = frames[::max(1, len(frames) // 5)][:6]
        pairs.append({
            "video": video, "class": cls, "id_a": id_a, "id_b": id_b,
            "overlap_frames": len(frames), "first": frames[0], "last": frames[-1],
            "mean_iou": round(sum(x["iou"] for x in observations) / len(observations), 4),
            "samples": [next(x for x in observations if x["frame"] == f) for f in sample_frames],
        })
    pairs.sort(key=lambda x: (-x["overlap_frames"], -x["mean_iou"]))
    payload = {
        "source_version": 268,
        "draft_db": str(DB_PATH.relative_to(ROOT)),
        "roi_rule": "active ROI segments using the editor's effective polygon rule; centroid membership",
        "duplicate_rule": f"same class, distinct IDs, IoU >= {MIN_IOU} on >= {MIN_REPEATED_FRAMES} distinct frames",
        "candidate_pairs": len(pairs),
        "pairs": pairs,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Repeated duplicate pairs: {len(pairs)}")
    for x in pairs:
        print(x["video"], x["class"], x["id_a"], x["id_b"], x["overlap_frames"], x["mean_iou"])
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
