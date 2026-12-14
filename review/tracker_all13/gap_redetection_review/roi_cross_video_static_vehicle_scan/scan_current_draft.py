"""Find long-lived low-motion vehicle tracks in the editable draft, inside ROI."""
from __future__ import annotations

import json
import math
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
LABEL_ROOT = HERE.parents[1]
SOURCE = LABEL_ROOT / "botsort_by_class_60_repaired_v268"
ROI_PATH = LABEL_ROOT / "roi_config_v268.json"
DB_PATH = LABEL_ROOT / "label_editor_v268" / "draft" / "annotations.sqlite3"
OUT_PATH = HERE / "current_draft_static_tracks.json"
VEHICLES = {"motorcycle", "bicycle", "car", "bus", "truck"}


def point_inside(x: float, y: float, poly: list[list[float]]) -> bool:
    hit = False
    for i, (cx, cy) in enumerate(poly):
        ax, ay = poly[i - 1]
        if abs((x - ax) * (cy - ay) - (y - ay) * (cx - ax)) < 1e-7:
            if min(ax, cx) <= x <= max(ax, cx) and min(ay, cy) <= y <= max(ay, cy):
                return True
        if (ay > y) != (cy > y) and x < (cx - ax) * (y - ay) / (cy - ay) + ax:
            hit = not hit
    return hit


def polygon_area(poly: list[list[float]]) -> float:
    return abs(sum(x * q[1] - y * q[0] for (x, y), q in zip(poly, poly[1:] + poly[:1])) / 2)


def polygons_overlap(a: list[list[float]], b: list[list[float]]) -> bool:
    if any(point_inside(x, y, b) for x, y in a) or any(point_inside(x, y, a) for x, y in b):
        return True

    def cross(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    for i, p in enumerate(a):
        q = a[(i + 1) % len(a)]
        for j, r in enumerate(b):
            s = b[(j + 1) % len(b)]
            if cross(p, q, r) * cross(p, q, s) < 0 and cross(r, s, p) * cross(r, s, q) < 0:
                return True
    return False


def regions_at(spec: dict, frame: int) -> list[list[list[float]]]:
    segments = spec.get("segments")
    if not segments:
        return spec.get("polygons", [])
    previous = [s for s in segments if s["start_frame"] <= frame]
    if not previous:
        return []
    old = max(previous, key=lambda s: s["start_frame"])["polygons"]
    following = min((s for s in segments if s["start_frame"] > frame), key=lambda s: s["start_frame"], default=None)
    if following is None:
        return old
    new = following["polygons"]
    if any(polygons_overlap(a, b) for a in old for b in new):
        return [*old, *new]
    return new if sum(map(polygon_area, new)) > sum(map(polygon_area, old)) else old


def main() -> None:
    rois = json.loads(ROI_PATH.read_text(encoding="utf-8-sig"))["videos"]
    with sqlite3.connect(DB_PATH) as con:
        patches = {(v, f): json.loads(data) for v, f, data in con.execute(
            "SELECT video_id, frame_index, detections_json FROM frame_patches"
        )}

    tracks = defaultdict(lambda: {"frames": [], "boxes": [], "conf": []})
    by_video = {}
    for path in sorted(SOURCE.glob("*.jsonl")):
        video = path.stem
        if video not in rois:  # PTIT is intentionally absent from the saved ROI config.
            continue
        frame_total = roi_box_total = 0
        with path.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream):
                rec = json.loads(line)
                frame = int(rec.get("frame_index", line_no))
                frame_total += 1
                detections = patches.get((video, frame), rec.get("detections", []))
                polygons = regions_at(rois[video], frame)
                for det in detections:
                    if det.get("class") not in VEHICLES or det.get("track_id") is None:
                        continue
                    box = det.get("xyxy")
                    if not box:
                        continue
                    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                    if not any(point_inside(cx, cy, poly) for poly in polygons):
                        continue
                    roi_box_total += 1
                    key = (video, str(det["track_id"]), det["class"])
                    item = tracks[key]
                    item["frames"].append(frame)
                    item["boxes"].append(box)
                    item["conf"].append(float(det.get("conf") or 0))
        by_video[video] = {"frames": frame_total, "roi_vehicle_boxes": roi_box_total}

    candidates = []
    for (video, track_id, cls), item in tracks.items():
        n = len(item["frames"])
        start, end = min(item["frames"]), max(item["frames"])
        if n < 15 or end - start < 100:
            continue
        cx = [(b[0] + b[2]) / 2 for b in item["boxes"]]
        cy = [(b[1] + b[3]) / 2 for b in item["boxes"]]
        dx, dy = max(cx) - min(cx), max(cy) - min(cy)
        sx = statistics.pstdev(cx) if n > 1 else 0
        sy = statistics.pstdev(cy) if n > 1 else 0
        if max(sx, sy) > 35 or dx > 110 or dy > 110:
            continue
        widths = [b[2] - b[0] for b in item["boxes"]]
        heights = [b[3] - b[1] for b in item["boxes"]]
        order = sorted(range(n), key=lambda i: item["frames"][i])
        sample_indices = sorted(set(round(j * (n - 1) / 4) for j in range(5)))
        candidates.append({
            "video": video, "track_id": int(track_id), "class": cls, "roi_observations": n,
            "start": start, "end": end, "span_frames": end - start,
            "median_w": round(statistics.median(widths), 1), "median_h": round(statistics.median(heights), 1),
            "center_range_x": round(dx, 1), "center_range_y": round(dy, 1),
            "center_std_x": round(sx, 1), "center_std_y": round(sy, 1),
            "median_conf": round(statistics.median(item["conf"]), 4),
            "samples": [
                {"frame": item["frames"][order[i]], "xyxy": item["boxes"][order[i]], "conf": item["conf"][order[i]]}
                for i in sample_indices
            ],
        })
    candidates.sort(key=lambda x: (x["median_w"] * x["median_h"], x["median_conf"], x["video"], x["track_id"]))
    payload = {
        "source_version": 268,
        "draft_db": str(DB_PATH.relative_to(LABEL_ROOT)),
        "roi_method": "Draft patch replaces its source frame; centroid is filtered by the effective segmented ROI using the editor's larger-between-markers / union-if-overlap rule.",
        "candidate_definition": "Tracked vehicle, >=15 ROI observations, span>=100 frames, max axis center standard deviation<=35 px, each axis range<=110 px.",
        "ptit_included": False,
        "video_summary": by_video,
        "candidate_count": len(candidates),
        "candidates": candidates,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"ROI videos: {len(by_video)}; static candidates in current draft: {len(candidates)}")
    for video in sorted(by_video):
        count = sum(c["video"] == video for c in candidates)
        print(f"{video}: {count}")
    print("Top small candidates:")
    for x in candidates[:35]:
        print(x["video"], x["track_id"], x["class"], x["roi_observations"], x["median_w"], x["median_h"], x["center_range_x"], x["center_range_y"], x["median_conf"])
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
