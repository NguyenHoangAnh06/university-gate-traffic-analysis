"""Rank candidate same-class vehicle tracklets separated by 0.6–30 seconds.

This is a candidate-only audit. It never edits annotations or track IDs.
"""
import bisect
import csv
import json
import math
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v99"
REVIEW = ROOT / "gap_redetection_review"
OUT_JSON = REVIEW / "long_gap_reacquisition_v99.json"
IMAGE_DIR = REVIEW / "long_gap_reacquisition_v99_review"
VEHICLES = {"car", "motorcycle", "bicycle", "truck", "bus"}
MIN_GAP = 6
MAX_GAP = 300


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-9)


def center(box):
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)


def scale(box):
    return math.sqrt(max(1.0, (box[2] - box[0]) * (box[3] - box[1])))


def median_velocity(points, from_end):
    if from_end:
        chosen = points[-8:]
    else:
        chosen = points[:8]
    slopes = []
    for (f0, r0), (f1, r1) in zip(chosen, chosen[1:]):
        dt = f1 - f0
        if 0 < dt <= 3:
            x0, y0 = center(r0["xyxy"])
            x1, y1 = center(r1["xyxy"])
            slopes.append(((x1 - x0) / dt, (y1 - y0) / dt))
    if not slopes:
        return None
    return (float(np.median([v[0] for v in slopes])),
            float(np.median([v[1] for v in slopes])))


def norm(v):
    return math.hypot(v[0], v[1])


def cosine(a, b):
    den = norm(a) * norm(b)
    return (a[0] * b[0] + a[1] * b[1]) / den if den > 1e-6 else None


def collect_tracks(path):
    tracks = defaultdict(list)
    frames = []
    with path.open(encoding="utf-8") as stream:
        for frame_i, line in enumerate(stream):
            frame = json.loads(line)
            if int(frame["canonical_frame_index"]) != frame_i:
                raise ValueError(f"Noncanonical frame: {path.name}:{frame_i}")
            rows = frame["detections"]
            frames.append(rows)
            for row in rows:
                if row.get("track_id") is not None and row["class"] in VEHICLES:
                    tracks[row["track_id"]].append((frame_i, row))
    out = {}
    for track_id, points in tracks.items():
        points.sort(key=lambda p: p[0])
        out[track_id] = {
            "track_id": track_id,
            "class": points[0][1]["class"],
            "points": points,
            "first": points[0][0],
            "last": points[-1][0],
            "first_box": points[0][1]["xyxy"],
            "last_box": points[-1][1]["xyxy"],
            "conf": float(np.median([p[1]["conf"] for p in points])),
            "start_v": median_velocity(points, False),
            "end_v": median_velocity(points, True),
        }
    return out, frames


def candidate_pair(a, b, gap):
    """Return a conservative candidate with explainable geometry, or None."""
    box_a, box_b = a["last_box"], b["first_box"]
    iou = box_iou(box_a, box_b)
    sa, sb = scale(box_a), scale(box_b)
    scale_ratio = min(sa, sb) / max(sa, sb)
    ca, cb = center(box_a), center(box_b)
    distance = math.hypot(cb[0] - ca[0], cb[1] - ca[1])
    mean_scale = (sa + sb) * 0.5
    distance_scale = distance / max(mean_scale, 1.0)
    va, vb = a["end_v"], b["start_v"]
    speed_a = norm(va) if va else None
    speed_b = norm(vb) if vb else None
    stationary_a = speed_a is None or speed_a / max(sa, 1) <= 0.035
    stationary_b = speed_b is None or speed_b / max(sb, 1) <= 0.035

    # Long stationary returns require strong overlap and compatible box scale.
    stationary = (iou >= 0.62 and scale_ratio >= 0.62 and stationary_a and stationary_b
                  and max(len(a["points"]), len(b["points"])) >= 4)

    # For moving objects, only extrapolate over at most 10 s. Require both
    # endpoint motion estimates and a consistent displacement direction.
    motion = None
    motion_ok = False
    if gap <= 100 and va and vb and distance > max(4.0, 0.08 * mean_scale):
        disp = (cb[0] - ca[0], cb[1] - ca[1])
        direction_a = cosine(va, disp)
        direction_b = cosine(vb, disp)
        gap_speed = distance / (gap + 1)
        avg_speed = (speed_a + speed_b) * 0.5
        speed_ratio = gap_speed / max(avg_speed, 1e-6)
        velocity_cos = cosine(va, vb)
        motion = {
            "tail_speed_px_per_frame": round(speed_a, 3),
            "head_speed_px_per_frame": round(speed_b, 3),
            "direction_cos_tail_to_bridge": round(direction_a, 4) if direction_a is not None else None,
            "direction_cos_head_to_bridge": round(direction_b, 4) if direction_b is not None else None,
            "tail_head_velocity_cosine": round(velocity_cos, 4) if velocity_cos is not None else None,
            "bridge_speed_to_endpoint_speed_ratio": round(speed_ratio, 4),
        }
        motion_ok = (direction_a is not None and direction_b is not None and velocity_cos is not None
                     and direction_a >= 0.74 and direction_b >= 0.74 and velocity_cos >= 0.67
                     and 0.25 <= speed_ratio <= 2.4 and scale_ratio >= 0.48
                     and max(len(a["points"]), len(b["points"])) >= 5)

    if stationary:
        kind = "near_stationary_same_position"
        score = 0.52 * iou + 0.24 * scale_ratio + 0.24 * max(0.0, 1.0 - gap / 400)
        evidence = "High endpoint box overlap, compatible apparent size, and low endpoint motion on both tracklets."
    elif motion_ok:
        kind = "short_motion_consistent"
        score = (0.35 * ((motion["direction_cos_tail_to_bridge"] + motion["direction_cos_head_to_bridge"]) / 2)
                 + 0.25 * motion["tail_head_velocity_cosine"]
                 + 0.20 * scale_ratio
                 + 0.20 * max(0.0, 1.0 - abs(math.log(max(motion["bridge_speed_to_endpoint_speed_ratio"], 1e-6))) / 2.5))
        evidence = "Tail and head motion point along the endpoint displacement, with compatible speed and box scale."
    else:
        return None

    return {
        "type": kind,
        "score": round(score, 4),
        "gap_frames": gap,
        "gap_seconds_at_10fps": round(gap / 10.0, 1),
        "endpoint_iou": round(iou, 4),
        "endpoint_center_distance_px": round(distance, 2),
        "distance_in_mean_box_scales": round(distance_scale, 4),
        "endpoint_scale_ratio": round(scale_ratio, 4),
        "motion": motion,
        "evidence": evidence,
    }


def audit_video(path):
    tracks, frames = collect_tracks(path)
    by_class_end = defaultdict(list)
    by_class_start = defaultdict(list)
    for row in tracks.values():
        by_class_end[row["class"]].append(row)
        by_class_start[row["class"]].append(row)
    for rows in by_class_end.values():
        rows.sort(key=lambda r: r["last"])
    for rows in by_class_start.values():
        rows.sort(key=lambda r: r["first"])

    candidates = []
    potential_pairs = 0
    for cls, starts in by_class_start.items():
        ends = by_class_end[cls]
        end_frames = [r["last"] for r in ends]
        for b in starts:
            lo = bisect.bisect_left(end_frames, b["first"] - MAX_GAP - 1)
            hi = bisect.bisect_right(end_frames, b["first"] - MIN_GAP - 1)
            for a in ends[lo:hi]:
                if a["track_id"] == b["track_id"] or a["last"] >= b["first"]:
                    continue
                gap = b["first"] - a["last"] - 1
                if not MIN_GAP <= gap <= MAX_GAP:
                    continue
                potential_pairs += 1
                match = candidate_pair(a, b, gap)
                if match is None:
                    continue
                candidates.append({
                    "video": path.stem,
                    "class": cls,
                    "from_track_id": a["track_id"],
                    "to_track_id": b["track_id"],
                    "from": {"first_frame": a["first"], "last_frame": a["last"],
                             "observations": len(a["points"]), "median_conf": round(a["conf"], 4),
                             "last_detection": a["points"][-1][1]},
                    "to": {"first_frame": b["first"], "last_frame": b["last"],
                           "observations": len(b["points"]), "median_conf": round(b["conf"], 4),
                           "first_detection": b["points"][0][1]},
                    **match,
                })

    # Resolve ambiguous one-to-many/many-to-one proposals by retaining the
    # best-ranked edge for each endpoint, and mark rather than discard ties.
    incident = defaultdict(list)
    for i, row in enumerate(candidates):
        incident[(row["from_track_id"], "out")].append(i)
        incident[(row["to_track_id"], "in")].append(i)
    for i, row in enumerate(candidates):
        competitors = []
        for key in ((row["from_track_id"], "out"), (row["to_track_id"], "in")):
            peers = [candidates[j]["score"] for j in incident[key] if j != i]
            competitors.append(max(peers, default=0.0))
        row["competing_edge_score"] = round(max(competitors), 4)
        row["unique_best_edge"] = row["score"] >= max(competitors) + 0.04
        row["review_priority"] = "higher" if row["unique_best_edge"] else "ambiguous_competing_tracks"

    candidates.sort(key=lambda r: (r["unique_best_edge"], r["score"]), reverse=True)
    summary = {
        "tracks": len(tracks),
        "temporal_same_class_pairs_considered": potential_pairs,
        "ranked_candidates": len(candidates),
        "unique_best_edges": sum(r["unique_best_edge"] for r in candidates),
        "by_type": dict(Counter(r["type"] for r in candidates)),
        "by_class": dict(Counter(r["class"] for r in candidates)),
        "by_gap_seconds": {
            "0.6-2": sum(0.6 <= r["gap_seconds_at_10fps"] <= 2 for r in candidates),
            "2.1-5": sum(2 < r["gap_seconds_at_10fps"] <= 5 for r in candidates),
            "5.1-10": sum(5 < r["gap_seconds_at_10fps"] <= 10 for r in candidates),
            "10.1-30": sum(10 < r["gap_seconds_at_10fps"] <= 30 for r in candidates),
        },
    }
    return summary, candidates, frames


def manifest_rows():
    with (PROJECT / "data" / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        return {row["video_id"]: row for row in csv.DictReader(stream)}


def extract_frames(clip, indexes, folder):
    terms = "+".join(f"eq(n,{i})" for i in indexes)
    filters = ["fps=10:round=up:start_time=0", f"select='{terms}'"]
    if clip.get("hdr_flag", "").lower() == "true":
        filters += ["zscale=t=linear:npl=100", "tonemap=tonemap=hable",
                    "zscale=t=bt709:p=bt709:m=bt709:r=tv"]
    source = PROJECT.parent / clip["source_path"]
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-hwaccel", "cuda", "-i", str(source),
        "-vf", ",".join(filters), "-fps_mode", "passthrough", "-frames:v", str(len(indexes)),
        str(folder / "%04d.jpg"),
    ], check=True)


def crop_tile(image, row, title, color):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(float, row["xyxy"])
    pad = max(48, int(max(x2 - x1, y2 - y1) * 1.35))
    xa, ya = max(0, int(x1) - pad), max(0, int(y1) - pad)
    xb, yb = min(w, int(x2) + pad), min(h, int(y2) + pad)
    crop = image[ya:yb, xa:xb].copy()
    cv2.rectangle(crop, (max(0, int(x1) - xa), max(0, int(y1) - ya)),
                  (min(xb - xa - 1, int(x2) - xa), min(yb - ya - 1, int(y2) - ya)), color, 3)
    crop = cv2.resize(crop, (320, 230), interpolation=cv2.INTER_AREA)
    cv2.rectangle(crop, (0, 0), (319, 26), (20, 22, 28), -1)
    cv2.putText(crop, title[:52], (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
    return crop


def render_top_candidates(candidates, manifests, max_cases=20):
    if not candidates:
        return []
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    rendered = []
    selected = candidates[:max_cases]
    by_video = defaultdict(list)
    for i, case in enumerate(selected, 1):
        by_video[case["video"]].append((i, case))
    for video, items in by_video.items():
        indexes = sorted({case[side][frame_key] for _, case in items
                          for side, frame_key in (("from", "last_frame"), ("to", "first_frame"))})
        manifest = manifests[video]
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            extract_frames(manifest, indexes, folder)
            images = {frame: cv2.imread(str(folder / f"{n:04d}.jpg")) for n, frame in enumerate(indexes, 1)}
            pages = []
            for rank, case in items:
                left_frame, right_frame = case["from"]["last_frame"], case["to"]["first_frame"]
                left = crop_tile(images[left_frame], case["from"]["last_detection"],
                                 f"#{rank} f{left_frame} ID{case['from_track_id']} c{case['from']['median_conf']:.2f}",
                                 (0, 225, 0))
                right = crop_tile(images[right_frame], case["to"]["first_detection"],
                                  f"f{right_frame} ID{case['to_track_id']} c{case['to']['median_conf']:.2f}",
                                  (0, 170, 255))
                pair = np.hstack([left, right])
                headline = (f"{case['class']} | {case['type']} | gap {case['gap_seconds_at_10fps']:.1f}s "
                            f"score {case['score']:.2f} | {case['review_priority']}")
                cv2.rectangle(pair, (0, 0), (639, 26), (20, 22, 28), -1)
                cv2.putText(pair, headline[:88], (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                            (255, 255, 255), 1, cv2.LINE_AA)
                pages.append(pair)
            for start in range(0, len(pages), 8):
                sheet = np.vstack(pages[start:start + 8])
                target = IMAGE_DIR / f"{video}_page_{start // 8 + 1}.jpg"
                if not cv2.imwrite(str(target), sheet):
                    raise RuntimeError(f"Could not write {target}")
                rendered.append(str(target.relative_to(ROOT)))
    return rendered


def main():
    if not SOURCE.is_dir():
        raise FileNotFoundError(SOURCE)
    paths = sorted(SOURCE.glob("*.jsonl"))
    if len(paths) != 13:
        raise RuntimeError(f"Expected 13 videos, got {len(paths)}")
    results = {}
    all_candidates = []
    for path in paths:
        summary, candidates, _ = audit_video(path)
        results[path.stem] = {"summary": summary, "candidate_count": len(candidates)}
        all_candidates.extend(candidates)
        print(path.stem, json.dumps(summary, ensure_ascii=False), flush=True)
    all_candidates.sort(key=lambda r: (r["unique_best_edge"], r["score"]), reverse=True)
    manifests = manifest_rows()
    images = render_top_candidates(all_candidates, manifests)
    report = {
        "version": 99,
        "source": SOURCE.name,
        "purpose": "candidate-only cross-ID reacquisition audit; no annotation edits",
        "sample_rate_fps": 10,
        "gap_range_frames": [MIN_GAP, MAX_GAP],
        "gap_range_seconds_approx": [MIN_GAP / 10, MAX_GAP / 10],
        "thresholds": {
            "stationary": "endpoint IoU >= 0.62, scale ratio >= 0.62, both endpoint speeds <= 0.035 box scales/frame; at least one side has 4+ boxes",
            "moving": "gap <= 100 frames; both endpoint displacement cosines >= 0.74, tail/head velocity cosine >= 0.67, speed ratio 0.25–2.4, scale ratio >= 0.48; at least one side has 5+ boxes",
            "ambiguity": "unique_best_edge requires 0.04 score margin over every alternative linked to either endpoint",
        },
        "per_video": results,
        "total_candidates": len(all_candidates),
        "unique_best_candidates": sum(row["unique_best_edge"] for row in all_candidates),
        "candidate_types": dict(Counter(row["type"] for row in all_candidates)),
        "candidate_classes": dict(Counter(row["class"] for row in all_candidates)),
        "review_sheets": images,
        "candidates": all_candidates,
        "limitations": [
            "Only same-class vehicle tracklets are linked; class switches are excluded.",
            "Long moving-object gaps are intrinsically ambiguous; moving proposals are limited to 10 seconds and require compatible motion at both endpoints.",
            "Stationary returns use geometry and endpoint motion only; the contact sheets require visual reviewer confirmation.",
            "No candidate is automatically merged or edited.",
        ],
    }
    REVIEW.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TOTAL", json.dumps({k: report[k] for k in ("total_candidates", "unique_best_candidates", "candidate_types", "candidate_classes")}, ensure_ascii=False), flush=True)
    print("Wrote", OUT_JSON, "sheets", len(images), flush=True)


if __name__ == "__main__":
    main()
