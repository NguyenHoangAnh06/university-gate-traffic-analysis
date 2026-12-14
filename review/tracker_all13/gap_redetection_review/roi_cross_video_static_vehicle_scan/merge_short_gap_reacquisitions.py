"""Dry-run-first same-class short-track reacquisition merges for active ROIs.

This applies only exceptionally strong candidates from the existing ROI queue:
vehicle class, <=1.5 s gap, heuristic score >=0.95, endpoint-distance ratio <=0.30,
heading cosine >=0.95, at most two competing links, and at least one 1-5-row
tracklet. It recomputes current track endpoints and rejects ID collisions.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "botsort_by_class_60_repaired_v268"
ROI_PATH = ROOT / "roi_config_v268.json"
QUEUE_PATH = ROOT / "gap_redetection_review" / "roi_long_gap_queue_v268.json"
DB_PATH = ROOT / "label_editor_v268" / "draft" / "annotations.sqlite3"
OUT_PATH = ROOT / "gap_redetection_review" / "roi_short_gap_reacquisition_merge_plan.json"
MAX_GAP = 15
MAX_TRACKLET = 5
MIN_SCORE = 0.95
MAX_ENDPOINT_RATIO = 0.30
MIN_HEADING = 0.95
MAX_COMPETING_PAIRS = 2
VEHICLES = {"bicycle", "motorcycle", "car", "bus", "truck"}


def load_module():
    spec = importlib.util.spec_from_file_location("roi_current_draft_scan", HERE / "scan_current_draft.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def norm_distance(a: list[float], b: list[float]) -> float:
    ac, bc = center(a), center(b)
    diagonal = max(1.0, math.hypot(a[2] - a[0], a[3] - a[1]))
    return math.hypot(ac[0] - bc[0], ac[1] - bc[1]) / diagonal


def cosine(a: tuple[float, float], b: tuple[float, float]) -> float:
    denom = math.hypot(*a) * math.hypot(*b)
    if denom == 0:
        return 0.0
    return (a[0] * b[0] + a[1] * b[1]) / denom


def build_tracks():
    module = load_module()
    roi_by_video = json.loads(ROI_PATH.read_text(encoding="utf-8-sig"))["videos"]
    with sqlite3.connect(DB_PATH) as con:
        patches = {(v, f): json.loads(j) for v, f, j in con.execute(
            "SELECT video_id, frame_index, detections_json FROM frame_patches"
        )}
    tracks = defaultdict(dict)
    all_frames = {}
    for path in sorted(SOURCE.glob("*.jsonl")):
        video = path.stem
        if video not in roi_by_video:
            continue
        with path.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream):
                rec = json.loads(line)
                frame = int(rec.get("frame_index", line_no))
                detections = patches.get((video, frame), rec.get("detections", []))
                all_frames[(video, frame)] = detections
                polygons = module.regions_at(roi_by_video[video], frame)
                for index, det in enumerate(detections):
                    if det.get("class") not in VEHICLES or det.get("track_id") is None or not det.get("xyxy"):
                        continue
                    cx, cy = center(det["xyxy"])
                    if not any(module.point_inside(cx, cy, poly) for poly in polygons):
                        continue
                    key = (video, det["class"], str(det["track_id"]))
                    tracks[key][frame] = {"index": index, "row": det}
    return tracks, all_frames


def build_plan() -> dict:
    queue = json.loads(QUEUE_PATH.read_text(encoding="utf-8"))
    tracks, all_frames = build_tracks()
    proposals = []
    seen = set()
    for item in queue:
        if item.get("video") not in json.loads(ROI_PATH.read_text(encoding="utf-8-sig"))["videos"]:
            continue
        if item.get("class") not in VEHICLES or not item.get("either_tracklet_is_1_to_5_boxes"):
            continue
        if item.get("missing_frames", 10**9) > MAX_GAP or item.get("candidate_score_heuristic", 0) < MIN_SCORE:
            continue
        if item.get("endpoint_distance_over_from_diagonal", 10**9) > MAX_ENDPOINT_RATIO:
            continue
        if item.get("heading_cosine", -1) < MIN_HEADING or item.get("competing_pairs", 10**9) > MAX_COMPETING_PAIRS:
            continue
        video, cls = item["video"], item["class"]
        from_id, to_id = str(item["from_track_id"]), str(item["to_track_id"])
        pair_key = (video, cls, from_id, to_id)
        if pair_key in seen:
            continue
        seen.add(pair_key)
        from_key, to_key = (video, cls, from_id), (video, cls, to_id)
        from_track, to_track = tracks.get(from_key, {}), tracks.get(to_key, {})
        if not from_track or not to_track:
            continue
        if len(from_track) <= len(to_track):
            continue
        if from_id == to_id or set(from_track) & set(to_track):
            continue
        if len(from_track) > MAX_TRACKLET and len(to_track) > MAX_TRACKLET:
            continue
        # Respect the queue's direction (earlier track -> later reacquisition).
        left_frame, right_frame = max(from_track), min(to_track)
        gap = right_frame - left_frame - 1
        if gap < 1 or gap > MAX_GAP:
            continue
        left_box = from_track[left_frame]["row"]["xyxy"]
        right_box = to_track[right_frame]["row"]["xyxy"]
        distance_ratio = norm_distance(left_box, right_box)
        if distance_ratio > MAX_ENDPOINT_RATIO:
            continue
        # Use local motion just before/after the gap to confirm consistent travel.
        left_prev = max((f for f in from_track if f < left_frame), default=None)
        right_next = min((f for f in to_track if f > right_frame), default=None)
        if left_prev is None or right_next is None:
            continue
        c0, c1 = center(from_track[left_prev]["row"]["xyxy"]), center(left_box)
        c2, c3 = center(right_box), center(to_track[right_next]["row"]["xyxy"])
        direction_from = (c1[0] - c0[0], c1[1] - c0[1])
        direction_to = (c3[0] - c2[0], c3[1] - c2[1])
        heading = cosine(direction_from, direction_to)
        if heading < MIN_HEADING:
            continue
        # Merge the later short segment into the longer/earlier identity.
        keep_id = from_id
        change_frames = sorted(to_track)
        target_rows = []
        collided = False
        for frame in change_frames:
            current = all_frames[(video, frame)]
            source_rows = [d for d in current if d.get("class") == cls and str(d.get("track_id")) == keep_id]
            if source_rows:
                collided = True
                break
            index = to_track[frame]["index"]
            row = to_track[frame]["row"]
            if index >= len(current) or current[index] != row:
                collided = True
                break
            target_rows.append({"video": video, "frame": frame, "index": index, "row": row,
                                "class": cls, "keep_id": int(keep_id), "merge_from_id": int(to_id)})
        if collided:
            continue
        source_mean_conf = sum(float(x["row"].get("conf") or 0) for x in from_track.values()) / len(from_track)
        target_mean_conf = sum(float(x["row"].get("conf") or 0) for x in to_track.values()) / len(to_track)
        proposals.append({
            "video": video, "class": cls,
            "from_track_id": int(from_id), "to_track_id": int(to_id),
            "from_count": len(from_track), "to_count": len(to_track),
            "from_interval": [min(from_track), max(from_track)],
            "to_interval": [min(to_track), max(to_track)],
            "gap_frames": gap,
            "current_endpoint_distance_over_diagonal": round(distance_ratio, 5),
            "current_heading_cosine": round(heading, 5),
            "queue_score": item["candidate_score_heuristic"],
            "queue_competing_pairs": item.get("competing_pairs"),
            "from_mean_conf": round(source_mean_conf, 5),
            "to_mean_conf": round(target_mean_conf, 5),
            "rows_to_reassign": target_rows,
        })

    # Do not merge if multiple short tracks would feed the same survivor on
    # overlapping destination frames.
    keys = [(p["video"], p["class"], p["from_track_id"], p["to_track_id"]) for p in proposals]
    survivor_destinations = defaultdict(list)
    for p in proposals:
        survivor_destinations[(p["video"], p["class"], p["from_track_id"])].append(p)
    if any(len(values) > 1 for values in survivor_destinations.values()):
        raise RuntimeError("Ambiguous multiple reacquisitions into one survivor; no plan written")

    all_edits = [row for p in proposals for row in p["rows_to_reassign"]]
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_version": 268,
        "draft_db": str(DB_PATH.relative_to(ROOT)),
        "roi_rule": "effective segmented ROI; only current in-ROI destination rows are reassigned",
        "candidate_rule": "same-class vehicle; 1-15-frame gap; queue score >=0.95; endpoint ratio <=0.30; heading cosine >=0.95; competing pairs <=2; at least one tracklet 1-5 rows; current geometry and frame collision checks",
        "proposals": proposals,
        "row_reassignments": all_edits,
        "applied": False,
    }


def apply_plan(plan: dict) -> None:
    by_frame = defaultdict(list)
    for edit in plan["row_reassignments"]:
        by_frame[(edit["video"], edit["frame"])].append(edit)
    source_by_frame = {}
    for path in SOURCE.glob("*.jsonl"):
        video = path.stem
        if video not in json.loads(ROI_PATH.read_text(encoding="utf-8-sig"))["videos"]:
            continue
        with path.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream):
                rec = json.loads(line)
                frame = int(rec.get("frame_index", line_no))
                if (video, frame) in by_frame:
                    source_by_frame[(video, frame)] = rec.get("detections", [])
    with sqlite3.connect(DB_PATH) as con:
        con.execute("BEGIN IMMEDIATE")
        updated = {}
        for key, edits in by_frame.items():
            row = con.execute("SELECT detections_json FROM frame_patches WHERE video_id=? AND frame_index=?", key).fetchone()
            current = json.loads(row[0]) if row else source_by_frame[key]
            for edit in edits:
                index = edit["index"]
                if index >= len(current) or current[index] != edit["row"]:
                    raise RuntimeError(f"Stale destination row at {key} index {index}")
                if any(d.get("class") == edit["class"] and str(d.get("track_id")) == str(edit["keep_id"]) for d in current):
                    raise RuntimeError(f"Destination ID collision at {key}")
            for edit in edits:
                revised = dict(current[edit["index"]])
                revised["track_id"] = edit["keep_id"]
                revised["track_repair"] = "short_gap_reacquisition_merge"
                revised["track_alias_source_id"] = edit["merge_from_id"]
                current[edit["index"]] = revised
            updated[key] = current
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for (video, frame), detections in updated.items():
            con.execute(
                "INSERT INTO frame_patches(video_id,frame_index,detections_json,updated_at) VALUES(?,?,?,?) "
                "ON CONFLICT(video_id,frame_index) DO UPDATE SET detections_json=excluded.detections_json,updated_at=excluded.updated_at",
                (video, frame, json.dumps(detections, ensure_ascii=False), timestamp),
            )
            raw = con.execute("SELECT detections_json FROM frame_patches WHERE video_id=? AND frame_index=?", (video, frame)).fetchone()[0]
            if json.loads(raw) != detections:
                raise RuntimeError(f"Read-back failed at {video} {frame}")
        con.commit()
    plan["applied"] = True
    plan["applied_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    plan["affected_rows"] = len(plan["row_reassignments"])
    plan["affected_frames"] = len(by_frame)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    if args.output.exists() and json.loads(args.output.read_text(encoding="utf-8")).get("applied"):
        raise SystemExit(f"Refusing to overwrite applied reversal report: {args.output}")
    plan = build_plan()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.apply:
        apply_plan(plan)
        args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"proposals={len(plan['proposals'])}; reassigned rows={len(plan['row_reassignments'])}; applied={plan['applied']}")
    for p in plan["proposals"]:
        print(f"{p['video']} {p['class']} ID{p['to_track_id']} -> ID{p['from_track_id']} gap={p['gap_frames']} n={p['from_count']}+{p['to_count']} endpoint={p['current_endpoint_distance_over_diagonal']:.3f} heading={p['current_heading_cosine']:.3f} score={p['queue_score']:.3f} competitors={p['queue_competing_pairs']}")
    print(args.output)


if __name__ == "__main__":
    main()
