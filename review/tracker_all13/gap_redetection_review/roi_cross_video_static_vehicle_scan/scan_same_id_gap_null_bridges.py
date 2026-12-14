"""Find existing no-ID boxes inside short gaps of the same tracked vehicle.

The script never creates boxes. Default mode writes a dry-run plan; --apply
reassigns only null-ID boxes that match an interpolated same-ID bridge across
at least three consecutive gap frames, with no nearby competing vehicle track.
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
DB_PATH = ROOT / "label_editor_v268" / "draft" / "annotations.sqlite3"
OUT_PATH = ROOT / "gap_redetection_review" / "roi_same_id_gap_null_bridge_plan.json"
MIN_GAP = 6
MAX_GAP = 15
MIN_CONF = 0.20
MIN_IOU = 0.45
MAX_CENTER_DIST = 0.24
MIN_SIZE_RATIO = 0.65
MAX_SIZE_RATIO = 1.50
MAX_COMPETING_CENTER_DIST = 0.45
MIN_CONSECUTIVE = 3
VEHICLES = {"bicycle", "motorcycle", "car", "bus", "truck"}


def load_roi_module():
    spec = importlib.util.spec_from_file_location("roi_current_draft_scan", HERE / "scan_current_draft.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1.0, aa + ab - inter)


def center_distance_norm(a: list[float], b: list[float]) -> float:
    ac, bc = center(a), center(b)
    diag = max(1.0, math.hypot(b[2] - b[0], b[3] - b[1]))
    return math.hypot(ac[0] - bc[0], ac[1] - bc[1]) / diag


def predict_box(left: list[float], right: list[float], t: float) -> list[float]:
    return [a + (b - a) * t for a, b in zip(left, right)]


def consecutive_run(frames: list[int]) -> int:
    best = run = 0
    previous = None
    for frame in sorted(frames):
        run = run + 1 if previous is not None and frame == previous + 1 else 1
        best = max(best, run)
        previous = frame
    return best


def build_plan() -> dict:
    module = load_roi_module()
    roi_by_video = json.loads(ROI_PATH.read_text(encoding="utf-8-sig"))["videos"]
    with sqlite3.connect(DB_PATH) as con:
        patches = {(v, f): json.loads(j) for v, f, j in con.execute(
            "SELECT video_id, frame_index, detections_json FROM frame_patches"
        )}

    frames: dict[tuple[str, int], list[dict]] = {}
    inside_by_frame: dict[tuple[str, int], list[tuple[int, dict]]] = {}
    tracks: dict[tuple[str, str, str], dict[int, dict]] = defaultdict(dict)
    for path in sorted(SOURCE.glob("*.jsonl")):
        video = path.stem
        if video not in roi_by_video:  # PTIT is intentionally excluded.
            continue
        with path.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream):
                rec = json.loads(line)
                frame = int(rec.get("frame_index", line_no))
                detections = patches.get((video, frame), rec.get("detections", []))
                frames[(video, frame)] = detections
                polygons = module.regions_at(roi_by_video[video], frame)
                inside = []
                for index, det in enumerate(detections):
                    box = det.get("xyxy")
                    if not box:
                        continue
                    cx, cy = center(box)
                    if not any(module.point_inside(cx, cy, poly) for poly in polygons):
                        continue
                    inside.append((index, det))
                    if det.get("class") in VEHICLES and det.get("track_id") is not None:
                        key = (video, det["class"], str(det["track_id"]))
                        tracks[key][frame] = {"index": index, "row": det}
                inside_by_frame[(video, frame)] = inside

    raw_by_row: dict[tuple, list[dict]] = defaultdict(list)
    candidate_gaps = 0
    for (video, cls, track_id), observations in tracks.items():
        ordered = sorted(observations)
        for left_frame, right_frame in zip(ordered, ordered[1:]):
            gap = right_frame - left_frame - 1
            if gap < MIN_GAP or gap > MAX_GAP:
                continue
            candidate_gaps += 1
            left_box = observations[left_frame]["row"]["xyxy"]
            right_box = observations[right_frame]["row"]["xyxy"]
            matches = []
            ambiguous_frames = []
            for frame in range(left_frame + 1, right_frame):
                key = (video, frame)
                if key not in frames:
                    continue
                t = (frame - left_frame) / (right_frame - left_frame)
                predicted = predict_box(left_box, right_box, t)
                pw, ph = max(1.0, predicted[2] - predicted[0]), max(1.0, predicted[3] - predicted[1])
                null_matches = []
                competitors = []
                for index, det in inside_by_frame.get(key, []):
                    box = det.get("xyxy")
                    if not box:
                        continue
                    score = iou(predicted, box)
                    distance = center_distance_norm(predicted, box)
                    if det.get("class") == cls and det.get("track_id") is None:
                        rw = max(1.0, box[2] - box[0]) / pw
                        rh = max(1.0, box[3] - box[1]) / ph
                        if (float(det.get("conf") or 0) >= MIN_CONF and
                                (score >= MIN_IOU or distance <= MAX_CENTER_DIST) and
                                MIN_SIZE_RATIO <= rw <= MAX_SIZE_RATIO and MIN_SIZE_RATIO <= rh <= MAX_SIZE_RATIO):
                            null_matches.append({"frame": frame, "index": index, "row": det,
                                                "iou_to_predicted": round(score, 5),
                                                "center_distance_norm": round(distance, 5)})
                    elif det.get("class") in VEHICLES and det.get("class") != cls:
                        # Different-class vehicle boxes near the predicted path
                        # make a null-ID transfer unsafe.
                        if distance <= MAX_COMPETING_CENTER_DIST or score >= 0.20:
                            competitors.append(det)
                    elif det.get("class") == cls and det.get("track_id") is not None and str(det.get("track_id")) != track_id:
                        if distance <= MAX_COMPETING_CENTER_DIST or score >= 0.20:
                            competitors.append(det)
                if len(null_matches) == 1 and not competitors:
                    matches.append(null_matches[0])
                elif null_matches or competitors:
                    ambiguous_frames.append(frame)
            matched_frames = [x["frame"] for x in matches]
            if len(matches) < MIN_CONSECUTIVE or consecutive_run(matched_frames) < MIN_CONSECUTIVE:
                continue
            if len(matches) < max(MIN_CONSECUTIVE, math.ceil(gap * 0.4)):
                continue
            # A source row is eligible only if no other gap/track proposes it.
            proposal = {
                "video": video, "class": cls, "track_id": int(track_id),
                "left_frame": left_frame, "right_frame": right_frame, "gap_frames": gap,
                "left_row": observations[left_frame]["row"],
                "right_row": observations[right_frame]["row"],
                "matching_null_rows": matches,
                "ambiguous_frames": ambiguous_frames,
            }
            for match in matches:
                raw_by_row[(video, match["frame"], match["index"])].append(proposal)

    proposals = []
    for key, options in raw_by_row.items():
        if len(options) != 1:
            continue
        proposal = options[0]
        # A single gap may contain a match that is ambiguous with a second track
        # even if only one of its rows has another proposal. Hold the whole gap.
        if any(len(raw_by_row[(proposal["video"], m["frame"], m["index"])]) != 1
               for m in proposal["matching_null_rows"]):
            continue
        if proposal not in proposals:
            proposals.append(proposal)

    # Deduplicate row targets and reject any same-frame same-ID collisions.
    reassignment_rows = []
    seen_rows = set()
    for proposal in proposals:
        for match in proposal["matching_null_rows"]:
            row_key = (proposal["video"], match["frame"], match["index"])
            if row_key in seen_rows:
                continue
            seen_rows.add(row_key)
            detections = frames[(proposal["video"], match["frame"])]
            if any(d.get("class") == proposal["class"] and str(d.get("track_id")) == str(proposal["track_id"])
                   for d in detections):
                continue
            reassignment_rows.append({
                "video": proposal["video"], "frame": match["frame"], "index": match["index"],
                "class": proposal["class"], "track_id": proposal["track_id"],
                "row": match["row"], "iou_to_predicted": match["iou_to_predicted"],
                "center_distance_norm": match["center_distance_norm"],
                "left_frame": proposal["left_frame"], "right_frame": proposal["right_frame"],
            })
    reassignment_rows.sort(key=lambda x: (x["video"], x["frame"], x["index"]))
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_version": 268,
        "draft_db": str(DB_PATH.relative_to(ROOT)),
        "roi_rule": "active segmented ROI; candidate and track centers inside the effective polygon",
        "candidate_rule": "same-ID vehicle gap of 6-15 frames; existing same-class null-ID box must match interpolated endpoint box by IoU>=0.45 or center distance<=0.24 box diagonals; size ratio 0.65-1.50; conf>=0.20; >=3 consecutive matches and no nearby competing vehicle track",
        "candidate_gap_count": candidate_gaps,
        "proposals": proposals,
        "row_reassignments": reassignment_rows,
        "applied": False,
    }


def apply_plan(plan: dict) -> None:
    edits_by_frame = defaultdict(list)
    for edit in plan["row_reassignments"]:
        edits_by_frame[(edit["video"], edit["frame"])].append(edit)
    source_by_frame = {}
    for path in SOURCE.glob("*.jsonl"):
        video = path.stem
        with path.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream):
                rec = json.loads(line)
                frame = int(rec.get("frame_index", line_no))
                if (video, frame) in edits_by_frame:
                    source_by_frame[(video, frame)] = rec.get("detections", [])
    with sqlite3.connect(DB_PATH) as con:
        con.execute("BEGIN IMMEDIATE")
        updated = {}
        for key, edits in edits_by_frame.items():
            row = con.execute("SELECT detections_json FROM frame_patches WHERE video_id=? AND frame_index=?", key).fetchone()
            detections = json.loads(row[0]) if row else source_by_frame[key]
            for edit in edits:
                i = edit["index"]
                if i >= len(detections) or detections[i] != edit["row"]:
                    raise RuntimeError(f"Stale target row at {key} index {i}")
                if detections[i].get("track_id") is not None:
                    raise RuntimeError(f"Refusing to overwrite assigned ID at {key} index {i}")
                if any(d.get("class") == edit["class"] and str(d.get("track_id")) == str(edit["track_id"]) for d in detections):
                    raise RuntimeError(f"Destination ID collision at {key}")
            for edit in edits:
                revised = dict(detections[edit["index"]])
                revised["track_id"] = edit["track_id"]
                revised["track_repair"] = "same_id_gap_untracked_bridge"
                revised["gap_bridge_from"] = edit["left_frame"]
                revised["gap_bridge_to"] = edit["right_frame"]
                detections[edit["index"]] = revised
            updated[key] = detections
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for (video, frame), detections in updated.items():
            con.execute(
                "INSERT INTO frame_patches(video_id,frame_index,detections_json,updated_at) VALUES(?,?,?,?) "
                "ON CONFLICT(video_id,frame_index) DO UPDATE SET detections_json=excluded.detections_json,updated_at=excluded.updated_at",
                (video, frame, json.dumps(detections, ensure_ascii=False), timestamp),
            )
            actual = json.loads(con.execute("SELECT detections_json FROM frame_patches WHERE video_id=? AND frame_index=?", (video, frame)).fetchone()[0])
            if actual != detections:
                raise RuntimeError(f"Read-back failed at {video} {frame}")
        con.commit()
    plan["applied"] = True
    plan["applied_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    plan["affected_rows"] = len(plan["row_reassignments"])
    plan["affected_frames"] = len(edits_by_frame)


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
    print(f"candidate gaps={plan['candidate_gap_count']}; gap proposals={len(plan['proposals'])}; null rows={len(plan['row_reassignments'])}; applied={plan['applied']}")
    for proposal in plan["proposals"]:
        print(proposal["video"],proposal["class"],proposal["track_id"],proposal["left_frame"],proposal["right_frame"],"matches",[x["frame"] for x in proposal["matching_null_rows"]])
    print(args.output)


if __name__ == "__main__":
    main()
