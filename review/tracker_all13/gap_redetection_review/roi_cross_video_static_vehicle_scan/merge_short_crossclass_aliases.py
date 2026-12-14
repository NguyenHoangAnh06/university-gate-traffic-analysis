"""Merge tiny cross-class duplicate tracklets into established tracks in ROI.

Candidates must have <=10 in-ROI rows, be at least 5x shorter than the target,
overlap the target on >=80% of their rows (>=5 frames at IoU >=0.80 and mean IoU >=0.88), and
have a >=0.03 higher mean confidence on the longer target track. Any unmatched
short-track row must be within 5 frames of the target and within 0.20 target-box
diagonals of its nearest observation. Ambiguous multi-target aliases are held.

Default execution writes a dry-run plan. Use --apply only after reviewing it.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "botsort_by_class_60_repaired_v268"
ROI_PATH = ROOT / "roi_config_v268.json"
DB_PATH = ROOT / "label_editor_v268" / "draft" / "annotations.sqlite3"
OUT_PATH = ROOT / "gap_redetection_review" / "roi_short_crossclass_alias_merge_plan.json"
MAX_SHORT_ROWS = 10
MIN_LENGTH_RATIO = 5.0
MIN_OVERLAP_ROWS = 5
MIN_OVERLAP_FRACTION = 0.80
MIN_FRAME_IOU = 0.80
MIN_MEAN_IOU = 0.88
MIN_TARGET_CONF_MARGIN = 0.03
MAX_BRIDGE_GAP = 5
MAX_NORMALIZED_CENTER_DISTANCE = 0.20


def iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return intersection / max(1.0, aa + ab - intersection)


def normalized_center_distance(a: list[float], b: list[float]) -> float:
    ac = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    bc = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    diagonal = max(1.0, ((b[2] - b[0]) ** 2 + (b[3] - b[1]) ** 2) ** 0.5)
    return ((ac[0] - bc[0]) ** 2 + (ac[1] - bc[1]) ** 2) ** 0.5 / diagonal


def load_roi_module():
    spec = importlib.util.spec_from_file_location("roi_current_draft_scan", HERE / "scan_current_draft.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def build_candidates() -> list[dict]:
    module = load_roi_module()
    roi_by_video = json.loads(ROI_PATH.read_text(encoding="utf-8-sig"))["videos"]
    with sqlite3.connect(DB_PATH) as con:
        patches = {(v, f): json.loads(j) for v, f, j in con.execute(
            "SELECT video_id, frame_index, detections_json FROM frame_patches"
        )}

    tracks: dict[tuple[str, str, str], dict[int, dict]] = defaultdict(dict)
    for path in sorted(SOURCE.glob("*.jsonl")):
        video = path.stem
        if video not in roi_by_video:
            continue
        with path.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream):
                rec = json.loads(line)
                frame = int(rec.get("frame_index", line_no))
                detections = patches.get((video, frame), rec.get("detections", []))
                polygons = module.regions_at(roi_by_video[video], frame)
                for index, det in enumerate(detections):
                    if det.get("class") not in module.VEHICLES or det.get("track_id") is None or not det.get("xyxy"):
                        continue
                    box = det["xyxy"]
                    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                    if not any(module.point_inside(cx, cy, polygon) for polygon in polygons):
                        continue
                    key = (video, det["class"], str(det["track_id"]))
                    tracks[key][frame] = {"index": index, "row": det}

    raw_candidates = []
    videos = sorted({key[0] for key in tracks})
    for video in videos:
        keys = [key for key in tracks if key[0] == video]
        for short_key in keys:
            short_track = tracks[short_key]
            if len(short_track) < 1 or len(short_track) > MAX_SHORT_ROWS:
                continue
            target_options = []
            for target_key in keys:
                if target_key == short_key or target_key[1] == short_key[1]:
                    continue
                target_track = tracks[target_key]
                if len(target_track) < len(short_track) * MIN_LENGTH_RATIO:
                    continue
                obs = []
                unmatched = []
                for frame, short_item in sorted(short_track.items()):
                    target_item = target_track.get(frame)
                    if target_item:
                        score = iou(short_item["row"]["xyxy"], target_item["row"]["xyxy"])
                        if score >= MIN_FRAME_IOU:
                            obs.append({"frame": frame, "short": short_item, "target": target_item, "iou": score})
                            continue
                    nearest = min(target_track, key=lambda f: abs(f - frame))
                    gap = abs(nearest - frame)
                    distance = normalized_center_distance(short_item["row"]["xyxy"], target_track[nearest]["row"]["xyxy"])
                    unmatched.append({"frame": frame, "short": short_item, "nearest_frame": nearest,
                                      "gap": gap, "normalized_center_distance": distance})
                if len(obs) < MIN_OVERLAP_ROWS or len(obs) / len(short_track) < MIN_OVERLAP_FRACTION:
                    continue
                mean_iou = sum(x["iou"] for x in obs) / len(obs)
                if mean_iou < MIN_MEAN_IOU:
                    continue
                target_conf = sum(float(x["row"].get("conf") or 0) for x in target_track.values()) / len(target_track)
                short_conf = sum(float(x["row"].get("conf") or 0) for x in short_track.values()) / len(short_track)
                if target_conf < short_conf + MIN_TARGET_CONF_MARGIN:
                    continue
                if any(x["gap"] > MAX_BRIDGE_GAP or x["normalized_center_distance"] > MAX_NORMALIZED_CENTER_DISTANCE for x in unmatched):
                    continue
                target_options.append({
                    "video": video,
                    "short_class": short_key[1], "short_id": short_key[2],
                    "short_frames": sorted(short_track), "short_count": len(short_track),
                    "short_mean_conf": round(short_conf, 5),
                    "target_class": target_key[1], "target_id": target_key[2],
                    "target_frames": sorted(target_track), "target_count": len(target_track),
                    "target_mean_conf": round(target_conf, 5),
                    "overlap_frames": [x["frame"] for x in obs],
                    "mean_iou": round(mean_iou, 5),
                    "overlap_fraction_of_short": round(len(obs) / len(short_track), 5),
                    "overlap_observations": obs,
                    "bridged_unmatched_frames": unmatched,
                    "target_alternatives": 0,
                })
            if target_options:
                raw_candidates.extend(target_options)

    by_short: dict[tuple, list[dict]] = defaultdict(list)
    for candidate in raw_candidates:
        by_short[(candidate["video"], candidate["short_class"], candidate["short_id"])].append(candidate)
    # A short track must have exactly one qualifying longer-track destination.
    accepted = []
    for options in by_short.values():
        if len(options) == 1:
            accepted.append(options[0])
    # Avoid ambiguous merge chains and multiple non-overlapping rows being
    # assigned to one target ID on the same frame.
    source_tracks = {(c["video"], c["short_class"], c["short_id"]) for c in accepted}
    accepted = [c for c in accepted if (c["video"], c["target_class"], c["target_id"]) not in source_tracks]
    return accepted


def build_plan() -> dict:
    candidates = build_candidates()
    module = load_roi_module()
    roi_by_video = json.loads(ROI_PATH.read_text(encoding="utf-8-sig"))["videos"]
    with sqlite3.connect(DB_PATH) as con:
        patches = {(v, f): json.loads(j) for v, f, j in con.execute(
            "SELECT video_id, frame_index, detections_json FROM frame_patches"
        )}
    # Cache source detections for frames without an editor patch.
    source_frames = {}
    for path in SOURCE.glob("*.jsonl"):
        video = path.stem
        if video not in roi_by_video:
            continue
        with path.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream):
                rec = json.loads(line)
                frame = int(rec.get("frame_index", line_no))
                if any(c["video"] == video and frame in c["short_frames"] for c in candidates):
                    source_frames[(video, frame)] = rec.get("detections", [])
    frame_edits = []
    for candidate in candidates:
        video = candidate["video"]
        for frame in candidate["short_frames"]:
            current = patches.get((video, frame), source_frames.get((video, frame)))
            if current is None:
                raise RuntimeError(f"Missing source frame {video} {frame}")
            short_rows = [(i, d) for i, d in enumerate(current)
                          if d.get("class") == candidate["short_class"] and str(d.get("track_id")) == candidate["short_id"]]
            if len(short_rows) != 1:
                raise RuntimeError(f"Expected one short-track row at {video} {frame}; got {len(short_rows)}")
            target_rows = [(i, d) for i, d in enumerate(current)
                           if d.get("class") == candidate["target_class"] and str(d.get("track_id")) == candidate["target_id"]]
            if len(target_rows) > 1:
                raise RuntimeError(f"Destination ID collision at {video} {frame}")
            src_index, src_row = short_rows[0]
            if target_rows:
                dst_index, dst_row = target_rows[0]
                if iou(src_row["xyxy"], dst_row["xyxy"]) < MIN_FRAME_IOU:
                    raise RuntimeError(f"Target geometry changed at {video} {frame}")
                action = "remove_duplicate_short_row"
                dst_index_out = dst_index
                dst_row_out = dst_row
            else:
                if any(d.get("track_id") is not None and str(d.get("track_id")) == candidate["target_id"] for d in current):
                    raise RuntimeError(f"Destination ID collision at {video} {frame}")
                dst_index_out = None
                dst_row_out = None
                action = "reassign_short_row_to_target_id"
            frame_edits.append({
                "video": video, "frame": frame,
                "short_class": candidate["short_class"], "short_id": candidate["short_id"],
                "target_class": candidate["target_class"], "target_id": candidate["target_id"],
                "source_index": src_index, "source_row": src_row,
                "destination_index": dst_index_out, "destination_row": dst_row_out,
                "action": action,
            })
    frame_edits.sort(key=lambda x: (x["video"], x["frame"], x["source_index"]))
    reassignment_keys = [
        (x["video"], x["frame"], x["target_class"], x["target_id"])
        for x in frame_edits if x["action"] == "reassign_short_row_to_target_id"
    ]
    if len(reassignment_keys) != len(set(reassignment_keys)):
        raise RuntimeError("Multiple short rows would be assigned to the same target ID on one frame")
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_version": 268,
        "draft_db": str(DB_PATH.relative_to(ROOT)),
        "roi_rule": "active segmented ROI; only rows whose box centers are inside the effective ROI are eligible",
        "candidate_rule": "cross-class alias: short track <=10 rows, target >=5x longer, >=80% of short rows match at IoU>=0.80 on >=5 frames with mean IoU>=0.88, mean target-track confidence advantage >=0.03, unpaired rows bridge within 5 frames and 0.20 target-box diagonals, unique destination",
        "candidates": candidates,
        "frame_edits": frame_edits,
        "applied": False,
    }


def apply_plan(plan: dict) -> None:
    by_frame: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for edit in plan["frame_edits"]:
        by_frame[(edit["video"], edit["frame"])].append(edit)
    roi_videos = json.loads(ROI_PATH.read_text(encoding="utf-8-sig"))["videos"]
    source_by_frame = {}
    for path in SOURCE.glob("*.jsonl"):
        video = path.stem
        if video not in roi_videos:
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
            raw = con.execute("SELECT detections_json FROM frame_patches WHERE video_id=? AND frame_index=?", key).fetchone()
            current = json.loads(raw[0]) if raw else source_by_frame[key]
            # Validate the entire frame against the dry-run fingerprint.
            for edit in edits:
                idx = edit["source_index"]
                if idx >= len(current) or current[idx] != edit["source_row"]:
                    raise RuntimeError(f"Stale source row at {key} index {idx}")
                if edit["destination_index"] is not None:
                    didx = edit["destination_index"]
                    if didx >= len(current) or current[didx] != edit["destination_row"]:
                        raise RuntimeError(f"Stale destination row at {key} index {didx}")
            remove_indices = {e["source_index"] for e in edits if e["action"] == "remove_duplicate_short_row"}
            for edit in edits:
                if edit["action"] == "reassign_short_row_to_target_id":
                    idx = edit["source_index"]
                    revised = dict(current[idx])
                    revised["class"] = edit["target_class"]
                    revised["track_id"] = int(edit["target_id"])
                    revised["track_repair"] = "short_crossclass_alias_merge"
                    revised["track_alias_source_id"] = int(edit["short_id"])
                    current[idx] = revised
            for idx in sorted(remove_indices, reverse=True):
                del current[idx]
            updated[key] = current
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for (video, frame), detections in updated.items():
            con.execute(
                "INSERT INTO frame_patches(video_id, frame_index, detections_json, updated_at) VALUES(?,?,?,?) "
                "ON CONFLICT(video_id, frame_index) DO UPDATE SET detections_json=excluded.detections_json, updated_at=excluded.updated_at",
                (video, frame, json.dumps(detections, ensure_ascii=False), timestamp),
            )
        for (video, frame), detections in updated.items():
            actual = json.loads(con.execute(
                "SELECT detections_json FROM frame_patches WHERE video_id=? AND frame_index=?", (video, frame)
            ).fetchone()[0])
            if actual != detections:
                raise RuntimeError(f"Read-back failed at {video} {frame}")
        con.commit()
    plan["applied"] = True
    plan["applied_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    plan["affected_frames"] = len(by_frame)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="apply the reviewed plan")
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
    print(f"selected aliases={len(plan['candidates'])}; affected rows={len(plan['frame_edits'])}; applied={plan['applied']}")
    for item in plan["candidates"]:
        print(f"{item['video']} {item['short_class']} ID{item['short_id']} ({item['short_count']}) -> {item['target_class']} ID{item['target_id']} ({item['target_count']}); overlap {len(item['overlap_frames'])}/{item['short_count']}; IoU={item['mean_iou']:.3f}; conf {item['short_mean_conf']:.3f}->{item['target_mean_conf']:.3f}")
    print(args.output)


if __name__ == "__main__":
    main()
