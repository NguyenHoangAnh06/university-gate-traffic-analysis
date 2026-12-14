"""Audit recurring cross-class vehicle boxes in the current editable draft.

The default run only writes an inspectable plan. `--apply` removes a no-ID box
only when it repeatedly overlaps a different-class, tracked vehicle box in the
active ROI (IoU >= 0.80 on >= 5 distinct frames). Full removed rows and matched
tracked rows are stored in the plan for reversal and verification.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "botsort_by_class_60_repaired_v268"
ROI_PATH = ROOT / "roi_config_v268.json"
DB_PATH = ROOT / "label_editor_v268" / "draft" / "annotations.sqlite3"
OUT_PATH = ROOT / "gap_redetection_review" / "roi_cross_class_duplicate_null_box_plan.json"
MIN_IOU = 0.80
MIN_FRAMES = 5


def box_iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1.0, area_a + area_b - inter)


def load_roi_module():
    scanner = HERE / "scan_current_draft.py"
    spec = importlib.util.spec_from_file_location("roi_current_draft_scan", scanner)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def build_plan() -> dict:
    roi_module = load_roi_module()
    roi_by_video = json.loads(ROI_PATH.read_text(encoding="utf-8-sig"))["videos"]
    with sqlite3.connect(DB_PATH) as con:
        patches = {
            (video, frame): json.loads(payload)
            for video, frame, payload in con.execute(
                "SELECT video_id, frame_index, detections_json FROM frame_patches"
            )
        }

    pairs: dict[tuple, dict[int, dict]] = defaultdict(dict)
    vehicles = roi_module.VEHICLES
    for path in sorted(SOURCE.glob("*.jsonl")):
        video = path.stem
        if video not in roi_by_video:  # PTIT is intentionally excluded.
            continue
        with path.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream):
                record = json.loads(line)
                frame = int(record.get("frame_index", line_no))
                detections = patches.get((video, frame), record.get("detections", []))
                polygons = roi_module.regions_at(roi_by_video[video], frame)
                inside = []
                for index, det in enumerate(detections):
                    box = det.get("xyxy")
                    if not box or det.get("class") not in vehicles:
                        continue
                    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                    if any(roi_module.point_inside(cx, cy, polygon) for polygon in polygons):
                        inside.append((index, det))

                for i, (idx_a, a) in enumerate(inside):
                    for idx_b, b in inside[i + 1:]:
                        if a.get("class") == b.get("class"):
                            continue
                        a_id, b_id = a.get("track_id"), b.get("track_id")
                        if (a_id is None) == (b_id is None):
                            continue
                        iou = box_iou(a["xyxy"], b["xyxy"])
                        if iou < MIN_IOU:
                            continue
                        untracked_index, untracked = (idx_a, a) if a_id is None else (idx_b, b)
                        tracked_index, tracked = (idx_b, b) if a_id is None else (idx_a, a)
                        key = (video, str(untracked.get("class")), str(tracked.get("class")), str(tracked.get("track_id")))
                        pairs[key][frame] = {
                            "frame": frame,
                            "untracked_index": untracked_index,
                            "untracked": untracked,
                            "tracked_index": tracked_index,
                            "tracked": tracked,
                            "iou": round(iou, 5),
                        }

    qualified = []
    for key, by_frame in pairs.items():
        observations = [by_frame[f] for f in sorted(by_frame)]
        if len(observations) < MIN_FRAMES:
            continue
        qualified.append({
            "video": key[0],
            "untracked_class": key[1],
            "tracked_class": key[2],
            "tracked_id": key[3],
            "frames": [x["frame"] for x in observations],
            "mean_iou": round(sum(x["iou"] for x in observations) / len(observations), 5),
            "observations": observations,
        })

    # A single null-ID row can match more than one tracked ID. Deduplicate exact
    # row targets while recording every eligible pair that supports its removal.
    row_evidence: dict[tuple, dict] = {}
    for pair_index, pair in enumerate(qualified):
        for observation in pair["observations"]:
            row = observation["untracked"]
            target_key = (pair["video"], observation["frame"], observation["untracked_index"])
            item = row_evidence.setdefault(target_key, {
                "video": pair["video"],
                "frame": observation["frame"],
                "index": observation["untracked_index"],
                "removed_row": row,
                "evidence": [],
            })
            item["evidence"].append({
                "tracked_class": observation["tracked"]["class"],
                "tracked_id": observation["tracked"]["track_id"],
                "tracked_row": observation["tracked"],
                "iou": observation["iou"],
            })

    deletions = list(row_evidence.values())
    deletions.sort(key=lambda x: (x["video"], x["frame"], x["index"]))
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_version": 268,
        "draft_db": str(DB_PATH.relative_to(ROOT)),
        "roi_rule": "active segmented ROI; detection centroid must be inside effective ROI polygon(s); PTIT excluded",
        "candidate_rule": f"different vehicle classes; one row has null track ID; IoU >= {MIN_IOU} on >= {MIN_FRAMES} distinct frames for the same tracked ID/class pair",
        "edit_rule": "delete only the null-ID row in each supported frame; preserve the tracked row and all other detections",
        "qualified_pair_count": len(qualified),
        "unique_null_id_rows_to_remove": len(deletions),
        "pairs": qualified,
        "deletions": deletions,
        "applied": False,
    }


def apply_plan(plan: dict) -> None:
    # Read from the current state, verify exact index and complete object before
    # writing, then replace each affected frame patch in a single transaction.
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for target in plan["deletions"]:
        grouped[(target["video"], target["frame"])].append(target)

    with sqlite3.connect(DB_PATH) as con:
        con.execute("BEGIN IMMEDIATE")
        source_by_frame = {}
        for path in SOURCE.glob("*.jsonl"):
            video = path.stem
            if video not in json.loads(ROI_PATH.read_text(encoding="utf-8-sig"))["videos"]:
                continue
            with path.open(encoding="utf-8-sig") as stream:
                for line_no, line in enumerate(stream):
                    record = json.loads(line)
                    frame = int(record.get("frame_index", line_no))
                    if (video, frame) in grouped:
                        source_by_frame[(video, frame)] = record.get("detections", [])
        current_by_frame = {}
        for video, frame in grouped:
            row = con.execute(
                "SELECT detections_json FROM frame_patches WHERE video_id=? AND frame_index=?",
                (video, frame),
            ).fetchone()
            current_by_frame[(video, frame)] = json.loads(row[0]) if row else source_by_frame[(video, frame)]

        edits = {}
        for key, targets in grouped.items():
            detections = current_by_frame[key]
            indices = sorted((t["index"] for t in targets), reverse=True)
            for target in targets:
                idx = target["index"]
                if idx >= len(detections) or detections[idx] != target["removed_row"]:
                    raise RuntimeError(f"Exact-row check failed before write: {key} index {idx}")
                if detections[idx].get("track_id") is not None:
                    raise RuntimeError(f"Refusing non-null ID deletion at {key} index {idx}")
            for idx in indices:
                del detections[idx]
            edits[key] = detections

        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for (video, frame), detections in edits.items():
            con.execute(
                "INSERT INTO frame_patches(video_id, frame_index, detections_json, updated_at) VALUES(?,?,?,?) "
                "ON CONFLICT(video_id, frame_index) DO UPDATE SET detections_json=excluded.detections_json, updated_at=excluded.updated_at",
                (video, frame, json.dumps(detections, ensure_ascii=False), timestamp),
            )

        # Read back before commit while the transaction remains reversible.
        for (video, frame), detections in edits.items():
            raw = con.execute(
                "SELECT detections_json FROM frame_patches WHERE video_id=? AND frame_index=?",
                (video, frame),
            ).fetchone()[0]
            if json.loads(raw) != detections:
                raise RuntimeError(f"Read-back verification failed: {video} frame {frame}")
        con.commit()

    plan["applied"] = True
    plan["applied_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    plan["affected_frames"] = len(grouped)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="apply the plan after dry-run inspection")
    parser.add_argument("--output", type=Path, default=OUT_PATH, help="plan/report path")
    args = parser.parse_args()
    if args.output.exists():
        existing = json.loads(args.output.read_text(encoding="utf-8"))
        if existing.get("applied"):
            raise SystemExit(f"Refusing to overwrite applied reversal report: {args.output}")
    plan = build_plan()
    # Persist the full reversal rows before the SQLite write. If the process is
    # interrupted after commit, the exact rows to restore still remain on disk.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.apply:
        apply_plan(plan)
    args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    pair_counts = Counter((p["untracked_class"], p["tracked_class"]) for p in plan["pairs"])
    row_counts = Counter(d["video"] for d in plan["deletions"])
    print(f"qualified pairs={plan['qualified_pair_count']}; unique null-ID rows={plan['unique_null_id_rows_to_remove']}; applied={plan['applied']}")
    print("pair class counts:", dict(pair_counts))
    print("row counts by video:", dict(sorted(row_counts.items())))
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
