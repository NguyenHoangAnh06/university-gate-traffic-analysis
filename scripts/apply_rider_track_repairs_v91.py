"""Bridge one rider-linked track and remove a repeated motorcycle-on-rider false positive."""
from __future__ import annotations

import json
import math
import shutil
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v90"
TARGET = ROOT / "botsort_by_class_60_repaired_v91"
RIDER_AUDIT = ROOT / "untracked_motorcycle_rider_review_v90" / "audit.json"
SAM_METRICS = ROOT / "rider_trackless_followup_v90" / "vutm002_76026_sam2_metrics.json"


def area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection(a: list[float], b: list[float]) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h


def iou(a: list[float], b: list[float]) -> float:
    inter = intersection(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union else 0.0


def center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def rider_candidates(rows: list[dict], person_id: int) -> list[dict]:
    people = [r for r in rows if r.get("class") == "person" and r.get("track_id") == person_id]
    if len(people) != 1:
        raise ValueError(f"expected one person {person_id}, got {len(people)}")
    person = people[0]
    x, y, u, v = person["xyxy"]
    height = v - y
    center_x = (x + u) / 2
    options = []
    for row in rows:
        if row.get("class") != "motorcycle" or row.get("track_id") is not None or row.get("conf", 0) < 0.14:
            continue
        a, b, c, d = row["xyxy"]
        width, bike_height = c - a, d - b
        if width < 18 or bike_height < 18 or not 0.65 <= height / bike_height <= 2.8:
            continue
        if abs(center_x - (a + c) / 2) > 0.30 * width:
            continue
        if not 0.27 <= (v - b) / bike_height <= 0.93 or b - y < 0.30 * height:
            continue
        options.append(row)
    return options


def main() -> None:
    if not SOURCE.is_dir() or TARGET.exists():
        raise FileExistsError(f"source missing or refusing to overwrite target: {TARGET}")
    rider_report = json.loads(RIDER_AUDIT.read_text(encoding="utf-8-sig"))
    remaining = {
        (video, case["person"], case["start"], case["end"])
        for video, cases in rider_report.items()
        for case in cases
    }
    if ("neu_002", 55170, 971, 983) not in remaining:
        raise ValueError("NEU_002 rider continuation candidate missing")
    if ("vutm_002", 76026, 2035, 2042) not in remaining:
        raise ValueError("VUTM_002 duplicate candidate missing")

    sam_metrics = json.loads(SAM_METRICS.read_text(encoding="utf-8-sig"))
    expected_sam = {2035: 0.0, 2038: 0.0, 2042: 0.0}
    if {r["frame"]: r["mask_iou"] for r in sam_metrics} != expected_sam:
        raise ValueError("SAM2 evidence changed or is incomplete")

    TARGET.mkdir()
    frame_count = 0
    boxes_before = 0
    boxes_after = 0
    video_audit = {}

    for source_path in sorted(SOURCE.glob("*.jsonl")):
        video = source_path.stem
        if video not in {"neu_002", "vutm_002"}:
            shutil.copy2(source_path, TARGET / source_path.name)
            with source_path.open(encoding="utf-8") as stream:
                for line in stream:
                    frame_count += 1
                    count = len(json.loads(line)["detections"])
                    boxes_before += count
                    boxes_after += count
            continue

        lines = source_path.read_text(encoding="utf-8").splitlines(keepends=True)
        frames = [json.loads(line) for line in lines]
        rows_by_frame = [frame["detections"] for frame in frames]
        video_before = sum(len(rows) for rows in rows_by_frame)
        removed_indices: dict[int, set[int]] = {}
        added_rows: dict[int, list[dict]] = {}
        details = {}

        if video == "neu_002":
            person_id, keeper_id = 55170, 37561
            existing_frames = [
                i for i, rows in enumerate(rows_by_frame)
                if any(r.get("class") == "motorcycle" and r.get("track_id") == keeper_id for r in rows)
            ]
            if existing_frames != list(range(921, 977)):
                raise ValueError(f"keeper {keeper_id} frames changed: {existing_frames}")

            overlap_offsets = []
            for frame_index in range(971, 977):
                rows = rows_by_frame[frame_index]
                candidate = rider_candidates(rows, person_id)
                keepers = [r for r in rows if r.get("class") == "motorcycle" and r.get("track_id") == keeper_id]
                if len(candidate) != 1 or len(keepers) != 1:
                    raise ValueError(f"missing bridge evidence at neu_002:{frame_index}")
                score = iou(candidate[0]["xyxy"], keepers[0]["xyxy"])
                if score < 0.35:
                    raise ValueError(f"candidate no longer matches keeper at neu_002:{frame_index}")
                ca, cb = center(candidate[0]["xyxy"]), center(keepers[0]["xyxy"])
                overlap_offsets.append((ca[0] - cb[0], ca[1] - cb[1]))
            if max(x for x, _ in overlap_offsets) - min(x for x, _ in overlap_offsets) > 7:
                raise ValueError("horizontal rider-to-vehicle offset is unstable")
            if max(y for _, y in overlap_offsets) - min(y for _, y in overlap_offsets) > 8:
                raise ValueError("vertical rider-to-vehicle offset is unstable")

            continuation = []
            previous = None
            for frame_index in range(977, 984):
                rows = rows_by_frame[frame_index]
                candidate = rider_candidates(rows, person_id)
                if len(candidate) != 1:
                    raise ValueError(f"expected one continuation box at neu_002:{frame_index}")
                if any(r.get("track_id") == keeper_id for r in rows):
                    raise ValueError(f"keeper ID already exists in frame neu_002:{frame_index}")
                box = candidate[0]["xyxy"]
                if any(r.get("class") == "motorcycle" and r.get("track_id") is not None
                       and iou(box, r["xyxy"]) >= 0.15 for r in rows):
                    raise ValueError(f"continuation overlaps another tracked motorcycle at {frame_index}")
                if previous is not None and math.dist(center(previous), center(box)) > 14:
                    raise ValueError(f"continuation motion discontinuity at neu_002:{frame_index}")
                candidate[0]["track_id"] = keeper_id
                candidate[0]["track_repair"] = "rider_motion_continuation_v91"
                added_rows.setdefault(frame_index, []).append(candidate[0])
                continuation.append({"frame": frame_index, "xyxy": box, "conf": candidate[0]["conf"]})
                previous = box
            details["continued_existing_track"] = {
                "person_track_id": person_id,
                "motorcycle_track_id": keeper_id,
                "original_id_frames": existing_frames,
                "continuation_frames": len(continuation),
                "prior_box_center_offsets": [[round(x, 2), round(y, 2)] for x, y in overlap_offsets],
                "evidence": continuation,
            }

        if video == "vutm_002":
            person_id, keeper_id, start, end = 76026, 66679, 2035, 2042
            track_frames = []
            candidate_rows = []
            offsets = []
            box_ious = []
            confidences = []
            for frame_index in range(start, end + 1):
                rows = rows_by_frame[frame_index]
                candidate = rider_candidates(rows, person_id)
                keeper = [r for r in rows if r.get("class") == "motorcycle" and r.get("track_id") == keeper_id]
                if len(candidate) != 1 or len(keeper) != 1:
                    raise ValueError(f"missing duplicate evidence at vutm_002:{frame_index}")
                cbox, kbox = candidate[0]["xyxy"], keeper[0]["xyxy"]
                score = iou(cbox, kbox)
                if not 0.10 <= score <= 0.17 or keeper[0]["conf"] <= candidate[0]["conf"]:
                    raise ValueError(f"duplicate evidence threshold failed at vutm_002:{frame_index}")
                cc, kc = center(cbox), center(kbox)
                offsets.append((cc[0] - kc[0], cc[1] - kc[1]))
                box_ious.append(score)
                confidences.append((candidate[0]["conf"], keeper[0]["conf"]))
                index = next(i for i, row in enumerate(rows) if row is candidate[0])
                removed_indices.setdefault(frame_index, set()).add(index)
                candidate_rows.append({"frame": frame_index, "removed": candidate[0],
                                       "keeper_track_id": keeper_id, "keeper_conf": keeper[0]["conf"],
                                       "box_iou": round(score, 4)})
                track_frames.append(frame_index)

            if max(x for x, _ in offsets) - min(x for x, _ in offsets) > 6:
                raise ValueError("candidate and keeper horizontal offset is unstable")
            if max(y for _, y in offsets) - min(y for _, y in offsets) > 14:
                raise ValueError("candidate and keeper vertical offset is unstable")
            candidate_centers = [center(r["removed"]["xyxy"]) for r in candidate_rows]
            keeper_centers = [center(rows_by_frame[i][next(j for j, r in enumerate(rows_by_frame[i])
                if r.get("class") == "motorcycle" and r.get("track_id") == keeper_id)]["xyxy"])
                for i in track_frames]
            residuals = [math.dist((candidate_centers[i + 1][0] - candidate_centers[i][0],
                                    candidate_centers[i + 1][1] - candidate_centers[i][1]),
                                   (keeper_centers[i + 1][0] - keeper_centers[i][0],
                                    keeper_centers[i + 1][1] - keeper_centers[i][1]))
                         for i in range(len(track_frames) - 1)]
            if max(residuals, default=0) > 8:
                raise ValueError(f"candidate and keeper motion diverged: {max(residuals):.1f}px")
            if len(track_frames) != 8 or sum(k > c for c, k in confidences) != 8:
                raise ValueError("keeper persistence/confidence evidence changed")

            details["removed_rider_false_positives"] = {
                "person_track_id": person_id,
                "keeper_motorcycle_track_id": keeper_id,
                "frames": len(candidate_rows),
                "track_lifetime_frames": sum(
                    any(r.get("class") == "motorcycle" and r.get("track_id") == keeper_id for r in rows)
                    for rows in rows_by_frame
                ),
                "keeper_higher_confidence_frames": 8,
                "candidate_keeper_box_iou": [round(x, 4) for x in box_ious],
                "candidate_keeper_center_offset_px": [[round(x, 2), round(y, 2)] for x, y in offsets],
                "max_motion_residual_px": round(max(residuals, default=0), 3),
                "sam2_prompt_mask_iou": {str(r["frame"]): r["mask_iou"] for r in sam_metrics},
                "sam2_visual_review": "candidate masks on the rider region; keeper masks on the motorcycle body",
                "evidence": candidate_rows,
            }

        out_lines = []
        video_after = 0
        for frame_index, (line, frame) in enumerate(zip(lines, frames)):
            rows = frame["detections"]
            deleted = removed_indices.get(frame_index, set())
            if deleted:
                frame["detections"] = [r for i, r in enumerate(rows) if i not in deleted]
            video_after += len(frame["detections"])
            if deleted or added_rows.get(frame_index):
                ending = "\n" if line.endswith("\n") else ""
                out_lines.append(json.dumps(frame, ensure_ascii=False, separators=(",", ":")) + ending)
            else:
                out_lines.append(line)
            frame_count += 1
        (TARGET / source_path.name).write_text("".join(out_lines), encoding="utf-8", newline="")
        boxes_before += video_before
        boxes_after += video_after
        video_audit[video] = {
            "frames": len(frames),
            "boxes_before": video_before,
            "boxes_after": video_after,
            **details,
        }
        print(video, "linked", sum(x.get("continuation_frames", 0) for x in [details.get("continued_existing_track", {})]),
              "removed", sum(x.get("frames", 0) for x in [details.get("removed_rider_false_positives", {})]), flush=True)

    expected_frames = 26667
    if frame_count != expected_frames or boxes_after != boxes_before - 8:
        raise AssertionError(f"count mismatch: {frame_count=} {boxes_before=} {boxes_after=}")
    audit = {
        "source_version": 90,
        "version": 91,
        "method": "bridge rider-linked detections to a contiguous existing track; remove repeated lower-confidence motorcycle boxes on the rider when same-object motion and SAM2 mask review support a false positive",
        "counts": {
            "frames": frame_count,
            "boxes_before": boxes_before,
            "boxes_after": boxes_after,
            "track_ids_added_to_existing_track": 7,
            "trackless_false_positives_removed": 8,
            "new_track_ids": 0,
        },
        "videos": video_audit,
        "ambiguous_sequence_kept": {
            "video": "neu_002",
            "person_track_id": 50994,
            "start": 914,
            "end": 920,
            "reason": "overlaps different persistent motorcycle tracks across the segment; identity cannot be assigned safely",
        },
        "status": "algorithmic pseudo-label repair; still requires human review before Gold use",
    }
    (TARGET / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit["counts"], ensure_ascii=False))
    print("OUTPUT", TARGET)


if __name__ == "__main__":
    main()
