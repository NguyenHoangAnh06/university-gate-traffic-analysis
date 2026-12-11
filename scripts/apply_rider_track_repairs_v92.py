"""Remove short untracked motorcycle duplicates nested in an established track."""
from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v91"
TARGET = ROOT / "botsort_by_class_60_repaired_v92"
RIDER_AUDIT = ROOT / "untracked_motorcycle_rider_review_v91" / "audit.json"
SAM_METRICS = ROOT / "rider_trackless_followup_v91" / "neu002_55170_sam2_metrics.json"


def area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection(a: list[float], b: list[float]) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a: list[float], b: list[float]) -> float:
    inter = intersection(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union else 0.0


def center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def rider_bikes(rows: list[dict], person_id: int) -> list[dict]:
    people = [r for r in rows if r.get("class") == "person" and r.get("track_id") == person_id]
    if len(people) != 1:
        raise ValueError(f"expected one person {person_id}, got {len(people)}")
    person = people[0]
    x, y, u, v = person["xyxy"]
    height, center_x = v - y, (x + u) / 2
    result = []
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
        result.append(row)
    return result


def main() -> None:
    if not SOURCE.is_dir() or TARGET.exists():
        raise FileExistsError(f"source missing or refusing to overwrite target: {TARGET}")
    rider_report = json.loads(RIDER_AUDIT.read_text(encoding="utf-8-sig"))
    if not any((r["person"], r["start"], r["end"]) == (55170, 971, 976)
               for r in rider_report.get("neu_002", [])):
        raise ValueError("expected residual NEU_002 candidate is missing")
    mask_metrics = json.loads(SAM_METRICS.read_text(encoding="utf-8-sig"))
    expected_masks = {971, 974, 976}
    if {r["frame"] for r in mask_metrics} != expected_masks or min(r["mask_containment"] for r in mask_metrics) < 0.80:
        raise ValueError("SAM2 mask-containment evidence is incomplete or changed")

    TARGET.mkdir()
    frames_total = boxes_before = boxes_after = 0
    evidence = []
    for source_path in sorted(SOURCE.glob("*.jsonl")):
        if source_path.stem != "neu_002":
            shutil.copy2(source_path, TARGET / source_path.name)
            with source_path.open(encoding="utf-8") as stream:
                for line in stream:
                    frames_total += 1
                    count = len(json.loads(line)["detections"])
                    boxes_before += count
                    boxes_after += count
            continue

        lines = source_path.read_text(encoding="utf-8").splitlines(keepends=True)
        frames = [json.loads(line) for line in lines]
        detections_by_frame = [frame["detections"] for frame in frames]
        track_rows = []
        removed_indices = {}
        offsets = []
        for frame_index in range(971, 977):
            rows = detections_by_frame[frame_index]
            candidates = rider_bikes(rows, 55170)
            keepers = [r for r in rows if r.get("class") == "motorcycle" and r.get("track_id") == 37561]
            if len(candidates) != 1 or len(keepers) != 1:
                raise ValueError(f"missing duplicate pair at neu_002:{frame_index}")
            candidate, keeper = candidates[0], keepers[0]
            score = iou(candidate["xyxy"], keeper["xyxy"])
            box_containment = intersection(candidate["xyxy"], keeper["xyxy"]) / max(area(candidate["xyxy"]), 1.0)
            if score < 0.35 or box_containment < 0.85:
                raise ValueError(f"weak same-object box evidence at neu_002:{frame_index}")
            ca, cb = center(candidate["xyxy"]), center(keeper["xyxy"])
            offsets.append((ca[0] - cb[0], ca[1] - cb[1]))
            index = next(i for i, row in enumerate(rows) if row is candidate)
            removed_indices[frame_index] = index
            track_rows.append(keeper)
            evidence.append({
                "frame": frame_index,
                "removed": candidate,
                "keeper_track_id": 37561,
                "keeper": keeper,
                "box_iou": round(score, 4),
                "candidate_box_containment": round(box_containment, 4),
            })

        if max(x for x, _ in offsets) - min(x for x, _ in offsets) > 7:
            raise ValueError("horizontal candidate-to-track offset is unstable")
        if max(y for _, y in offsets) - min(y for _, y in offsets) > 8:
            raise ValueError("vertical candidate-to-track offset is unstable")
        track_frames = [
            i for i, rows in enumerate(detections_by_frame)
            if any(r.get("class") == "motorcycle" and r.get("track_id") == 37561 for r in rows)
        ]
        if track_frames != list(range(921, 984)):
            raise ValueError("keeper track is no longer continuous through the rider segment")

        lines_out = []
        video_before = sum(len(rows) for rows in detections_by_frame)
        video_after = 0
        for frame_index, (line, frame) in enumerate(zip(lines, frames)):
            if frame_index in removed_indices:
                index = removed_indices[frame_index]
                frame["detections"] = [r for i, r in enumerate(frame["detections"]) if i != index]
            video_after += len(frame["detections"])
            if frame_index in removed_indices:
                ending = "\n" if line.endswith("\n") else ""
                lines_out.append(json.dumps(frame, ensure_ascii=False, separators=(",", ":")) + ending)
            else:
                lines_out.append(line)
            frames_total += 1
        (TARGET / source_path.name).write_text("".join(lines_out), encoding="utf-8", newline="")
        boxes_before += video_before
        boxes_after += video_after
        print(source_path.stem, "removed", len(removed_indices), flush=True)

    if frames_total != 26667 or boxes_after != boxes_before - 6:
        raise AssertionError(f"unexpected output counts {frames_total=} {boxes_before=} {boxes_after=}")
    audit = {
        "source_version": 91,
        "version": 92,
        "method": "remove a short untracked motorcycle box when it is nested in one long continuous same-class ID, repeats rider-linked geometry, has stable relative motion, and SAM2 masks remain mostly contained by the tracked vehicle mask",
        "counts": {
            "frames": frames_total,
            "boxes_before": boxes_before,
            "boxes_after": boxes_after,
            "trackless_duplicates_removed": 6,
            "track_ids_added": 0,
        },
        "video": "neu_002",
        "keeper_track_id": 37561,
        "keeper_track_frames": [921, 983],
        "candidate_to_keeper_center_offsets_px": [[round(x, 2), round(y, 2)] for x, y in offsets],
        "sam2_mask_evidence": mask_metrics,
        "evidence": evidence,
        "status": "algorithmic pseudo-label repair; still requires human review before Gold use",
    }
    (TARGET / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit["counts"], ensure_ascii=False))
    print("OUTPUT", TARGET)


if __name__ == "__main__":
    main()
