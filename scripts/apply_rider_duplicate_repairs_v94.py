"""Remove rider-linked motorcycle fragments nested inside the same tracked bike."""
from __future__ import annotations

import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v93"
TARGET = ROOT / "botsort_by_class_60_repaired_v94"
VIDEO = "neu_002"
PERSON_ID = 50994
PAIRS = {914: 34963, 915: 34963, 916: 34963, 919: 37477, 920: 37477}
SAM_METRICS = ROOT / "gap_redetection_review" / "rider_ambiguity_neu002_sam2_v93.json"
YOLOE_AUDIT = ROOT / "gap_redetection_review" / "rider_ambiguity_neu002_yoloe_v93.json"


def area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection(a: list[float], b: list[float]) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a: list[float], b: list[float]) -> float:
    inter = intersection(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union else 0.0


def find_rider_motorcycle(rows: list[dict], person_id: int) -> list[dict]:
    people = [r for r in rows if r.get("class") == "person" and r.get("track_id") == person_id]
    if len(people) != 1:
        raise ValueError(f"expected one person {person_id}, got {len(people)}")
    x, y, u, v = people[0]["xyxy"]
    height, center_x = v - y, (x + u) / 2
    found = []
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
        found.append(row)
    return found


def validate(directory: Path, frames_expected: int, boxes_expected: int) -> dict:
    frame_count = box_count = 0
    for path in sorted(directory.glob("*.jsonl")):
        seen_classes: dict[int, str] = {}
        with path.open(encoding="utf-8") as stream:
            for i, line in enumerate(stream):
                frame = json.loads(line)
                if int(frame["canonical_frame_index"]) != i:
                    raise ValueError(f"frame index mismatch: {path.name}:{i}")
                seen_ids = set()
                for row in frame["detections"]:
                    box = list(map(float, row["xyxy"]))
                    if not all(math.isfinite(v) for v in box) or box[2] <= box[0] or box[3] <= box[1]:
                        raise ValueError(f"invalid box: {path.name}:{i}:{row}")
                    track = row.get("track_id")
                    if track is not None:
                        track = int(track)
                        if track in seen_ids:
                            raise ValueError(f"duplicate track in frame: {path.name}:{i}:{track}")
                        seen_ids.add(track)
                        old = seen_classes.setdefault(track, row["class"])
                        if old != row["class"]:
                            raise ValueError(f"class switch: {path.name}:{track}:{old}->{row['class']}")
                frame_count += 1
                box_count += len(frame["detections"])
    if (frame_count, box_count) != (frames_expected, boxes_expected):
        raise ValueError(f"unexpected totals: {(frame_count, box_count)}")
    return {"frames": frame_count, "boxes": box_count}


def main() -> None:
    if not SOURCE.is_dir() or TARGET.exists():
        raise FileExistsError(f"source missing or refusing to overwrite target: {TARGET}")
    sam = json.loads(SAM_METRICS.read_text(encoding="utf-8"))
    yoloe = json.loads(YOLOE_AUDIT.read_text(encoding="utf-8"))
    sam_by_frame = {r["frame"]: r for r in sam}
    yoloe_by_frame = {r["frame"]: r for r in yoloe}
    if set(sam_by_frame) != set(PAIRS) or set(yoloe_by_frame) != set(range(914, 921)):
        raise ValueError("incomplete SAM2 or YOLOE evidence for the seven-frame rider segment")
    if min(r["candidate_mask_containment_in_keeper"] for r in sam) < 0.95:
        raise ValueError("SAM2 candidate mask is not sufficiently contained by the keeper vehicle")
    if any(not any(p["class"] == "motorcycle" for p in rec["yoloe"]) for rec in yoloe):
        raise ValueError("YOLOE did not confirm a motorcycle in every rider-segment frame")

    source_totals = validate(SOURCE, 26667, 2174349)
    TARGET.mkdir()
    removed = []
    frame_count = 0
    for source_path in sorted(SOURCE.glob("*.jsonl")):
        target_path = TARGET / source_path.name
        if source_path.stem != VIDEO:
            shutil.copy2(source_path, target_path)
            with source_path.open(encoding="utf-8") as stream:
                frame_count += sum(1 for _ in stream)
            continue

        output = []
        with source_path.open(encoding="utf-8") as stream:
            for frame_index, line in enumerate(stream):
                frame = json.loads(line)
                rows = frame["detections"]
                if frame_index in PAIRS:
                    candidates = find_rider_motorcycle(rows, PERSON_ID)
                    keepers = [r for r in rows if r.get("class") == "motorcycle" and r.get("track_id") == PAIRS[frame_index]]
                    if len(candidates) != 1 or len(keepers) != 1:
                        raise ValueError(f"expected one candidate and keeper at {frame_index}")
                    candidate, keeper = candidates[0], keepers[0]
                    box_containment = intersection(candidate["xyxy"], keeper["xyxy"]) / max(area(candidate["xyxy"]), 1.0)
                    metrics = sam_by_frame[frame_index]
                    if box_containment < 0.97 or iou(candidate["xyxy"], keeper["xyxy"]) < 0.32:
                        raise ValueError(f"weak box overlap at frame {frame_index}: {box_containment=}")
                    if metrics["candidate_mask_containment_in_keeper"] < 0.95:
                        raise ValueError(f"weak SAM2 containment at frame {frame_index}")
                    row_index = next(i for i, row in enumerate(rows) if row is candidate)
                    removed.append({
                        "frame": frame_index,
                        "index_before_removal": row_index,
                        "removed_candidate": candidate,
                        "keeper_track_id": PAIRS[frame_index],
                        "keeper": keeper,
                        "box_iou": round(iou(candidate["xyxy"], keeper["xyxy"]), 4),
                        "box_containment": round(box_containment, 4),
                        "sam2": metrics,
                    })
                    frame["detections"] = [r for i, r in enumerate(rows) if i != row_index]
                    output.append(json.dumps(frame, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    output.append(line)
                frame_count += 1
        target_path.write_text("".join(output), encoding="utf-8", newline="")

    # Keep the two unresolved middle detections. They have no same-frame tracked
    # keeper with strong SAM2 containment, so this repair must not touch them.
    if len(removed) != len(PAIRS) or {r["frame"] for r in removed} != set(PAIRS):
        raise AssertionError(f"unexpected changes: {len(removed)}")
    residual_frames = []
    for i in (917, 918):
        rows = json.loads((TARGET / f"{VIDEO}.jsonl").read_text(encoding="utf-8").splitlines()[i])["detections"]
        candidates = find_rider_motorcycle(rows, PERSON_ID)
        if len(candidates) != 1:
            raise AssertionError(f"expected one ambiguous residual candidate in frame {i}")
        residual_frames.append({"frame": i, "person_id": PERSON_ID, "candidate": candidates[0]})

    target_totals = validate(TARGET, 26667, source_totals["boxes"] - len(removed))
    audit = {
        "source_version": 93,
        "version": 94,
        "video": VIDEO,
        "method": "remove a rider-linked motorcycle fragment only when its box overlaps the keeper track and SAM2.1-B masks show at least 95% candidate-mask containment; YOLOE-26x independently confirms a motorcycle is present, so the kept larger track box preserves the vehicle",
        "counts": {
            "frames": target_totals["frames"],
            "boxes_before": source_totals["boxes"],
            "boxes_after": target_totals["boxes"],
            "duplicate_boxes_removed": len(removed),
            "track_ids_added": 0,
        },
        "evidence_files": [
            "../gap_redetection_review/rider_ambiguity_neu002_sam2_v93.json",
            "../gap_redetection_review/rider_ambiguity_neu002_sam2_v93.jpg",
            "../gap_redetection_review/rider_ambiguity_neu002_yoloe_v93.json",
            "../gap_redetection_review/rider_ambiguity_neu002_yoloe_v93.jpg",
        ],
        "removed": removed,
        "preserved_ambiguous_frames": residual_frames,
        "status": "algorithmic pseudo-label repair; still requires human review before Gold use",
    }
    (TARGET / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit["counts"], ensure_ascii=False))
    print("OUTPUT", TARGET)


if __name__ == "__main__":
    main()
