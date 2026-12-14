"""Adjudicate the V228 R26 reacquisition candidates; propose only the fully cross-checked merge."""

import json
import math
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
ROUND = GAP / "internal_gap_visual_review_v228_round26"
LABELS = ROOT / "botsort_by_class_60_repaired_v229"
SUMMARY = ROUND / "summary.json"
OUT = GAP / "gap_bridge_decision_v229.json"


def load_review_verdicts():
    verdicts = {}
    files = [
        (ROUND / "review_agent_01.json", "cases"),
        (ROUND / "review_agent_02.json", "results"),
        (ROUND / "review_agent_03.json", "cases"),
    ]
    for path, key in files:
        document = json.loads(path.read_text(encoding="utf-8"))
        for row in document[key]:
            index = int(row["index"])
            if index in verdicts:
                raise AssertionError(f"Duplicate primary review for case {index}")
            verdict = row.get("verdict")
            if verdict == "DISTINCT":
                verdict = "DIFFERENT"
            if verdict not in {"SAME", "DIFFERENT", "HOLD"}:
                raise AssertionError(f"Invalid verdict for case {index}: {verdict}")
            verdicts[index] = {"verdict": verdict, "reviewer": document.get("reviewer", path.name), "rationale": row.get("rationale", "")}
    if set(verdicts) != set(range(1, 21)):
        raise AssertionError(f"Expected one primary verdict for all 20 cases, got {sorted(verdicts)}")
    return verdicts


def load_crosschecks():
    checks = {}
    for filename in ("crosscheck_same_05_07.json",):
        document = json.loads((ROUND / filename).read_text(encoding="utf-8"))
        for row in document["results"]:
            checks[int(row["index"])] = {"verdict": "DIFFERENT" if row["verdict"] == "DISTINCT" else row["verdict"], "file": filename, "rationale": row.get("rationale", "")}
    for filename in ("crosscheck_same_14.json", "crosscheck_same_20.json"):
        row = json.loads((ROUND / filename).read_text(encoding="utf-8"))
        index = int(row.get("index", row.get("candidate_index")))
        checks[index] = {"verdict": "DIFFERENT" if row["verdict"] == "DISTINCT" else row["verdict"], "file": filename, "rationale": row.get("rationale", "")}
    if set(checks) != {5, 7, 14, 20}:
        raise AssertionError(f"Unexpected cross-check cases: {sorted(checks)}")
    return checks


def collect_pair_observations(video, old_id, alternate_id):
    path = LABELS / f"{video}.jsonl"
    old = []
    alternate = []
    with path.open(encoding="utf-8") as stream:
        for frame_index, line in enumerate(stream):
            record = json.loads(line)
            if int(record.get("canonical_frame_index", -1)) != frame_index:
                raise AssertionError(f"Noncanonical frame {video}:{frame_index}")
            for row in record["detections"]:
                if row.get("track_id") == old_id:
                    old.append({"frame": frame_index, **row})
                elif row.get("track_id") == alternate_id:
                    alternate.append({"frame": frame_index, **row})
    return old, alternate


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def center_distance(a, b):
    ca = ((a[0] + a[2]) * 0.5, (a[1] + a[3]) * 0.5)
    cb = ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)
    return math.hypot(ca[0] - cb[0], ca[1] - cb[1])


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    if summary.get("version") != 228 or summary.get("round") != 26:
        raise AssertionError("Expected V228 internal-gap round 26")
    primary = load_review_verdicts()
    crosschecks = load_crosschecks()
    candidates = summary["candidates"]
    if len(candidates) != 20:
        raise AssertionError(f"Expected 20 R26 candidates, got {len(candidates)}")

    adjudications = []
    for index, candidate in enumerate(candidates, 1):
        initial = primary[index]
        root = crosschecks.get(index, initial)
        row = {
            "index": index,
            "video": candidate["video"],
            "class": candidate["class"],
            "old_id": int(candidate["old_id"]),
            "alternate_id": int(candidate["alternate_id"]),
            "gap_frames": int(candidate["gap_frames"]),
            "primary_reviewer_verdict": initial["verdict"],
            "primary_reviewer": initial["reviewer"],
            "root_verdict": root["verdict"],
            "root_evidence": root["rationale"],
            "independent_crosscheck": crosschecks.get(index),
        }
        adjudications.append(row)
    counts = Counter(row["root_verdict"] for row in adjudications)
    expected_counts = {"DIFFERENT": 17, "SAME": 1, "HOLD": 2}
    if dict(counts) != expected_counts:
        raise AssertionError(f"Unexpected root adjudication counts: {dict(counts)}")

    candidate20 = candidates[19]
    expected_key = ("hust_002", "motorcycle", 6073, 7645)
    actual_key = (candidate20["video"], candidate20["class"], int(candidate20["old_id"]), int(candidate20["alternate_id"]))
    if actual_key != expected_key or adjudications[19]["root_verdict"] != "SAME":
        raise AssertionError(f"Only the cross-checked HUST002 pair may be proposed, got {actual_key}")
    old, alt = collect_pair_observations("hust_002", 6073, 7645)
    if len(old) != 216 or len(alt) != 55:
        raise AssertionError({"old_observations": len(old), "alternate_observations": len(alt)})
    if [old[0]["frame"], old[-1]["frame"]] != [617, 985] or [alt[0]["frame"], alt[-1]["frame"]] != [708, 776]:
        raise AssertionError("Full-lifetime frame ranges differ from the cross-check")
    if any(row["class"] != "motorcycle" for row in old + alt):
        raise AssertionError("Merge classes must agree and stay motorcycle")
    old_by_frame = {row["frame"]: row for row in old}
    alt_by_frame = {row["frame"]: row for row in alt}
    if len(old_by_frame) != len(old) or len(alt_by_frame) != len(alt):
        raise AssertionError("Repeated track ID row within a frame")
    overlap_frames = sorted(set(old_by_frame) & set(alt_by_frame))
    crosscheck = json.loads((ROUND / "crosscheck_same_20.json").read_text(encoding="utf-8"))
    if overlap_frames != crosscheck["same_frame_overlap"]["frames"]:
        raise AssertionError("Full-lifetime overlap differs from independent cross-check")
    if len(overlap_frames) != 23:
        raise AssertionError(f"Expected 23 overlap frames, got {len(overlap_frames)}")
    suppressed = []
    ious = []
    distances = []
    for frame in overlap_frames:
        old_row, alt_row = old_by_frame[frame], alt_by_frame[frame]
        if old_row["class"] != alt_row["class"]:
            raise AssertionError(f"Class conflict at overlap frame {frame}")
        ious.append(iou(old_row["xyxy"], alt_row["xyxy"]))
        distances.append(center_distance(old_row["xyxy"], alt_row["xyxy"]))
        suppressed.append({
            "frame": frame,
            "class": "motorcycle",
            "track_id": 7645,
            "conf": alt_row.get("conf"),
            "xyxy": alt_row["xyxy"],
            "keeper_box": old_row["xyxy"],
            "keeper_conf": old_row.get("conf"),
        })
    alt_only_frames = sorted(set(alt_by_frame) - set(old_by_frame))
    if len(alt_only_frames) != 32:
        raise AssertionError(f"Expected 32 alternate-only rows to remap, got {len(alt_only_frames)}")
    applied = [{
        "video": "hust_002",
        "class": "motorcycle",
        "from_track_id": 7645,
        "to_track_id": 6073,
        "old_observations": len(old),
        "alternate_observations": len(alt),
        "remapped_observations": len(alt_only_frames),
        "overlap_rows_suppressed": len(suppressed),
        "overlap_frames": overlap_frames,
        "alternate_only_frames": alt_only_frames,
        "suppressed_alternate_rows": suppressed,
        "geometry_summary": {
            "mean_overlap_iou": round(sum(ious) / len(ious), 3),
            "median_center_distance_px": round(sorted(distances)[len(distances) // 2], 1),
            "reviewed_as_partial_boxes_of_same_motorcycle": True,
        },
        "crosscheck": "internal_gap_visual_review_v228_round26/crosscheck_same_20.json",
    }]
    result = {
        "decision_version": 229,
        "source_label_version": 229,
        "target_label_version": 230,
        "review_batch": "internal_gap_visual_review_v228_round26",
        "reviewed_candidate_count": len(adjudications),
        "root_verdict_counts": dict(counts),
        "labels_updated": False,
        "review_method": "Three reviewers screened disjoint cases; root consolidated all findings and independently checked all proposed SAME pairs across complete track lifetimes. Three initial SAME proposals were downgraded after cross-checks showed co-visible separate objects. Only the same-motorcycle pair with repeated partial-box overlap across 23 frames is proposed for conservative repair.",
        "candidate_adjudications": adjudications,
        "full_lifetime_validation": {
            "video": "hust_002", "class": "motorcycle", "old_id": 6073, "alternate_id": 7645,
            "old_count": len(old), "old_frame_range": [old[0]["frame"], old[-1]["frame"]],
            "alternate_count": len(alt), "alternate_frame_range": [alt[0]["frame"], alt[-1]["frame"]],
            "overlap_frame_count": len(overlap_frames), "overlap_frames": overlap_frames,
            "alternate_only_frame_count": len(alt_only_frames), "alternate_only_frames": alt_only_frames,
        },
        "applied_remaps": applied,
        "notes": "V230 remains a reviewed pseudo-label set, not ground truth; 17 different-object pairs and two ambiguous pairs remain unchanged.",
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "verdicts": dict(counts), "merge": applied[0]["from_track_id"], "to": applied[0]["to_track_id"], "remap_rows": len(alt_only_frames), "suppressed_rows": len(suppressed), "mean_overlap_iou": applied[0]["geometry_summary"]["mean_overlap_iou"], "decision": str(OUT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
