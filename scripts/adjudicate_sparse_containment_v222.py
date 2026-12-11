"""Record conservative visual decisions for V222 containment candidates.

Containment geometry only nominates candidates for review. This script writes
the reviewed decision ledger after visual confirmation; it does not edit labels.
"""
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v221"
BATCH = GAP / "short_track_containment_review_v222_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"

# Review-index -> exact track/keeper pair and frames confirmed as the same
# visible object. Every row remains independently guarded by the source check.
REMOVE = {
    1: (12577, 12415, [869, 870, 871, 872, 873], "motorcycle"),
    5: (439, 13, [23], "motorcycle"),
    6: (18031, 17971, [1572], "motorcycle"),
    11: (14863, 5635, [479, 480, 481, 482], "motorcycle"),
    15: (1885, 1147, [89, 90, 91, 92], "motorcycle"),
    16: (505, 13, [26], "motorcycle"),
    23: (3865, 3217, [348, 349, 350, 351, 352], "motorcycle"),
    25: (14311, 9985, [1359, 1360, 1361, 1362, 1363], "motorcycle"),
    27: (25225, 25279, [627, 628, 629], "motorcycle"),
    30: (19627, 16639, [659, 660], "motorcycle"),
    35: (22398, 21804, [1283], "person"),
    41: (30342, 28446, [1053], "person"),
    43: (32166, 30606, [899, 900, 901], "person"),
    44: (81959, 66354, [1556], "person"),
    45: (36234, 36120, [1212], "person"),
    47: (36240, 27438, [557, 558, 559], "person"),
    48: (94350, 80280, [1567, 1568, 1569, 1572], "person"),
    49: (124572, 117456, [2376, 2377, 2378], "person"),
    50: (42354, 39102, [1443, 1444], "person"),
    51: (22800, 12360, [631, 632, 633, 634], "person"),
    54: (29304, 27312, [518, 519, 521], "person"),
    55: (13098, 12498, [157, 158, 159], "person"),
    56: (65394, 63324, [1025, 1026, 1027], "person"),
    58: (34884, 33738, [1187, 1188, 1189, 1190], "person"),
}

# Preserve candidate rows where the longer track has no same-frame box.
PRESERVE = {23: [352]}


def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection(a, b):
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return width * height


def main():
    if OUTCOMES.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTCOMES}")
    integrity = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if integrity.get("status") != "passed" or integrity.get("version") != 221:
        raise AssertionError("V221 integrity must pass before adjudicating V222")
    summary = json.loads((BATCH / "summary.json").read_text(encoding="utf-8"))
    if summary.get("source_version") != 221 or summary.get("version") != 222:
        raise AssertionError("Unexpected V222 source/batch version")
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    if len(candidates) != 60 or summary.get("review_candidates") != 60:
        raise AssertionError(f"Expected the exact rendered batch of 60, got {len(candidates)}")

    # Load only the source videos represented by removal decisions.
    source_frames = {}
    for index in REMOVE:
        video = candidates[index - 1]["video"]
        if video not in source_frames:
            path = SOURCE / f"{video}.jsonl"
            source_frames[video] = [json.loads(line) for line in path.open(encoding="utf-8")]

    outcomes = []
    counts = Counter()
    removed_rows = 0
    for index, candidate in enumerate(candidates, 1):
        candidate_frames = [int(frame) for frame in candidate["frames"]]
        if index in REMOVE:
            track_id, keeper_id, expected_candidate_frames, cls = REMOVE[index]
            if (int(candidate["track_id"]) != track_id
                    or int(candidate["keeper_track_id"]) != keeper_id
                    or candidate["class"] != cls
                    or candidate_frames != expected_candidate_frames):
                raise AssertionError(f"Candidate #{index} changed since visual review")
            preserve_frames = [int(frame) for frame in PRESERVE.get(index, [])]
            if not set(preserve_frames).issubset(candidate_frames):
                raise AssertionError(f"Preserved rows fall outside candidate #{index}")
            remove_frames = [frame for frame in candidate_frames if frame not in preserve_frames]
            ratios = []
            for frame in remove_frames:
                record = source_frames[candidate["video"]][frame]
                rows = [row for row in record["detections"] if row.get("track_id") is not None]
                target = [row for row in rows if int(row["track_id"]) == track_id]
                keeper = [row for row in rows if int(row["track_id"]) == keeper_id]
                if len(target) != 1 or len(keeper) != 1:
                    raise AssertionError(f"Missing/duplicate target or keeper at candidate #{index}, frame {frame}")
                if target[0]["class"] != cls or keeper[0]["class"] != cls:
                    raise AssertionError(f"Class mismatch at candidate #{index}, frame {frame}")
                target_box, keeper_box = target[0]["xyxy"], keeper[0]["xyxy"]
                if target_box != candidate["boxes"][candidate_frames.index(frame)]:
                    raise AssertionError(f"Candidate box changed at candidate #{index}, frame {frame}")
                ratio = intersection(target_box, keeper_box) / max(1.0, box_area(target_box))
                ratios.append(ratio)
            for frame in preserve_frames:
                record = source_frames[candidate["video"]][frame]
                rows = [row for row in record["detections"] if row.get("track_id") is not None]
                if not any(int(row["track_id"]) == track_id and row["class"] == cls for row in rows):
                    raise AssertionError(f"Preserved candidate row missing at #{index}, frame {frame}")
                if any(int(row["track_id"]) == keeper_id for row in rows):
                    raise AssertionError(f"Unexpected keeper at preserved row #{index}, frame {frame}")
            if min(ratios) < 0.90:
                raise AssertionError(f"Containment evidence changed at candidate #{index}: {ratios}")
            evidence = (
                f"Three independent read-only reviews plus root visual cross-check of the focus sequence and source context "
                f"show the candidate box follows the same visible {cls} as keeper ID {keeper_id} in every removal frame. "
                f"The candidate is a contained duplicate/sub-box (per-frame containment {min(ratios):.3f}-{max(ratios):.3f}); "
                "remove only the exact duplicate rows and preserve the longer keeper."
            )
            if preserve_frames:
                evidence += (
                    f" Candidate frame(s) {preserve_frames} remain because the keeper has no same-frame detection there; "
                    "the standalone candidate is not proven duplicate."
                )
            verdict = "PARTIAL_REMOVE_TRACKED" if preserve_frames else "REMOVE_TRACKED"
            remove_tracked_frames = remove_frames
            keeper_track_id = keeper_id
            counts[verdict] += 1
            removed_rows += len(remove_frames)
        else:
            verdict = "HOLD"
            remove_tracked_frames = []
            keeper_track_id = int(candidate["keeper_track_id"])
            evidence = (
                "Reviewed the candidate/keeper focus sequence and contact page. Containment alone does not prove identity; "
                "the crop shows crowding, occlusion, adjacent objects, uncertain association, or insufficient object detail. "
                "Preserve all candidate rows pending stronger evidence."
            )
            counts[verdict] += 1
        outcomes.append({
            "review_index": index,
            "video": candidate["video"],
            "class": candidate["class"],
            "track_id": int(candidate["track_id"]),
            "keeper_track_id": keeper_track_id,
            "candidate_frames": candidate_frames,
            "initial_verdict": "PENDING_VISUAL_REVIEW",
            "root_verdict": verdict,
            "root_remove_tracked_frames": remove_tracked_frames,
            "root_remove_untracked_rows": [],
            "root_evidence": evidence,
        })

    if (counts["REMOVE_TRACKED"], counts["PARTIAL_REMOVE_TRACKED"], counts["HOLD"], removed_rows) != (23, 1, 36, 66):
        raise AssertionError(f"Unexpected decisions: {dict(counts)}, removed rows={removed_rows}")
    result = {
        "review_batch": "short_track_containment_review_v222_batch1",
        "selection_source_version": 221,
        "adjudication_source_version": 221,
        "target_label_version": 222,
        "reviewed_tracklet_count": 60,
        "root_verdict_counts": dict(counts),
        "review_method": (
            "The scan nominated 1-5-box tracks nested in longer same-class tracks; geometry was only a review filter. "
            "Three independent read-only reviewers inspected separate candidate ranges; root cross-checked the proposed "
            "removals using candidate/keeper focus sequences and source context. Only visually confirmed same-object "
            "duplicate sub-box tracks were selected for exact-row removal. Ambiguous crowd, edge, and occlusion cases "
            "remain HOLD. This is pseudo-label cleanup, not ground truth."
        ),
        "expected_removed_tracked_rows": removed_rows,
        "reviewed_outcomes": outcomes,
    }
    OUTCOMES.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "written",
        "outcomes": len(outcomes),
        "verdicts": dict(counts),
        "removed_rows": removed_rows,
        "path": str(OUTCOMES),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
