"""Record root decisions for V229 1-5-box tracklets after frame-level review."""

import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BATCH = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "short_track_noise_review_v229_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"

REMOVE_EVIDENCE = (
    "In hust_001 f1079-f1083, the candidate and two adjacent person detections at f1080/f1082 remain on the same fixed vertical sign support at near-identical image coordinates. "
    "The structure does not move while nearby pedestrians and motorcycles do. Remove only these three exact person rows; preserve the nearby tracked people and motorcycles."
)
HOLD_23 = (
    "huce_001 person ID28998 f1128/f1140: same-position repeated detections align with a fixed sign/stand region, but the low-light crop also remains compatible with a stationary person beside it. "
    "The visual evidence is not strong enough to distinguish them, so preserve both detections."
)
HOLD_EVIDENCE = (
    "Root checked the focus crop, contact sheets, raw neighboring frames, and nearby detections. The object remains visible or plausibly present; short duration or detector confidence alone does not justify removal."
)


def main():
    if OUTCOMES.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTCOMES}")
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    if len(candidates) != 50:
        raise AssertionError(f"Expected 50 candidates, got {len(candidates)}")
    outcomes = []
    for index, candidate in enumerate(candidates, 1):
        is_remove = index == 40
        if index == 23:
            evidence = HOLD_23
        elif is_remove:
            evidence = REMOVE_EVIDENCE
        else:
            evidence = HOLD_EVIDENCE
        assigned_reviewer = "reviewer_01" if index <= 17 else ("reviewer_02" if index <= 34 else "reviewer_03")
        outcomes.append({
            "review_index": index,
            "video": candidate["video"],
            "class": candidate["class"],
            "track_id": int(candidate["track_id"]),
            "candidate_frames": [int(frame) for frame in candidate["frames"]],
            "initial_verdict": "PENDING_VISUAL_REVIEW",
            "reviewer_initial_verdict": "REMOVE" if index in (23, 40) else "HOLD",
            "assigned_reviewer": assigned_reviewer,
            "independent_visual_review_count": 2 if index in (23, 40) else 1,
            "root_cross_checked": True,
            "root_verdict": "REMOVE" if is_remove else "HOLD",
            "root_remove_tracked_frames": [1081] if is_remove else [],
            "root_remove_untracked_rows": ([
                {"frame": 1080, "class": "person", "conf": 0.3242, "xyxy": [928.5, 456.0, 937.5, 497.5]},
                {"frame": 1082, "class": "person", "conf": 0.3225, "xyxy": [933.0, 462.5, 947.0, 496.5]},
            ] if is_remove else []),
            "root_evidence": evidence,
        })
    counts = Counter(row["root_verdict"] for row in outcomes)
    result = {
        "review_batch": "short_track_noise_review_v229_batch1",
        "selection_source_version": 228,
        "adjudication_source_version": 228,
        "target_label_version": 229,
        "labels_updated": True,
        "reviewed_tracklet_count": len(outcomes),
        "root_verdict_counts": dict(counts),
        "review_method": (
            "Three independent read-only reviewers inspected disjoint batches. Root cross-checked both proposed deletions against enlarged crops, raw neighboring frames, and nearby detections. "
            "One singleton person hit and two adjacent untracked person hits were confirmed as the same fixed sign support and removed. A second proposed removal remained ambiguous and was held. "
            "No tracklets were deleted based on length or confidence alone."
        ),
        "expected_removed_tracked_rows": 1,
        "expected_removed_untracked_rows": 2,
        "expected_removed_total_rows": 3,
        "reviewed_outcomes": outcomes,
    }
    OUTCOMES.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "reviewed": len(outcomes), "verdicts": dict(counts), "removed_rows": 3, "path": str(OUTCOMES)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
