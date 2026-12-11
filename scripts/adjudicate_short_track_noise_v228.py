"""Record root decisions for V228 1-5-box tracklets; no row removal was confirmed."""
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BATCH = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "short_track_noise_review_v228_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"

DISPUTED_HOLDS = {
    16: "hust_003 motorcycle ID6259 f402: nearby frames contain motorcycle detections moving through the same partly occluded tree/fence region; the one-row box cannot be distinguished safely from a real bike.",
    27: "hust_002 person ID1530 f89-f91: same-position person detections occur at f88 and later nearby boxes move through f94-f100; red clothing behind the fence can be a real pedestrian.",
    28: "hust_003 person ID54132 f1834: adjacent frames contain multiple person detections in the crossing and a moving motorcycle; the box can be a real rider/pedestrian, not just the pole.",
    31: "hust_001 person ID10590 f278-f279: neighboring untracked person boxes at f277 and f280 occupy nearly the same position, supporting a real partly occluded person near the post.",
    32: "hust_003 person ID54510 f1845-f1846: neighboring frames f1840-f1846 contain repeated person boxes at the left edge and a nearby motorcycle; this is a plausible truncated person, not proven background.",
    34: "neu_002 person ID38250 f598: adjacent person boxes move from x1549 at f592 toward x1489 at f604 through the same scene region, supporting a moving/partly occluded person rather than a static pillar object.",
}

HOLD_EVIDENCE = (
    "Root reviewed the contact sheet, focus crops, raw context frames, and nearby V227 detections. "
    "The box remains compatible with a real pedestrian, rider, or vehicle, including partial occlusion, edge truncation, or track fragmentation. "
    "Short track length or low confidence alone is not deletion evidence."
)


def main():
    if OUTCOMES.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTCOMES}")
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    if len(candidates) != 50:
        raise AssertionError(f"Expected 50 candidates, got {len(candidates)}")
    outcomes = []
    for index, candidate in enumerate(candidates, 1):
        evidence = DISPUTED_HOLDS.get(index, HOLD_EVIDENCE)
        assigned_reviewer = "reviewer_01" if index <= 17 else ("reviewer_02" if index <= 34 else "reviewer_03")
        outcomes.append({
            "review_index": index,
            "video": candidate["video"],
            "class": candidate["class"],
            "track_id": int(candidate["track_id"]),
            "candidate_frames": [int(frame) for frame in candidate["frames"]],
            "initial_verdict": "PENDING_VISUAL_REVIEW",
            "assigned_reviewer": assigned_reviewer,
            "independent_visual_review_count": 2 if index in DISPUTED_HOLDS else 1,
            "root_cross_checked": True,
            "root_verdict": "HOLD",
            "root_remove_tracked_frames": [],
            "root_remove_untracked_rows": [],
            "root_evidence": evidence,
        })
    counts = Counter(row["root_verdict"] for row in outcomes)
    result = {
        "review_batch": "short_track_noise_review_v228_batch1",
        "selection_source_version": 227,
        "adjudication_source_version": 227,
        "target_label_version": 227,
        "labels_updated": False,
        "reviewed_tracklet_count": len(outcomes),
        "root_verdict_counts": dict(counts),
        "review_method": (
            "Three independent read-only reviewers inspected disjoint ranges; root inspected all contact pages and cross-checked every proposed removal against raw adjacent frames and nearby detections. "
            "Six proposed deletions were rejected after the source frames supported real or plausibly real objects. All 50 tracklets remain HOLD; no data row or identity was changed. "
            "Track length and detector confidence were used only to rank review priority, never as a deletion rule."
        ),
        "expected_removed_tracked_rows": 0,
        "reviewed_outcomes": outcomes,
    }
    OUTCOMES.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "reviewed": len(outcomes), "verdicts": dict(counts), "removed_rows": 0, "path": str(OUTCOMES)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
