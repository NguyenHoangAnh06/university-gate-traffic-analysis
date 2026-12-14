"""Record conservative visual adjudication for V213's sparse-track batch."""
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BATCH = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "short_track_noise_review_v213_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"

# Remove only tracklets with direct visual/context evidence of false detection,
# wrong class, rider-as-pedestrian duplication, or a duplicate of a stable track.
REMOVE = {
    5: "Across f1609-f1612, this short car track covers only a fragment of the same white vehicle represented by continuing car ID4838. Its boxes stay nested on the same vehicle region; neighboring context shows one car, not two. Remove only the duplicate fragment rows.",
    14: "At f707, the box encloses a pedestrian at the crosswalk and no motorcycle is visible in the box or neighboring context. This is a singleton motorcycle false positive on a walking person; remove the wrong-class row.",
    16: "At f1178, the small motorcycle box lands on a plant/small roadside object beside a pedestrian; no two-wheeler is visible in the crop or context. Remove this singleton false positive.",
    18: "At f718, the box is on a tree/wall-side background patch with no visible motorcycle. The crop and neighboring frames do not show a vehicle at this location; remove the singleton false positive.",
    19: "At f928, the box covers a person/building-side patch behind the gate, not a motorcycle. No vehicle is visible within the box or adjacent context; remove the singleton false positive.",
    30: "At f304, the person box lies on a fixed curb/road stripe. The source crop shows no person inside it; remove this singleton person false positive.",
    36: "At f967, the person box encloses the rider seated on the red motorcycle. Under the project convention, a mounted rider is not a separate pedestrian target; remove the rider-as-person row.",
    48: "At f1167-f1168, the motorcycle box sits on the standing/walking person and overlaps person ID69612 (about 0.50 and 0.39 IoU). The crop shows no motorcycle inside the box; remove these two wrong-class rows.",
    49: "Across f600-f602, the motorcycle box follows the same white-clothed pedestrian walking through the scene. The crop shows no motorcycle in the box; remove these three false motorcycle rows.",
    53: "Across f172-f175, this tiny car track is a duplicate fragment at the same fixed image location as continuing car ID758; the boxes share its visible region and neighboring frames show one vehicle. Remove only the duplicate short-track rows.",
    58: "Across f551-f554, the candidate boxes sit on the same partially occluded car behind the tree as continuing car ID2072 (overlap persists in all four frames); context shows one vehicle. Remove the duplicate short-track rows.",
}

HOLD_EVIDENCE = (
    "Reviewed the contact page, focus crop when present, neighboring source frames, and same-frame overlaps. "
    "No decisive evidence establishes a false detection, wrong class, rider duplicate, or duplicate track. "
    "Preserve the rows for a later pass; short track length or low confidence alone is not deletion evidence."
)


def main():
    if OUTCOMES.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTCOMES}")
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    if len(candidates) != 60 or set(REMOVE) - set(range(1, 61)):
        raise AssertionError("Expected 60 candidates and valid removal indices")
    reviewed = []
    counts = Counter()
    removed_rows = 0
    for index, candidate in enumerate(candidates, 1):
        verdict = "REMOVE_TRACKED" if index in REMOVE else "HOLD"
        evidence = REMOVE.get(index, HOLD_EVIDENCE)
        frames = [int(frame) for frame in candidate["frames"]]
        if verdict == "REMOVE_TRACKED":
            removed_rows += len(frames)
        counts[verdict] += 1
        reviewed.append({
            "review_index": index,
            "video": candidate["video"],
            "class": candidate["class"],
            "track_id": int(candidate["track_id"]),
            "candidate_frames": frames,
            "initial_verdict": "PENDING_VISUAL_REVIEW",
            "root_verdict": verdict,
            "root_remove_tracked_frames": frames if verdict == "REMOVE_TRACKED" else [],
            "root_remove_untracked_rows": [],
            "root_evidence": evidence,
        })
    if removed_rows != 23:
        raise AssertionError(f"Expected 23 exact row removals, got {removed_rows}")
    result = {
        "review_batch": "short_track_noise_review_v213_batch1",
        "selection_source_version": 212,
        "adjudication_source_version": 212,
        "target_label_version": 213,
        "reviewed_tracklet_count": 60,
        "root_verdict_counts": dict(counts),
        "review_method": (
            "Root visually reviewed the five contact pages, inspected focus crops for selected candidates, "
            "and used same-frame overlap plus neighboring-frame context. The pass prioritized 1-5-box tracklets. "
            "Track length/confidence alone was never a deletion rule. Ambiguous edge-truncated or occluded objects "
            "remain HOLD. Mounted riders are not separate pedestrian targets; bicycles remain out of scope. "
            "These are pseudo-label cleanup decisions, not ground truth."
        ),
        "expected_removed_tracked_rows": removed_rows,
        "reviewed_outcomes": reviewed,
    }
    OUTCOMES.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "outcomes": 60, "verdicts": dict(counts), "removed_rows": removed_rows, "path": str(OUTCOMES)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
