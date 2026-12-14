"""Record conservative visual adjudication for V217's sparse-track batch."""
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BATCH = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "short_track_noise_review_v217_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"

REMOVE = {
    10: (2546, "At f1365, this one-frame car box duplicates the same fixed dark car already tracked as car ID2510. The boxes share the same location and overlap; ID2510 is present immediately before and after, with its box expanding over the candidate region. Remove only the duplicate singleton."),
    17: (20887, "At f1827, the motorcycle box is on the lower body of a person in a red shirt standing at the entrance; no motorcycle is inside the box. Remove this wrong-class singleton."),
    21: (2310, "At f57, the person box encloses a seated/mounted motorcycle rider in the dense traffic queue, not a separate pedestrian. Under the project convention, remove this rider-as-person singleton."),
    22: (104514, "At f1701, the person box encloses a rider mounted on a motorcycle moving away in the roadway. Under the project convention, remove this rider-as-person singleton."),
    28: (5238, "At f140, the person box is on the fixed roadside sign/post above the white car; the source frame shows no person in that box. Remove this static-background false positive."),
    30: (26388, "At f1520, the person box covers a fixed tree trunk/branch in front of the parked vehicle; no human figure is present in the box. Remove this static-background singleton."),
    54: (2726, "Across f648-f652, this tiny car box stays on the dark upper body/bag of a walking pedestrian near the building; there is no car in the box. Remove these five wrong-class rows."),
    57: (6092, "Across f1873-f1876, this short car box is a shrinking sub-box on the same moving gray SUV already covered by continuing car ID5132. The candidate is 68-84% contained in ID5132's box and moves with it in all four frames. Remove only the duplicate sub-box rows."),
}

HOLD_EVIDENCE = (
    "Reviewed the contact page, selected focus crops, neighboring source frames, and same-frame overlaps. "
    "Available evidence does not resolve this candidate as a false detection, wrong class, mounted-rider duplicate, "
    "or duplicate of a stable track. Preserve pending clearer review; short track length/confidence alone is not deletion evidence."
)


def main():
    if OUTCOMES.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTCOMES}")
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    if len(candidates) != 60:
        raise AssertionError("Expected exactly 60 candidates")
    reviewed = []
    counts = Counter()
    removed_rows = 0
    for index, candidate in enumerate(candidates, 1):
        frames = [int(frame) for frame in candidate["frames"]]
        if index in REMOVE:
            expected_id, evidence = REMOVE[index]
            if int(candidate["track_id"]) != expected_id:
                raise AssertionError(f"Candidate #{index} ID changed: {candidate['track_id']} != {expected_id}")
            verdict, remove_frames = "REMOVE_TRACKED", frames
        else:
            evidence, remove_frames = HOLD_EVIDENCE, []
            verdict = "HOLD"
        counts[verdict] += 1
        removed_rows += len(remove_frames)
        reviewed.append({
            "review_index": index,
            "video": candidate["video"],
            "class": candidate["class"],
            "track_id": int(candidate["track_id"]),
            "candidate_frames": frames,
            "initial_verdict": "PENDING_VISUAL_REVIEW",
            "root_verdict": verdict,
            "root_remove_tracked_frames": remove_frames,
            "root_remove_untracked_rows": [],
            "root_evidence": evidence,
        })
    if removed_rows != 15:
        raise AssertionError(f"Expected 15 exact row removals, got {removed_rows}")
    result = {
        "review_batch": "short_track_noise_review_v217_batch1",
        "selection_source_version": 216,
        "adjudication_source_version": 216,
        "target_label_version": 217,
        "reviewed_tracklet_count": 60,
        "root_verdict_counts": dict(counts),
        "review_method": (
            "Root visually reviewed all five contact pages, inspected selected focus sheets and context frames, and checked same-frame overlaps. "
            "This pass prioritizes 1-5-box tracklets across all 13 videos. Track length or confidence alone was never a deletion rule. "
            "Ambiguous edge/occlusion cases remain HOLD. Mounted riders are not separate pedestrians; bicycles remain out of scope. "
            "Exact-row repairs are pseudo-label cleanup, not ground truth."
        ),
        "expected_removed_tracked_rows": removed_rows,
        "reviewed_outcomes": reviewed,
    }
    OUTCOMES.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "outcomes": 60, "verdicts": dict(counts), "removed_rows": removed_rows, "path": str(OUTCOMES)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
