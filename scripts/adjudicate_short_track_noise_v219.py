"""Record conservative visual adjudication for V219's sparse-track batch."""
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BATCH = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "short_track_noise_review_v219_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"

REMOVE = {
    3: (800, "Across f170-f173, the car box is on the same fixed horizontal gate fascia/metal arch, not a vehicle. Neighboring source crops show the bars and posts remain stationary; the same ROI produced a separate false car track in this and prior passes. Remove these four static-background rows."),
    13: (50893, "At f1579, this tracked motorcycle box is a duplicate sub-box of the same-frame motorcycle proposal on the same parked scooter; 93% of the tracked box is inside the untracked motorcycle box. Remove the tracked singleton and retain the other hypothesis."),
    15: (3781, "Across f265-f266, motorcycle ID3781 is a sub-box on the same moving motorcycle already covered by continuing motorcycle ID3661 (95% candidate containment in both frames). Remove these two duplicate rows."),
    19: (53215, "At f1223, this motorcycle box is almost entirely contained in the same-frame untracked motorcycle box on the same vehicle (96% containment); the candidate is a duplicate sub-box. Remove the tracked singleton."),
    26: (57744, "At f1565, this person box is fully contained in person ID52536 at the same location and also overlaps the motorcycle hypothesis beneath the rider. It is a duplicate rider/person box, so remove this singleton."),
    34: (133476, "At f2570, the person box covers the mounted rider on motorcycle ID79561 in moving traffic; their boxes overlap at the rider's upper body. Under the project convention, remove this rider-as-person singleton."),
    44: (48145, "At f1249, the motorcycle box nearly exactly overlaps continuing car ID2402 (IoU about 0.89) on the same visible car. Remove this wrong-class duplicate singleton."),
    51: (4376, "Across f1055-f1058, the car box remains on the same fixed gate fascia/metal arch as V219 car ID800 and V218 car ID5606. The source crops show no vehicle in this region; remove these four recurring static-background false positives."),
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
        "review_batch": "short_track_noise_review_v219_batch1",
        "selection_source_version": 218,
        "adjudication_source_version": 218,
        "target_label_version": 219,
        "reviewed_tracklet_count": 60,
        "root_verdict_counts": dict(counts),
        "review_method": (
            "Root visually reviewed all five contact pages, inspected selected focus sheets and source-context frames, and checked same-frame overlaps. "
            "This pass prioritizes 1-5-box tracklets across all 13 videos. Track length or confidence alone was never a deletion rule. "
            "Ambiguous edge/occlusion and pedestrian-on-structure cases remain HOLD. Mounted riders are not separate pedestrians; bicycles remain out of scope. "
            "Exact-row repairs are pseudo-label cleanup, not ground truth."
        ),
        "expected_removed_tracked_rows": removed_rows,
        "reviewed_outcomes": reviewed,
    }
    OUTCOMES.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "written", "outcomes": 60, "verdicts": dict(counts), "removed_rows": removed_rows, "path": str(OUTCOMES)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
