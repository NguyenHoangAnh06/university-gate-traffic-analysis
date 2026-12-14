"""Record conservative visual adjudication for V216's sparse-track batch."""
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BATCH = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "short_track_noise_review_v216_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"

# Only remove candidates with direct visual evidence of a false, wrong-class,
# or duplicate box. Index-to-ID assertions guard against reviewing a shifted batch.
REMOVE = {
    1: (1064, "Across f1442-f1443, the car box is drawn over a passing bus; at f1463 it remains on the fixed building/barrier after the bus has left. This is a static-background false track, so remove its three rows."),
    7: (2540, "Across f1328-f1330, the car box remains fixed over a wall/window/reflection and no car appears inside it in the source crops. Remove these three static-background false positives."),
    9: (5150, "Across f1721-f1725, the car box covers the upper body of a green-shirt motorcyclist in the underpass; there is no separate car in the box. Remove these five wrong-class rows."),
    10: (3656, "Across f1113-f1117, this tiny car box stays on the same fixed tree/sign patch (about 7.5x6 px), with no moving car present. Remove these five static-background false positives."),
    17: (6235, "At f417, the motorcycle box encloses a walking person in red/dark clothing between actual motorcycles; no motorcycle lies in this box. Remove this wrong-class singleton."),
    30: (45402, "At f1181, the singleton person box is on a fixed narrow doorway/structure and contains no human figure. Remove this static-background false positive."),
    39: (46548, "At f910, the person box overlaps the rider mounted on a motorcycle; under the project convention, mounted riders are not separate pedestrian targets. Remove this rider-as-person singleton."),
    40: (42954, "Across f1127-f1128, the person box stays on fixed wall/rail structure and no person is visible in the region. Remove both static-background rows."),
    46: (14809, "At f399, the motorcycle box encloses a red sign/post beside people, not a motorcycle. Remove this wrong-class singleton."),
    50: (337, "Across f3-f4, the motorcycle box is on a pedestrian walking in the road and overlaps the person hypothesis strongly; no motorcycle is inside it. Remove both wrong-class rows."),
    59: (8, "Across f0-f3, the car box remains over the fixed metal fence/gate and contains no car. Remove these four static-background car false positives."),
    60: (548, "Across f224-f227, the car box is a short wrong-class duplicate over the front of continuing bus ID21; the source shows the green bus and no separate car. Remove these four duplicate car rows."),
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
    if removed_rows != 32:
        raise AssertionError(f"Expected 32 exact row removals, got {removed_rows}")
    result = {
        "review_batch": "short_track_noise_review_v216_batch1",
        "selection_source_version": 215,
        "adjudication_source_version": 215,
        "target_label_version": 216,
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
