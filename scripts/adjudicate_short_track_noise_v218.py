"""Record conservative visual adjudication for V218's sparse-track batch."""
import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
BATCH = PROJECT / "review" / "tracker_all13" / "gap_redetection_review" / "short_track_noise_review_v218_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"

REMOVE = {
    2: (344, "Across f179-f183, this small car box is on the head/upper body of a pedestrian beside the white SUV, not on a separate car. It overlaps the person hypothesis and remains within the SUV scene; remove these five wrong-class rows."),
    4: (4166, "Across f1140 and f1169-f1171, the oversized car box follows the same partially visible white car already covered by continuing car ID2498, but extends across the fixed hedge. No second car appears in the added region. Remove this duplicate/oversized short track."),
    15: (6529, "Across f543-f544, the motorcycle box is a sub-box on the white SUV, not a motorcycle. It is 78% contained by continuing car ID52611 in both frames; remove the two wrong-class duplicate rows."),
    16: (25219, "Across f1709-f1711, the motorcycle box lies on a red-shirt pedestrian standing/walking beside the gate; no motorcycle is inside it. Remove these three wrong-class rows."),
    17: (9697, "At f971, the motorcycle proposal covers the fixed gate/fence post beside the red-shirt pedestrian; no motorcycle lies inside the box in the source context. Remove this singleton false positive."),
    22: (44478, "Across f737-f738, the person box remains on the fixed roadside signboard/support, not on a person. Remove both static-background rows."),
    25: (10434, "At f202, the person box encloses the rider mounted on motorcycle ID6001 in the roadway. Under the project convention, remove this rider-as-person singleton."),
    27: (8346, "Across f375-f376, the person box encloses a mounted rider and is fully contained by the overlapping person box ID1986, with motorcycle ID3067 underneath. Remove these duplicate rider/person rows."),
    35: (111216, "At f2183, the person box covers the upper body of the rider on motorcycle ID62959; the person and motorcycle boxes nearly coincide. Under the project convention, remove this rider-as-person singleton."),
    37: (147936, "At f2945, this tiny person box covers the rider's upper body on motorcycle ID89143 in moving traffic; it is mostly contained within that motorcycle box. Remove this rider-as-person singleton."),
    39: (20502, "At f640, the person box encloses the red-shirt rider seated on a motorcycle, not a separate pedestrian. Remove this rider-as-person singleton."),
    40: (11418, "Across f217-f218, the person box encloses the green-shirt rider seated on parked motorcycle ID19; overlapping person and motorcycle boxes identify the same mounted rider. Remove both rider-as-person rows."),
    45: (16945, "At f414, this motorcycle box is fully contained in the same-frame motorcycle box from continuing ID14533, at the exact same upper-left coordinates. It is a duplicate sub-box on the same motorcycle; remove the singleton."),
    46: (46981, "At f1212, this motorcycle box is fully contained in the same-frame motorcycle box from continuing ID46849, with the same top-left corner and visible vehicle. It is a duplicate sub-box; remove the singleton."),
    55: (5498, "Across f1938-f1944, this car box moves inside continuing bus ID111's box (73-88% of the candidate lies inside it in every observed frame) and follows the same vehicle. It is a car-on-bus duplicate, so remove these five rows."),
    60: (5606, "Across f1683-f1686, the car box stays fixed over the illuminated gate/fence fascia beneath the tree; no car occupies this region. Remove these four static-background false positives."),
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
    if removed_rows != 36:
        raise AssertionError(f"Expected 36 exact row removals, got {removed_rows}")
    result = {
        "review_batch": "short_track_noise_review_v218_batch1",
        "selection_source_version": 217,
        "adjudication_source_version": 217,
        "target_label_version": 218,
        "reviewed_tracklet_count": 60,
        "root_verdict_counts": dict(counts),
        "review_method": (
            "Root visually reviewed all five contact pages, inspected selected focus sheets and source-context frames, and checked same-frame overlaps. "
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
