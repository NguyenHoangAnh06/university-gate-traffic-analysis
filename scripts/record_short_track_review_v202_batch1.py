"""Persist independent review and root adjudication for V202 sparse tracks."""

import json
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
GAP = PROJECT / "review" / "tracker_all13" / "gap_redetection_review"
BATCH = GAP / "short_track_noise_review_v202_batch1"
REVIEWERS = ("cross_video_fixed_patterns", "hust001_fixed_roi_audit", "v200_sparse_track_review")
BALLOTS = {
    "cross_video_fixed_patterns": ["H","D","D","D","H","D","K","D","H","H","D","D","D","H","K","K","H","D","D","D"],
    "hust001_fixed_roi_audit": ["K","K","H","K","H","H","K","K","H","H","K","K","H","H","K","K","K","H","K","K"],
    "v200_sparse_track_review": ["K","D","K","D","H","D","K","H","K","K","K","K","D","H","K","H","K","D","H","K"],
}
FINAL = ["H","D","H","D","H","D","K","H","H","H","H","D","D","H","K","K","K","D","H","H"]

EVIDENCE = {
    1: "One-frame person beside a motorcycle; standing pedestrian versus rider is unresolved, preserve as HOLD.",
    2: "Person upper-body box duplicates the same scooter rider already covered by a longer person track; rider is not a separate pedestrian.",
    3: "Tiny roadside silhouette has competing evidence for a real moving pedestrian and a static post; do not delete without stronger evidence.",
    4: "Person box is a rider on a scooter and duplicates a larger same-person box; no separate pedestrian.",
    5: "Small figure near parked bikes; possible person/rider, unresolved.",
    6: "Small motorcycle box is fully contained by the continuing motorcycle ID38725; remove the duplicate short box.",
    7: "Clipped motorcycle has same-place detections before and after under different IDs; retain as a real vehicle.",
    8: "A real parked motorcycle is present, but its small box overlaps a longer motorcycle and is poorly localized; HOLD rather than delete.",
    9: "Tiny motorcycle proposal moves with traffic across neighboring frames; preserve as HOLD due size/class uncertainty.",
    10: "Low-light traffic object is plausible; blur prevents confident box/class review, preserve as HOLD.",
    11: "Very small car hypothesis cannot be distinguished safely from people/two-wheelers; preserve as HOLD.",
    12: "Short car box isolates the rear wheel/right portion of white car ID2078; remove partial duplicate and keep the full-car track.",
    13: "Car-class box is nearly identical to motorcycle ID29707 in both frames (IoU 0.977/0.987); remove wrong-class duplicate only.",
    14: "Tiny distant car may be real; keep pending clearer evidence.",
    15: "Visible passenger car in traffic; preserve.",
    16: "Real bicycle near the edge; mark out of scope per taxonomy and retain as evidence, not noise.",
    17: "Bicycle is plausible and not safely separable from the nearby road user; preserve.",
    18: "Bicycle-class rows duplicate same-frame untracked motorcycle boxes at IoU 0.875–0.924; remove duplicate class hypothesis only.",
    19: "Bicycle/person/rider overlap is ambiguous; preserve pending class/instance review.",
    20: "Two-wheeler is real-looking but class/identity against a nearby motorcycle is uncertain; preserve as HOLD.",
}

def main():
    path = BATCH / "review_candidates.json"
    candidates = json.loads(path.read_text(encoding="utf-8"))
    by_index = {int(r["review_index"]): r for r in candidates}
    if len(by_index) != 20 or set(by_index) != set(range(1, 21)):
        raise AssertionError("V202 must contain 20 candidates")
    decode = {"K": "KEEP", "H": "HOLD", "D": "DELETE"}
    if any(len(x) != 20 for x in (*BALLOTS.values(), FINAL)):
        raise AssertionError("V202 vote length mismatch")

    outcomes = []
    for index in range(1, 21):
        row = by_index[index]
        votes = {name: decode[BALLOTS[name][index - 1]] for name in REVIEWERS}
        verdict = decode[FINAL[index - 1]]
        row.update({"verdict": verdict, "reviewer_votes": votes, "evidence": EVIDENCE[index]})
        outcomes.append({"review_index": index, "video": row["video"], "class": row["class"],
                         "track_id": row["track_id"], "frames": row["frames"],
                         "verdict": verdict, "reviewer_votes": votes, "evidence": EVIDENCE[index]})
    counts = Counter(r["verdict"] for r in outcomes)
    if counts != Counter({"KEEP": 4, "HOLD": 10, "DELETE": 6}):
        raise AssertionError(f"Unexpected V202 adjudication: {counts}")
    path.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")

    result = {
        "review_batch": BATCH.name,
        "source_label_version": 199,
        "target_label_version": 199,
        "labels_changed_by_review_batch": False,
        "reviewed_tracks": 20,
        "verdict_counts": {key: counts.get(key, 0) for key in ("KEEP", "HOLD", "DELETE")},
        "reviewers": list(REVIEWERS),
        "reviewed_outcomes": outcomes,
        "root_adjudications": {
            "2": "Delete rider/person duplicate; the person is not a separate walking target.",
            "3": "HOLD because a real pedestrian and a fixed post both remain plausible in the source context.",
            "4": "Delete the nested rider/person duplicate.",
            "6": "Delete the contained duplicate motorcycle hypothesis; preserve motorcycle ID38725.",
            "8": "HOLD: actual parked motorcycle, but this short box has poor localization and could duplicate the longer motorcycle.",
            "11": "HOLD because the 6x7 pixel hypothesis is too small to establish either a car or a safe false positive.",
            "12": "Delete only the partial wheel box; the full white car ID2078 is retained in all three frames.",
            "13": "Delete wrong-class car rows; the same object is already labeled motorcycle ID29707 with near-identical boxes.",
            "16": "KEEP/OOS: source crop does not prove bicycle; don't delete solely on the shadow hypothesis.",
            "17": "KEEP/OOS: preserve a plausible road user; a second motorcycle hypothesis exactly overlaps the box.",
            "18": "Delete the bicycle duplicate; preserve the same-object untracked motorcycle rows.",
            "19": "HOLD: bicycle versus rider/person remains disputed.",
            "20": "HOLD: possible bicycle/motorcycle duplicate versus real bicycle remains disputed.",
        },
        "notes": [
            "This batch was rendered from V199; V201/V202 candidate edits in the label tree are separate and do not change the recorded source.",
            "Root only marked DELETE where same-object overlap/containment or rider policy provides direct evidence; all small, clipped or class-ambiguous cases remain held.",
        ],
    }
    (BATCH / "review_outcomes.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (GAP / "sparse_noise_decision_v202.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (BATCH / "review_notes.md").write_text(
        "# V202 sparse-track review\n\nThree independent passes reviewed 20 1–5-box tracks. Root adjudication: "
        "4 KEEP, 10 HOLD, 6 DELETE. Deletes are limited to rider/person or same-object duplicates, including the partial wheel box on a car that remains covered by a longer full-car track. "
        "Ambiguous small, clipped, blurred and occluded targets remain held. See `review_outcomes.json`.\n",
        encoding="utf-8",
    )
    print(json.dumps(result["verdict_counts"], ensure_ascii=False))

if __name__ == "__main__":
    main()
