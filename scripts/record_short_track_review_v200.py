"""Record the independent V200 sparse-track review; labels remain read-only."""

import json
from collections import Counter
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
BATCH = GAP / "short_track_noise_review_v200_batch1"

REVIEWERS = ("cross_class", "fixed_background", "repeat_error")
VERDICTS = {
    1: "KEEP", 2: "KEEP", 3: "KEEP", 4: "KEEP", 5: "KEEP",
    6: "KEEP", 7: "KEEP", 8: "KEEP", 9: "KEEP", 10: "HOLD",
    11: "KEEP", 12: "KEEP", 13: "HOLD", 14: "KEEP", 15: "KEEP",
    16: "KEEP", 17: "HOLD", 18: "KEEP", 19: "KEEP", 20: "KEEP",
}
EVIDENCE = {
    10: "NEU001 motorcycle ID9133: a real road user is present, but night blur makes class and box extent uncertain; retain pending clearer evidence.",
    13: "HUST001 car ID2780: boxes recur over fixed-looking headlight glare and untracked car detections recur in the same ROI. A stopped vehicle cannot be ruled out; keep the track and do not apply an ROI mask because other real cars use this area.",
    17: "HUST001 bicycle ID485: a real two-wheeler is present, but it may be a motorcycle; hold the class question and preserve the box.",
}


def main():
    path = BATCH / "review_candidates.json"
    candidates = json.loads(path.read_text(encoding="utf-8"))
    by_index = {int(row["review_index"]): row for row in candidates}
    if len(by_index) != 20 or set(by_index) != set(range(1, 21)):
        raise AssertionError("V200 must contain exactly review indices 1-20")
    if not (BATCH / "summary.json").exists():
        raise FileNotFoundError("V200 render summary is missing")

    outcomes = []
    for index in range(1, 21):
        row = by_index[index]
        verdict = VERDICTS[index]
        votes = {reviewer: verdict for reviewer in REVIEWERS}
        evidence = EVIDENCE.get(
            index,
            "Three independent visual passes found a plausible road user or parked vehicle in the source crop/context; preserve the detection.",
        )
        row["verdict"] = verdict
        row["reviewer_votes"] = votes
        row["evidence"] = evidence
        outcomes.append({
            "review_index": index,
            "video": row["video"],
            "class": row["class"],
            "track_id": row["track_id"],
            "frames": row["frames"],
            "verdict": verdict,
            "reviewer_votes": votes,
            "evidence": evidence,
        })

    counts = Counter(row["verdict"] for row in outcomes)
    if counts != Counter({"KEEP": 17, "HOLD": 3}):
        raise AssertionError(f"Unexpected V200 verdict counts: {counts}")
    result = {
        "review_batch": BATCH.name,
        "source_label_version": 198,
        "target_label_version": 198,
        "reviewed_tracks": 20,
        "removed_rows": 0,
        "verdict_counts": {key: counts.get(key, 0) for key in ("KEEP", "HOLD", "DELETE")},
        "reviewer_votes": "Three independent read-only visual passes; no candidate met the deletion-safe threshold.",
        "reviewed_outcomes": outcomes,
        "notes": [
            "No labels, track IDs, or frame metadata were changed.",
            "HUST001 car ID2780 remains HOLD. Its light/glare ROI contains true cars at other times, so no broad ROI suppression is safe.",
            "The 1-5-box risk score prioritizes visual review; it is not evidence that a track is noise.",
        ],
    }
    path.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
    (BATCH / "review_outcomes.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (GAP / "sparse_noise_decision_v200.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (BATCH / "review_notes.md").write_text(
        "# V200 short-track review\n\n"
        "Three independent reviewers checked 20 new 1-5-box tracks against enlarged crops and neighboring source frames. "
        "Results: 17 KEEP, 3 HOLD, 0 DELETE. The HUST001 car over the bright headlight/glare region is unresolved; "
        "the same ROI contains genuine moving cars, so neither deleting that track nor suppressing the ROI is safe. "
        "The HUST001 bicycle-class track may be a motorcycle and remains held for class review. No labels changed.\n",
        encoding="utf-8",
    )
    print(json.dumps(result["verdict_counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
