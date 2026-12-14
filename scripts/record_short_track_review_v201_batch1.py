"""Persist independent review and root adjudication for V201 short tracks."""

import json
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
GAP = PROJECT / "review" / "tracker_all13" / "gap_redetection_review"
BATCH = GAP / "short_track_noise_review_v201_batch1"
NAMES = ("cross_video_fixed_patterns", "hust001_fixed_roi_audit", "v200_sparse_track_review")

# Reviewer ballots use K=KEEP, H=HOLD, D=DELETE. Root adjudication weighs
# the annotation policy, same-frame duplicates, and temporal source context.
BALLOTS = {
    "cross_video_fixed_patterns": list("KDDDDDHHKKKKKDHDHKKK"),
    "hust001_fixed_roi_audit": list("KKHKKDHDHHKKKKKKDKKK"),
    "v200_sparse_track_review": list("KDDDH DKKK KKKHDKDD KKK".replace(" ", "")),
}
FINAL = list("KDDDHDHHKKKKH D KDDKKK".replace(" ", ""))

EVIDENCE = {
    1: "Tiny but plausible motorcycle in active traffic; preserve.",
    2: "Person box is nested on the scooter rider, not a separate pedestrian; annotation policy excludes a person riding a motorcycle.",
    3: "Person box is the rider paired with a same-position motorcycle detection in adjacent frames; duplicate rider hypothesis.",
    4: "Upper-body person box is nested on a seated motorcycle rider already represented by the motorcycle track.",
    5: "One-frame distant person near the bus; reviewer disagreement and nearby people make deletion unsafe.",
    6: "Fixed gatehouse fascia mark, confirmed by the recurring narrow-ROI sweep; removed with the ROI rule.",
    7: "Tiny left-edge clipped motorcycle may be real; retain pending clearer evidence.",
    8: "Tree-edge motorcycle hypothesis is disputed and may be partly occluded; keep rather than delete.",
    9: "Small edge motorcycle has support in the neighboring frame; keep.",
    10: "Blurred night-traffic motorcycle is plausible; keep.",
    11: "Visible moving car; keep.",
    12: "Real car partly occluded by foliage; keep.",
    13: "Edge-clipped road car is plausible, but box extent/identity remains uncertain; hold.",
    14: "Partial same-frame duplicate of the continuing white car ID2948; retain the longer track and remove this duplicate row.",
    15: "Vehicle silhouette is visible in traffic; preserve.",
    16: "Bicycle-class hypothesis duplicates motorcycle ID10837 at IoU 0.938; bicycle is out of scope under the project taxonomy.",
    17: "Repeated pixel-stationary wall fixture/class flicker confirmed by the ROI audit; remove these rows.",
    18: "Real bicycle, marked out of scope by the project taxonomy; not noise.",
    19: "Real bicycle, marked out of scope by the project taxonomy; not noise.",
    20: "Real bicycle, marked out of scope by the project taxonomy; not noise.",
}

def main():
    candidates_path = BATCH / "review_candidates.json"
    candidates = json.loads(candidates_path.read_text(encoding="utf-8"))
    by_index = {int(row["review_index"]): row for row in candidates}
    if set(by_index) != set(range(1, 21)) or len(candidates) != 20:
        raise AssertionError("V201 must have review indices 1..20")
    if any(len(votes) != 20 for votes in (*BALLOTS.values(), FINAL)):
        raise AssertionError("V201 ballot length mismatch")

    outcomes = []
    for index in range(1, 21):
        row = by_index[index]
        votes = {name: BALLOTS[name][index - 1] for name in NAMES}
        verdict = FINAL[index - 1]
        decode = {"K": "KEEP", "H": "HOLD", "D": "DELETE"}
        votes = {name: decode[value] for name, value in votes.items()}
        verdict = decode[verdict]
        row.update({"verdict": verdict, "reviewer_votes": votes, "evidence": EVIDENCE[index]})
        outcomes.append({
            "review_index": index,
            "video": row["video"],
            "class": row["class"],
            "track_id": row["track_id"],
            "frames": row["frames"],
            "verdict": verdict,
            "reviewer_votes": votes,
            "evidence": EVIDENCE[index],
        })

    counts = Counter(row["verdict"] for row in outcomes)
    expected = Counter({"KEEP": 9, "HOLD": 4, "DELETE": 7})
    if counts != expected:
        raise AssertionError(f"Unexpected V201 adjudication: {counts}")
    candidates_path.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")

    adjudications = {
        "2": "Delete: it is the motorcycle rider's person box; rider is not a separate pedestrian under project rules.",
        "3": "Delete: same-object rider/person hypothesis is supported by motorcycle overlap and adjacent frames; preserve the motorcycle detection.",
        "4": "Delete: the person box is the seated motorcycle rider, already covered by a motorcycle detection.",
        "5": "HOLD: one reviewer called it a rider, two reviewers saw a plausible person; the tiny single frame cannot resolve role safely.",
        "7": "HOLD: edge-clipped two-wheeler is plausible; a keep vote is not enough to validate its exact class/extent.",
        "8": "HOLD: tree-edge object is disputed; preserve the box pending clearer evidence.",
        "13": "HOLD: likely a real car, but the edge truncation leaves extent/identity uncertain.",
        "14": "Delete: the short car box duplicates longer car ID2948 in the same frames; keep ID2948.",
        "16": "Delete: exact cross-class duplicate of motorcycle ID10837 (IoU 0.938); bicycle is outside the current annotation scope.",
        "17": "Delete: fixed wall fixture confirmed by the temporal ROI audit despite one reviewer holding it.",
    }
    result = {
        "review_batch": BATCH.name,
        "source_label_version": 198,
        "target_label_version": 198,
        "reviewed_tracks": 20,
        "labels_changed_by_review_batch": False,
        "verdict_counts": {key: counts.get(key, 0) for key in ("KEEP", "HOLD", "DELETE")},
        "reviewers": list(NAMES),
        "reviewer_votes": "Per-track votes are recorded in reviewed_outcomes; disagreements were resolved conservatively using source context and the annotation taxonomy.",
        "root_adjudications": adjudications,
        "reviewed_outcomes": outcomes,
        "linked_label_repair": "botsort_by_class_60_repaired_v200",
        "notes": [
            "V201 was selected from V198 before the V199/V200 repair; V200 includes only the seven reviewed sparse rows and two independently confirmed fixed-ROI patterns described in its integrity audit.",
            "HUST003 motorcycle ID14839 remains present in V200 because its tree-edge interpretation is unresolved.",
            "Real bicycles are retained as out-of-scope candidates, not deleted as noise.",
        ],
    }
    (BATCH / "review_outcomes.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (BATCH / "review_notes.md").write_text(
        "# V201 sparse-track review\n\n"
        "Three independent passes checked 20 tracks containing 1–5 boxes. Root adjudication: "
        "9 KEEP, 4 HOLD, 7 DELETE. The seven deletes are either rider/person or duplicate class hypotheses, "
        "a partial duplicate of a continuing car, or two confirmed fixed-background artifacts. "
        "Ambiguous clipped or occluded objects remain held. See `review_outcomes.json` for votes and evidence.\n",
        encoding="utf-8",
    )

    decision_path = GAP / "sparse_noise_decision_v200.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    decision["review_record"] = result
    decision_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["verdict_counts"], ensure_ascii=False))

if __name__ == "__main__":
    main()
