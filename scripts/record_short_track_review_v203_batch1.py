"""Persist V203 independent short-track votes and root adjudication."""

import json
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
GAP = PROJECT / "review" / "tracker_all13" / "gap_redetection_review"
BATCH = GAP / "short_track_noise_review_v203_batch1"
REVIEWERS = ("cross_video_fixed_patterns", "hust001_fixed_roi_audit", "v200_sparse_track_review")
BALLOTS = {
    "cross_video_fixed_patterns": ["D","H","H","D","H","H","H","D","K","D","H","D","H","H","D","D","D","K","D","H"],
    "hust001_fixed_roi_audit": ["K","H","K","K","K","K","H","K","K","D","H","D","H","H","H","D","D","K","K","K"],
    "v200_sparse_track_review": ["D","K","K","D","H","H","K","D","K","D","D","K","H","D","H","K","D","H","D","D"],
}
FINAL = ["D","H","K","D","H","H","H","D","K","D","H","D","H","H","H","D","D","K","H","H"]

EVIDENCE = {
    1: "Person box nearly exactly duplicates an untracked motorcycle box (IoU 0.958) and depicts its rider; remove the rider/person hypothesis.",
    2: "Tiny top-edge motorcycle proposal is plausible but class/extent is unclear; preserve as HOLD.",
    3: "A small person moves in the sidewalk/entrance context; there is no convincing fixed-background evidence, so keep.",
    4: "Person box is a rider on the motorcycle and overlaps a motorcycle proposal; rider is not a separate pedestrian.",
    5: "Person/rider role is ambiguous in dense traffic; preserve as HOLD.",
    6: "Real people are visible but this small low-confidence box cannot be separated safely from nearby people/vehicles; HOLD.",
    7: "Real two-wheeler likely, but tiny/occluded and partly overlapping a person box; preserve as HOLD.",
    8: "Short motorcycle box is wholly contained by longer motorcycle ID23065; same parked motorcycle, duplicate box.",
    9: "Small motorcycle is supported by matching nearby-frame detections; keep.",
    10: "One-frame motorcycle box stays on a fixed gatehouse structure across context frames; no independent vehicle shape or motion.",
    11: "7x7-pixel candidate cannot be safely classed as a car or rejected; HOLD.",
    12: "Car-class edge box remains fixed on the gate/edge fixture and is contradicted by a motorcycle class hypothesis; remove only this false car track.",
    13: "Edge-clipped car fragment may be a real vehicle; HOLD.",
    14: "Tiny distant object may be a road vehicle; class/box evidence is insufficient to delete.",
    15: "Small box changes position in traffic; no safe evidence of a fixed false positive, but exact class remains uncertain.",
    16: "Bicycle box follows the shadow/body of a tracked pedestrian; no separate bicycle frame or wheels are visible.",
    17: "Bicycle box nearly exactly duplicates motorcycle ID3091 (IoU 0.972); retain the motorcycle, remove bicycle duplicate.",
    18: "Real bicycle with visible frame/wheels; mark out of scope and retain.",
    19: "Person/rider/bicycle overlap is uncertain; retain as HOLD.",
    20: "Real two-wheeler is plausible but bicycle versus motorcycle identity is disputed; retain as HOLD.",
}

def main():
    path = BATCH / "review_candidates.json"
    candidates = json.loads(path.read_text(encoding="utf-8"))
    by_index = {int(row["review_index"]): row for row in candidates}
    if len(by_index) != 20 or set(by_index) != set(range(1, 21)):
        raise AssertionError("V203 must contain exactly 20 review candidates")
    decode = {"K": "KEEP", "H": "HOLD", "D": "DELETE"}
    if any(len(v) != 20 for v in (*BALLOTS.values(), FINAL)):
        raise AssertionError("V203 vote length mismatch")

    outcomes = []
    for i in range(1, 21):
        row = by_index[i]
        votes = {name: decode[BALLOTS[name][i-1]] for name in REVIEWERS}
        verdict = decode[FINAL[i-1]]
        row.update({"verdict": verdict, "reviewer_votes": votes, "evidence": EVIDENCE[i]})
        outcomes.append({"review_index": i, "video": row["video"], "class": row["class"],
                         "track_id": row["track_id"], "frames": row["frames"],
                         "verdict": verdict, "reviewer_votes": votes, "evidence": EVIDENCE[i]})
    counts = Counter(x["verdict"] for x in outcomes)
    if counts != Counter({"KEEP": 3, "HOLD": 10, "DELETE": 7}):
        raise AssertionError(f"Unexpected V203 verdicts: {counts}")
    path.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")

    result = {
        "review_batch": BATCH.name,
        "source_label_version": 200,
        "target_label_version": 200,
        "labels_changed_by_review_batch": False,
        "reviewed_tracks": 20,
        "verdict_counts": {k: counts.get(k, 0) for k in ("KEEP", "HOLD", "DELETE")},
        "reviewers": list(REVIEWERS),
        "reviewed_outcomes": outcomes,
        "root_adjudications": {
            "1": "DELETE after cross-class IoU 0.958 and visual context identify a rider, not a pedestrian.",
            "2": "HOLD: object is too small at the top edge; no deletion-safe evidence.",
            "4": "DELETE: person box is a motorcycle rider and duplicate class hypothesis.",
            "6": "HOLD: nearby people and vehicles make the low-confidence role unresolved.",
            "7": "HOLD: likely vehicle but too tiny/occluded for a confident box/class decision.",
            "8": "DELETE: candidate box is fully contained by a longer box of the same motorcycle.",
            "10": "DELETE: fixed gatehouse structure confirmed across the context window.",
            "11": "HOLD: 7x7 pixels cannot support a safe car false-positive decision.",
            "12": "DELETE the car-class box only: it stays fixed at the frame edge and class-flips; preserve any supported road-user detection.",
            "15": "HOLD despite one DELETE vote: low-res traffic target moves slightly; no safe basis to call a fixture.",
            "16": "DELETE: box tracks a pedestrian's shadow, not a distinct bicycle.",
            "17": "DELETE bicycle duplicate; retain same-object motorcycle ID3091.",
            "19": "HOLD: bicycle versus rider/other two-wheeler remains unresolved.",
            "20": "HOLD: physical two-wheeler is visible but class/identity conflict remains disputed.",
        },
        "linked_label_repair": "botsort_by_class_60_repaired_v203 (planned)",
        "notes": [
            "V203 was rendered from V200 and excludes 869 previously reviewed video/track IDs.",
            "Only exact sparse candidate rows were eligible for these corrections; ambiguous road users remain present.",
        ],
    }
    (BATCH / "review_outcomes.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (GAP / "sparse_noise_decision_v203.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (BATCH / "review_notes.md").write_text(
        "# V203 sparse-track review\n\nThree independent reviews checked 20 new 1–5-box tracks from V200. "
        "Root adjudication: 3 KEEP, 10 HOLD, 7 DELETE. Deletions are rider/person duplicates, "
        "same-motorcycle duplicate boxes, and confirmed fixed-background/shadow artifacts. "
        "Small, clipped, blurred or class-ambiguous road users remain held. See `review_outcomes.json`.\n",
        encoding="utf-8",
    )
    print(json.dumps(result["verdict_counts"], ensure_ascii=False))

if __name__ == "__main__":
    main()
