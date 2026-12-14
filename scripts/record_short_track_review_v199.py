"""Record V199 visual review decisions without changing labels."""

import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
BATCH = GAP / "short_track_noise_review_v199_batch1"
SOURCE = ROOT / "botsort_by_class_60_repaired_v198"

VOTES = {
    1: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    2: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    3: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    4: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_error": "KEEP"},
    5: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    6: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    7: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    8: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    9: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    10: {"cross_class": "KEEP", "fixed_background": "HOLD", "repeat_error": "KEEP"},
    11: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "HOLD"},
    12: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_error": "HOLD"},
    13: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_error": "HOLD"},
    14: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_error": "HOLD"},
    15: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_error": "HOLD"},
    16: {"cross_class": "HOLD", "fixed_background": "KEEP", "repeat_error": "HOLD"},
    17: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    18: {"cross_class": "KEEP", "fixed_background": "KEEP", "repeat_error": "KEEP"},
    19: {"cross_class": "HOLD", "fixed_background": "HOLD", "repeat_error": "HOLD"},
    20: {"cross_class": "KEEP", "fixed_background": "HOLD", "repeat_error": "KEEP"},
}

ROOT_ADJUDICATIONS = {
    12: (
        "HOLD after inspecting every frame f2134-f2157: both boxes cover real car pixels in active traffic, "
        "but the 19-frame gap and nearby moving car IDs do not prove the detections are the same vehicle. "
        "No deletion or identity merge is justified."
    ),
    15: (
        "KEEP after inspecting the exact box crop: it contains a distinct white/gray vehicle grille behind "
        "the pedestrian; the box is not on the person's arm."
    ),
}

HOLD_REASONS = {
    4: "HOLD: the road user is heavily washed out and the exact object/class remains unclear.",
    13: "HOLD: a bright vehicle-like shape is partly hidden by trees at night; it is not a confirmed fixed-background pattern.",
    14: "HOLD: the single car box is clipped by the right image edge.",
    16: "HOLD: the bicycle-class boxes are near a person, bikes, and a fixed roadside fixture; the exact object is unclear.",
    19: "HOLD: overexposure and glare prevent reliable class/object identification.",
}


def final_verdict(index):
    votes = list(VOTES[index].values())
    if index in ROOT_ADJUDICATIONS:
        return "HOLD" if index == 12 else "KEEP"
    if votes.count("KEEP") >= 2:
        return "KEEP"
    return "HOLD"


def main():
    source_integrity = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if source_integrity.get("status") != "passed" or source_integrity.get("version") != 198:
        raise AssertionError("V198 source integrity must pass")

    path = BATCH / "review_candidates.json"
    candidates = json.loads(path.read_text(encoding="utf-8"))
    by_index = {int(row["review_index"]): row for row in candidates}
    if len(by_index) != 20 or set(by_index) != set(range(1, 21)):
        raise AssertionError("V199 must have exactly 20 unique candidates")

    outcomes = []
    for index, row in sorted(by_index.items()):
        decision = final_verdict(index)
        reason = ROOT_ADJUDICATIONS.get(index) or HOLD_REASONS.get(
            index, "KEEP: source frames show a plausible person, bicycle, motorcycle, or vehicle in active traffic/parking."
        )
        row["verdict"] = decision
        row["reviewer_votes"] = VOTES[index]
        row["evidence"] = reason
        outcomes.append({
            "review_index": index,
            "video": row["video"],
            "class": row["class"],
            "track_id": row["track_id"],
            "frames": row["frames"],
            "verdict": decision,
            "reviewer_votes": VOTES[index],
            "evidence": reason,
        })

    deletes = [row for row in outcomes if row["verdict"] == "DELETE"]
    if deletes:
        raise AssertionError("V199 was adjudicated as a read-only review; unexpected deletion verdict")

    path.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
    result = {
        "review_batch": BATCH.name,
        "source_label_version": 198,
        "target_label_version": 198,
        "reviewed_tracks": len(outcomes),
        "removed_rows": 0,
        "verdict_counts": {
            "KEEP": sum(row["verdict"] == "KEEP" for row in outcomes),
            "HOLD": sum(row["verdict"] == "HOLD" for row in outcomes),
            "DELETE": 0,
        },
        "reviewer_votes": "Three independent read-only passes; disputed or ambiguous objects were preserved.",
        "root_adjudications": ROOT_ADJUDICATIONS,
        "reviewed_outcomes": outcomes,
        "notes": [
            "PTIT001 car ID7484 was examined across every frame f2134-f2157; the two detections are 19 frames apart and both lie over real traffic cars, but the same-object link is unproven. Keep the detections and hold the identity question.",
            "HUCE003 car ID1328 exact crop contains a real vehicle grille behind a pedestrian, so it is retained despite being a singleton.",
            "No candidate in this batch had deletion-safe consensus after temporal review.",
            "No label rows or IDs were changed in this batch.",
        ],
    }
    (BATCH / "review_outcomes.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (GAP / "sparse_noise_decision_v199.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (BATCH / "review_notes.md").write_text(
        "# V199 sparse-track review\n\n"
        "Three independent visual reviews covered 20 new 1-5-box tracks. No candidate met the deletion-safe threshold. "
        "The PTIT001 car ID7484 gap (f2136 to f2155) was checked across f2134-f2157: nearby vehicles move through the same ROI, "
        "both detections cover real car pixels, but the evidence does not establish that one car was reacquired after occlusion. "
        "HUCE003 car ID1328 is a singleton whose exact box contains a vehicle grille behind a pedestrian. Both tracks were preserved; "
        "the uncertain PTIT001 identity is held for later review. No labels changed.\n",
        encoding="utf-8",
    )
    print(json.dumps(result["verdict_counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
