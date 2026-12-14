"""Record visual and independent cross-review outcomes for the V170 batch."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13" / "gap_redetection_review"
BATCH = ROOT / "short_track_noise_review_v170_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"
NOTES = BATCH / "review_notes.md"


def main():
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    if len(candidates) != 20:
        raise AssertionError(f"Expected 20 candidates, found {len(candidates)}")
    verdicts = {
        1: ("KEEP_REAL_MOTORCYCLE", "A small motorcycle is visible in flowing traffic; nearby road context supports a real object."),
        2: ("KEEP_REAL_MOTORCYCLE", "A real motorcycle/road user is visible among traffic at the intersection."),
        3: ("KEEP_REAL_PERSON_RIDER", "A human-shaped person/rider is visible beside/overlapping a white vehicle; role/identity is uncertain, not a background artifact."),
        4: ("HOLD_TINY_PERSON_OR_RIDER", "A tiny distant road user appears near another person box; it may be a separate individual or overlap, so retain pending clearer evidence."),
        5: ("HOLD_PERSON_MOTORCYCLE_CLASS_AMBIGUOUS", "At the clip boundary a real road user is present, but person and motorcycle hypotheses overlap at nearly the same location; class/identity is ambiguous."),
        6: ("HOLD_PERSON_ON_VEHICLE_AMBIGUOUS", "The low-resolution night box touches a car windshield/rear area; it could be an occluded person or a vehicle-detail artifact, so do not delete without clearer evidence."),
        7: ("KEEP_REAL_ROAD_USER", "The short motorcycle detection is at the curb/gate beside traffic; nearby context supports a real road user/parked vehicle rather than a fixed sign."),
        8: ("KEEP_REAL_PERSON", "A narrow upright person is visible by the sidewalk/wall in both frames."),
        9: ("KEEP_REAL_DISTANT_PERSON", "A tiny upright road user appears in the roadway; singleton duration alone does not make it noise."),
        10: ("KEEP_REAL_EDGE_CLIPPED_CAR", "The box covers a partially clipped white vehicle at the top roadway edge."),
        11: ("HOLD_TINY_TRAFFIC_CLASS_UNCERTAIN", "A very small box in dense traffic could be a car or rider fragment; there is no fixed-background or duplicate evidence strong enough to remove it."),
        12: ("KEEP_REAL_PERSON", "An upright person is visible beside/behind a scooter in the curbside scene."),
        13: ("KEEP_REAL_PERSON", "The same upright person in a light top is visible in both consecutive frames on the crossing."),
        14: ("KEEP_REAL_OCCLUDED_PERSON", "A pedestrian persists across three frames near the crossing sign, partly occluded by a tree trunk."),
        15: ("KEEP_REAL_PERSON", "A real person is visible beside the wall in both frames."),
        16: ("HOLD_BICYCLE_OR_CLUTTER_UNCERTAIN", "The small box near the guard booth does not resolve whether it is a bicycle or clutter; retain pending a clearer crop."),
        17: ("KEEP_REAL_BICYCLE", "A bicycle is visibly parked beside the building; static position does not make a real bicycle a false positive."),
        18: ("KEEP_REAL_TRUCK_EDGE_CLIPPED", "The box covers the rear of a real truck/van clipped at the right edge."),
        19: ("CLEAR_TRUCK_FALSE_POSITIVE_ON_FIXED_SIGN", "Truck ID202 at frames 1566–1567 is a false detection on the fixed blue information board by the fence. Independent cross-review confirms the sign; near-identical truck hypotheses on the same board at frames 1561, 1563–1565, 1569–1570 are part of the same artifact cluster."),
        20: ("KEEP_REAL_BUS", "The same passenger bus/van is visible across frames 4–7 as the clip begins; the edge crop is real, not noise."),
    }
    by_index = {int(row["review_index"]): row for row in candidates}
    if set(by_index) != set(verdicts):
        raise AssertionError("Candidate indexes differ from the reviewed batch")
    reviewed = []
    for index, (verdict, evidence) in verdicts.items():
        row = by_index[index]
        row["verdict"] = verdict
        row["evidence"] = evidence
        reviewed.append({
            "review_index": index, "video": row["video"], "track_id": row["track_id"],
            "class": row["class"], "frames": row["frames"], "verdict": verdict,
            "evidence": evidence,
            "review_image": f"focus_tracks/track_{index:02d}_{row['video']}_id{row['track_id']}.jpg",
        })
    CANDIDATES.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
    OUTCOMES.write_text(json.dumps({
        "batch": "short_track_noise_review_v170_batch1", "source_version": 169,
        "reviewed_tracks": len(reviewed),
        "clear_false_positive_tracks": sum(x["verdict"].startswith("CLEAR_") for x in reviewed),
        "reviewed": reviewed,
        "cross_review": [
            {"video": "neu_003", "track_id": 202, "reviewer": "independent cross-review", "verdict": "fixed blue information board/sign, not truck; suppress near-identical hypotheses in reviewed frames", "confidence": 0.98},
            {"video": "neu_003", "track_id": 202, "reviewer": "first-pass reviewer", "verdict": "initially thought large roadside vehicle; superseded by sign-specific cross-review", "confidence": "disagreed"},
        ],
        "held_uncertain": [
            {"video": "vutm_002", "track_id": 174, "reason": "Person/motorcycle boxes overlap at clip start; keep."},
            {"video": "neu_001", "track_id": 16218, "reason": "Person box near vehicle window under night glare; keep pending better evidence."},
            {"video": "ptit_001", "track_id": 8834, "reason": "Tiny traffic object; car-versus-rider unresolved."},
            {"video": "ptit_002", "track_id": 47, "reason": "Bicycle versus guard-booth clutter unresolved."},
        ],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    notes = """# V170 short-track visual review

Reviewed 20 new risk-ranked tracklets from V169 using source frames, enlarged crops, and adjacent detections. Ambiguous cases were retained. A first-pass reviewer disagreed with the interpretation of one truck box; an independent cross-review inspected the sign and neighboring frames and resolved it as a fixed-background false positive.

## Confirmed noise to remove

- NEU003 truck ID202, frames 1566–1567: the box covers a fixed blue roadside information board by the fence, not a vehicle. Near-identical truck detections occur on the same sign at frames 1561, 1563–1565, 1569, and 1570. Remove exactly these eight truck rows (including ID202 and untracked hypotheses); retain the pedestrians, motorcycles, fence, and other classes. Do not suppress any wider region.

## Keep or hold

- Keep the other 19 tracklets unless their verdict is explicitly HOLD; every held case remains in the labels pending clearer evidence.
- Hold VUTM002 person ID174 at the clip boundary, NEU001 person ID16218 at night near a car window, PTIT001 car ID8834 in dense traffic, and PTIT002 bicycle ID47 near the guard booth. None is a confirmed false positive.
- Keep real edge-clipped cars/trucks/buses, the parked bicycle, and pedestrians partly occluded by trees or vehicles.

This is a ranked sample, not an exhaustive manual review of all 1–5-box tracks.
"""
    NOTES.write_text(notes, encoding="utf-8")
    print(json.dumps({"reviewed": 20, "confirmed_false_positive_tracks": 1,
                      "reviewed_false_boxes": 8, "outcomes": str(OUTCOMES),
                      "notes": str(NOTES)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
