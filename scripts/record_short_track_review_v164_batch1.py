"""Record manual and independent cross-review decisions for V164 short tracks."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13" / "gap_redetection_review"
BATCH = ROOT / "short_track_noise_review_v164_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"
NOTES = BATCH / "review_notes.md"


def main():
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    if len(candidates) != 20:
        raise AssertionError(f"Expected 20 candidates, found {len(candidates)}")
    verdicts = {
        1: ("KEEP_REAL_PERSON", "A distant person/rider is visible on the roadway."),
        2: ("KEEP_REAL_PERSON", "A person is visible among moving traffic; small scale limits box precision."),
        3: ("KEEP_REAL_PERSON", "A standing person is visible near the gate/storefront in both frames."),
        4: ("KEEP_REAL_MOTORCYCLE", "The box falls on a real motorcyclist in dense traffic."),
        5: ("KEEP_UNCERTAIN_REAL_ROAD_USER", "A small road user is present near the bus front; the box/class is uncertain, so it is not deleted."),
        6: ("KEEP_REAL_MOTORCYCLE", "A motorcycle is visible in the marked traffic lane."),
        7: ("KEEP_REAL_PERSON", "A person is visible beside the tree and gate; partial occlusion explains the fragment."),
        8: ("KEEP_PROBABLE_MOTORCYCLE", "A two-wheeler is visible in the traffic stream in both adjacent frames."),
        9: ("KEEP_UNCERTAIN_SMALL_MOTORCYCLE", "A tiny two-wheeler-like object persists for three adjacent frames; insufficient evidence for removal."),
        10: ("KEEP_REAL_OBJECT_CLASS_ID_FRAGMENT", "The object moves out of frame across adjacent samples, following motorcycle ID9757 before a one-frame car-class switch; keep the object box and flag class/ID continuity."),
        11: ("CLEAR_DUPLICATE_FALSE_POSITIVE", "Car ID3200 is a one-frame partial/nested box inside the same moving car tracked continuously by ID3062; independent review confirms no second car."),
        12: ("KEEP_REAL_PERSON", "A person is visible among scooters near the stairs."),
        13: ("CLEAR_FALSE_POSITIVE_ON_CAR", "Person ID24828 follows the white SUV boundary at frame 883, overlaps car ID1016, and has no human silhouette; independent review confirms a detector false positive. Person ID21786 to the right is real and retained."),
        14: ("KEEP_REAL_PERSON_ID_FRAGMENT", "A real person moves across the left edge; adjacent frames show continuation under person ID4596."),
        15: ("KEEP_REAL_OCCLUDED_PERSON", "A real person moves behind the gate bars in nearby frames; independent review separates them from person ID96 below."),
        16: ("KEEP_PROBABLE_BICYCLE_OR_RIDER", "A two-wheeler/person-like object moves through the same location in adjacent frames; retain despite one bicycle-class box."),
        17: ("KEEP_REAL_BICYCLE", "Bicycles are visibly parked at the marked location in both frames."),
        18: ("KEEP_REAL_VEHICLE_CLASS_UNCERTAIN", "A white SUV is clearly present; truck-versus-car class is uncertain, not a false positive."),
        19: ("KEEP_REAL_VEHICLE", "A real vehicle is visible behind the tree and gate."),
        20: ("KEEP_REAL_BUS_EDGE_CLIPPED", "A real bus enters/leaves the right image edge; boxes are partial but not noise."),
    }
    by_index = {x["review_index"]: x for x in candidates}
    if set(by_index) != set(verdicts):
        raise AssertionError("Candidate indexes differ from the reviewed batch")

    reviewed = []
    for i, (verdict, evidence) in verdicts.items():
        row = by_index[i]
        row["verdict"] = verdict
        row["evidence"] = evidence
        reviewed.append({
            "review_index": i, "video": row["video"], "track_id": row["track_id"],
            "class": row["class"], "frames": row["frames"], "verdict": verdict,
            "evidence": evidence,
            "review_image": f"focus_tracks/track_{i:02d}_{row['video']}_id{row['track_id']}.jpg",
        })
    CANDIDATES.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
    OUTCOMES.write_text(json.dumps({
        "batch": "short_track_noise_review_v164_batch1", "source_version": 163,
        "reviewed_tracks": len(reviewed),
        "clear_false_positive_tracks": sum(x["verdict"].startswith("CLEAR_") for x in reviewed),
        "reviewed": reviewed,
        "cross_review": [
            {"video": "ptit_002", "track_id": 3200, "reviewer": "independent agent", "verdict": "duplicate of moving car ID3062", "confidence": 0.93},
            {"video": "huce_003", "track_id": 24828, "reviewer": "independent agent", "verdict": "false person box on car ID1016", "confidence": 0.97},
            {"video": "huce_001", "track_id": 5034, "reviewer": "independent agent", "verdict": "real person behind gate, retain", "confidence": 0.90},
        ],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    notes = """# V164 short-track visual review

Reviewed 20 risk-ranked tracklets using source frames, enlarged crops, and nearby detections. Three ambiguous cases received an independent cross-check.

## Remove

- PTIT002 car ID3200, frame 937: a one-frame partial box nested inside the same car tracked continuously as ID3062. Cross-review found no second car. Remove only ID3200; retain ID3062.
- HUCE003 person ID24828, frame 883: the box follows the white SUV boundary and overlaps car ID1016; no independent person silhouette is visible. Cross-review confirms a false person detection on the car. Retain nearby real person ID21786.

## Keep

- Keep the other 18 tracklets. They show real road users/vehicles, are class-uncertain, or lack enough evidence for a safe deletion.
- HUCE001 person ID5034 at frames 212–213 is a real person moving behind gate bars, separate from person ID96; retain both.
- PTIT001 car ID3902 is a real object moving out of frame after detections under motorcycle ID9757; flag class/ID continuity rather than deleting it.
- NEU002 truck ID40 and VUTM001 bus ID9 are real vehicles with class/edge-box uncertainty.

The batch is a ranked visual sample, not a full manual review of all 1–5-box tracks.
"""
    NOTES.write_text(notes, encoding="utf-8")
    print(json.dumps({"reviewed": 20, "confirmed_false_positives": 2,
                      "outcomes": str(OUTCOMES), "notes": str(NOTES)}, indent=2))


if __name__ == "__main__":
    main()
