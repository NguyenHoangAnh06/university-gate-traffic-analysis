"""Record visual and independent cross-review outcomes for V166."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13" / "gap_redetection_review"
BATCH = ROOT / "short_track_noise_review_v166_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"
NOTES = BATCH / "review_notes.md"


def main():
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    if len(candidates) != 20:
        raise AssertionError(f"Expected 20 candidates, found {len(candidates)}")
    verdicts = {
        1: ("KEEP_REAL_EDGE_CLIPPED_ROAD_USER", "A small real motorcycle/road-user shape is present at the top image edge; the partial box and low confidence are insufficient grounds to call it noise."),
        2: ("KEEP_REAL_MOTORCYCLE", "A real two-wheeler is visible in the first frame; the singleton status reflects track initialization at the clip boundary."),
        3: ("KEEP_REAL_MOTORCYCLE", "The same small moving motorcycle is visible in both adjacent frames."),
        4: ("KEEP_REAL_DISTANT_PERSON", "A distant pedestrian/rider is present in the traffic scene; small scale limits box precision."),
        5: ("KEEP_REAL_EDGE_CLIPPED_ROAD_USER", "A real small road user is visible at the right edge; retain despite the partial singleton box."),
        6: ("KEEP_REAL_ROAD_USER_CLASS_UNCERTAIN", "The box covers a real road user near person ID18240; motorcycle-versus-person class is uncertain, but the detection is not background noise."),
        7: ("KEEP_REAL_PERSON", "A person is visible in both adjacent frames; the short track is not a fixed-background artifact."),
        8: ("KEEP_REAL_PERSON", "A pedestrian is visible among the group at this location."),
        9: ("KEEP_REAL_PARTIALLY_OCCLUDED_MOTORCYCLE", "A real motorcycle/rider is partly occluded near the tree and gate; retain the object box."),
        10: ("KEEP_REAL_CAR", "A small moving car is visible in both adjacent frames."),
        11: ("KEEP_REAL_CAR", "A small car is visible in both adjacent frames; low resolution explains the short track."),
        12: ("KEEP_REAL_PERSON", "A person is visible within the crowd/umbrella area in both adjacent frames."),
        13: ("CLEAR_FALSE_PERSON_ON_CAR", "Person ID39258 at frame 1347 nearly duplicates moving car ID1496 and has no independent human silhouette; an independent reviewer confirms the box is a one-frame false positive. A separate nearby person ID38328 is real."),
        14: ("KEEP_REAL_PERSON_LOW_CONFIDENCE", "The person moves across three adjacent frames; low confidence is not evidence of a false positive."),
        15: ("KEEP_REAL_PERSON_ID_FRAGMENT", "The box covers a real foreground road user on a motorcycle. Adjacent frames continue the person under another ID; overlap with white sedan ID116 is due to depth, not a person-on-car artifact."),
        16: ("KEEP_REAL_ROAD_USER_CLASS_UNCERTAIN", "A real bicycle/two-wheeler or rider is present at the left edge over adjacent frames; class and extent are uncertain, so retain."),
        17: ("KEEP_REAL_ROAD_USER_CLASS_UNCERTAIN", "The box covers a real person/road user near a motorcycle at night; bicycle class is uncertain, but the object is not empty background."),
        18: ("KEEP_REAL_VEHICLE_CLASS_UNCERTAIN", "A large vehicle-like object is visible partly behind the tree/roof; truck-versus-car class is uncertain, not a confirmed false detection."),
        19: ("CLEAR_DUPLICATE_WRONG_CLASS", "Truck ID190 at frame 1475 is a one-frame duplicate of car ID8: their boxes are nearly identical and there is no second vehicle. Independent cross-review confirms this."),
        20: ("KEEP_REAL_BUS", "Bus ID87 is a real distant bus under the overpass, separate from foreground car ID5372, which moves rightward. Their slight box overlap is due to depth/occlusion; independent review confirms the bus."),
    }
    by_index = {x["review_index"]: x for x in candidates}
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
        "batch": "short_track_noise_review_v166_batch1", "source_version": 165,
        "reviewed_tracks": len(reviewed),
        "clear_false_positive_tracks": sum(x["verdict"].startswith("CLEAR_") for x in reviewed),
        "reviewed": reviewed,
        "cross_review": [
            {"video": "huce_003", "track_id": 39258, "reviewer": "independent agent", "verdict": "one-frame false person box on moving car ID1496", "confidence": 0.96},
            {"video": "huce_001", "track_id": 6144, "reviewer": "independent agent", "verdict": "real foreground rider/person ID fragment; retain", "confidence": 0.95},
            {"video": "hust_003", "track_id": 190, "reviewer": "independent agent", "verdict": "duplicate of car ID8; remove only the truck row", "confidence": 0.99},
            {"video": "ptit_002", "track_id": 87, "reviewer": "independent agent", "verdict": "real bus separate from moving car ID5372; retain", "confidence": 0.94},
        ],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    notes = """# V166 short-track visual review

Reviewed all 20 newly ranked tracklets from V165. Source frames, enlarged crops, and adjacent detections were inspected. Four ambiguous/important cases received independent cross-review.

## Confirmed noise to remove

- HUCE003 person ID39258, frame 1347: a one-frame person box overlaps moving car ID1496 and has no separate human silhouette. Independent review confirms a false positive. Keep car ID1496 and nearby real person ID38328.
- HUST003 truck ID190, frame 1475: its box is nearly identical to car ID8 on the same frame. Independent review confirms this is a duplicate class switch, not a second vehicle. Keep car ID8.

## Keep

- Keep the other 18 tracklets. They show real road users/vehicles, edge-clipped or partially occluded objects, or class/ID uncertainty without enough evidence for deletion.
- HUCE001 person ID6144 is a real foreground person/rider whose adjacent observations continue under a different ID; apparent overlap with sedan ID116 is a depth effect.
- PTIT002 bus ID87 is a real distant bus under the overpass, separate from car ID5372 moving in the foreground.
- HUST003 motorcycle ID7705 is a real road user with class uncertainty; do not remove it as background noise.

This is another risk-ranked sample, not an exhaustive manual clearance of all short tracks. The short-track inventory still contains thousands of candidates and needs further batches.
"""
    NOTES.write_text(notes, encoding="utf-8")
    print(json.dumps({"reviewed": 20, "confirmed_false_positive_tracks": 2,
                      "outcomes": str(OUTCOMES), "notes": str(NOTES)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
