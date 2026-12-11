"""Record visual and independent cross-review outcomes for the V168 batch."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13" / "gap_redetection_review"
BATCH = ROOT / "short_track_noise_review_v168_batch1"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"
NOTES = BATCH / "review_notes.md"


def main():
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    if len(candidates) != 20:
        raise AssertionError(f"Expected 20 candidates, found {len(candidates)}")
    verdicts = {
        1: ("KEEP_REAL_MOTORCYCLE", "A real motorcycle is visible at frame 983; nearby frames 981–985 show the object continuing even though this ID appears once."),
        2: ("KEEP_REAL_PERSON_ID_FRAGMENT", "A real pedestrian is visible among the crowd in both frames; adjacent detections support a short ID fragment."),
        3: ("KEEP_REAL_ROAD_USER_CLASS_UNCERTAIN", "A real two-wheeler/rider is visible in the surrounding frames; motorcycle-versus-person detections fluctuate, so retain the object."),
        4: ("KEEP_REAL_ROAD_USER_CLASS_UNCERTAIN", "A small road user appears at this location across nearby frames amid overlapping person/vehicle detections."),
        5: ("KEEP_REAL_PERSON_RIDER", "A real person/rider is visible; the person and motorcycle detections cover different parts of the same road user."),
        6: ("KEEP_REAL_PERSON_BEHIND_GATE", "A person is visible behind the tree/gate bars; overlap with nearby tracks is insufficient to call it a duplicate."),
        7: ("KEEP_REAL_MOTORCYCLE", "The same motorcycle continues through nearby frames 678–681; the two-box track is not noise."),
        8: ("HOLD_TRUNK_EDGE_AMBIGUOUS", "The singleton sits at the tree-trunk edge and has repeated nearby detections, but the enlarged crop also shows a distinct vehicle/rider-like glint. Independent reviewers disagree; retain pending clearer evidence."),
        9: ("KEEP_REAL_PERSON", "A small pedestrian is visible among traffic in both frames; nearby person detections support the object."),
        10: ("CLEAR_FIXED_BACKGROUND_CAR_FALSE_POSITIVE", "The 2-box car track ID1748 sits on a nearly pixel-fixed bright background patch; matching car hypotheses recur at the same patch in adjacent frames while nearby people/motorcycles move. Independent review confirms a fixed-background false positive."),
        11: ("HOLD_DENSE_TRAFFIC_OVERLAP", "The 10×11 px singleton is in a dense overlap region. Independent review could not distinguish a separate tiny car from a fragmented/duplicate hypothesis; retain."),
        12: ("KEEP_REAL_PERSON", "Person-shaped detections move across nearby frames while car ID500 shifts the other way; the person is not the fixed storefront poster."),
        13: ("KEEP_REAL_MOTORCYCLE_CLASS_UNCERTAIN", "Motorcycle-shaped detections recur around the same location in adjacent frames; overlap with broad car ID1514 is due to occlusion, not a confirmed false positive."),
        14: ("KEEP_REAL_PERSON_ID_FRAGMENT", "Nearby person detections and motorcycle ID17221 support a real person/rider at frame 1581."),
        15: ("KEEP_REAL_MOTORCYCLE_RIDER", "A real foreground motorcycle/rider is visible in both frames; nearby person tracks explain the ID/class fragment."),
        16: ("REMAP_TO_CONTINUOUS_MOTORCYCLE", "Bicycle ID1313 at frame 2709 fills a one-frame gap in motorcycle ID83293: boxes align smoothly at frames 2708 and 2710 and no separate bicycle is visible. Preserve the detection, correct class to motorcycle and ID to 83293."),
        17: ("KEEP_REAL_BICYCLE_ID_UNCERTAIN", "Bicycles are visibly present; nearby overlapping track ID1949 makes ID continuity uncertain, not a safe deletion."),
        18: ("KEEP_REAL_VEHICLE_CLASS_UNCERTAIN", "A real large vehicle is partly clipped at the image edge; car/truck detections change class/ID around it, so retain."),
        19: ("CLEAR_WRONG_CLASS_DUPLICATE", "Truck ID82 at frame 665 nearly exactly duplicates car ID590 (IoU 0.996) on the same white passenger vehicle; a different larger vehicle is below it. Independent review confirms a duplicate."),
        20: ("KEEP_REAL_VEHICLE_ID_CLASS_FRAGMENT", "Bus ID93 covers a real white vehicle; nearby detections transition through car/bus classes and IDs. Keep the object box and flag continuity rather than delete."),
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
        "batch": "short_track_noise_review_v168_batch1", "source_version": 167,
        "reviewed_tracks": len(reviewed),
        "clear_false_positive_tracks": sum(x["verdict"].startswith("CLEAR_") for x in reviewed),
        "reviewed": reviewed,
        "cross_review": [
            {"video": "hust_001", "track_id": 22897, "reviewer": "independent reviewers", "verdict": "conflicting: possible tree-edge FP vs occluded rider/vehicle; hold", "confidence": "uncertain"},
            {"video": "neu_001", "track_id": 1748, "reviewer": "two independent reviewers", "verdict": "fixed-background car false positive; adjacent same-patch car hypotheses also reviewed", "confidence": 0.9},
            {"video": "ptit_001", "track_id": 1340, "reviewer": "independent reviewer", "verdict": "uncertain tiny overlap; retain", "confidence": "uncertain"},
            {"video": "vutm_001", "track_id": 1313, "reviewer": "independent reviewer", "verdict": "same object as motorcycle ID83293; remap class/ID rather than delete", "confidence": 0.96},
            {"video": "neu_002", "track_id": 82, "reviewer": "independent reviewer", "verdict": "wrong-class duplicate of car ID590", "confidence": 0.996},
        ],
        "held_uncertain": [
            {"video": "hust_001", "track_id": 22897, "reason": "Tree-edge/background versus occluded road user not resolved."},
            {"video": "neu_001", "track_id": 1748, "reason": "The cross-reviewed fixed-patch cluster includes the isolated frame-705 box; displaced detections in frames 696–704 are not included."},
            {"video": "ptit_001", "track_id": 1340, "reason": "Dense overlap; no confident duplicate or separate-object evidence."},
        ],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    notes = """# V168 short-track visual review

Reviewed all 20 new risk-ranked tracklets from V167 using source frames, enlarged crops, and nearby detections. Ambiguous/high-impact cases received independent cross-review. Only clear fixed-background/duplicate rows are removed; a true road-user class/ID switch is corrected instead of discarded.

## Confirmed noise to remove

- NEU001 car ID1748, frames 675–676: a nearly pixel-fixed bright background patch produces a short car track while nearby people/motorcycles move. Independent review confirms this is not a stopped vehicle. Remove the exact matching car rows in frames 672–687 where their boxes overlap the reviewed patch, plus the independently cross-reviewed same-patch box at frame 705 (14 boxes total, including ID1748 and untracked detections). Nearby moving person/motorcycle boxes are retained. Displaced detections in frames 696–704 and moving boxes in frames 691–692 are not included.
- NEU002 truck ID82, frame 665: the box is an exact wrong-class duplicate of car ID590 on the same white vehicle (IoU 0.996). Remove only the truck row.

## Correct a real class/ID switch

- VUTM001 bicycle ID1313, frame 2709: the box follows motorcycle ID83293 at frames 2708 and 2710 with smooth position/size. Preserve this true observation and remap its class/ID to motorcycle ID83293; retain `raw_label=bicycle` as provenance and remove the stale out-of-scope marker.

## Keep or hold

- Keep the other 17 tracklets. They show real pedestrians/vehicles, edge or occlusion fragments, or class/ID uncertainty without enough evidence for deletion.
- HUST001 motorcycle ID22897 at frame 1555 is held: one review suspected a tree-trunk false positive, while another found a possible occluded road-user fragment at the trunk edge.
- PTIT001 car ID1340 at frame 341 is held due to a tiny box in dense traffic overlap.

The batch is a risk-ranked sample, not an exhaustive manual clearance of all 1–5-box tracks.
"""
    NOTES.write_text(notes, encoding="utf-8")
    print(json.dumps({"reviewed": 20, "confirmed_false_positive_tracks": 2,
                      "class_id_remaps": 1, "outcomes": str(OUTCOMES),
                      "notes": str(NOTES)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
