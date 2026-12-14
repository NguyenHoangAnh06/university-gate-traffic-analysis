"""Record conservative R25 identity decisions on V227 labels."""
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
BATCH = ROOT / "gap_redetection_review" / "internal_gap_visual_review_v227_round25"
SUMMARY = BATCH / "summary.json"
OUT = ROOT / "gap_redetection_review" / "gap_bridge_decision_v228.json"

DECISIONS = {
    1: ("HOLD", "Crowded parked-bike area; nearby motorcycles overlap and there is no unique visual identifier."),
    2: ("HOLD", "Several people and scooters occupy the curb; appearance continuity is not distinctive enough."),
    3: ("HOLD", "Light-clothed pedestrians and riders overlap in traffic; identity across the long gap is unclear."),
    4: ("DIFFERENT", "The old track follows a moving scooter/rider across the road; the alternate follows a red-clothed person at the curb. They coexist in 21 frames."),
    5: ("HOLD", "Several people cross among motorcycles; nearby positions do not establish the same individual."),
    6: ("HOLD", "Night glare and clustered riders obscure whether the endpoint person matches the alternate trajectory."),
    7: ("MERGE_ALTERNATE_INTO_OLD", "Two independent reviews and root full-lifetime/co-occurrence checks identify one person on the same green motorcycle before, through, and after the gap. IDs coexist only at f883-f884 with overlapping boxes on the same seated/leaning person; suppress the alternate duplicate there and remap its other observations to the old ID."),
    8: ("HOLD", "Night glare and multiple people near the sign leave the candidate's visual identity ambiguous."),
    9: ("HOLD", "The boxes lie in a tight row of parked motorcycles; exact bike identity is unresolved."),
    10: ("DIFFERENT", "The old ID and alternate ID follow separate people in the scooter crowd and coexist at 54 frames."),
    11: ("HOLD", "IDs coexist repeatedly around a crowded bottom-right scooter cluster; boxes overlap and may represent adjacent bikes."),
    12: ("HOLD", "The two people overlap or sit at different vertical positions in a crowded, occluded curbside scene."),
    13: ("DIFFERENT", "At f1485 both IDs mark neighboring motorcycles with separate box centers; the alternate continues on the right-hand vehicle."),
    14: ("HOLD", "The IDs overlap during night traffic; a nested box could be a duplicate detection or a nearby motorcycle."),
    15: ("DIFFERENT", "The IDs coexist on adjacent motorcycles across 33 frames and move apart."),
    16: ("DIFFERENT", "Two red motorcycles remain side by side; IDs coexist on separate left/right vehicles for 23 frames."),
    17: ("DIFFERENT", "The old ID is a large foreground motorcycle/rider, while the alternate is a separate midground scooter; they coexist in five frames."),
    18: ("HOLD", "A 9.8-second gap in a wide scene with tree occlusion and multiple similar cars prevents reliable identity confirmation."),
    19: ("DIFFERENT", "Two adjacent pedestrians coexist at f259 and f271 with distinct x positions; the alternate persists while the old ID returns."),
    20: ("HOLD", "At the same time both IDs cover overlapping parts of a crowded parked-bike cluster; one box may include an adjacent motorcycle, so no merge is safe."),
}


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    if len(summary.get("candidates", [])) != 20:
        raise AssertionError("Expected exactly 20 R25 cases")
    reviewed = []
    for index, candidate in enumerate(summary["candidates"], 1):
        verdict, evidence = DECISIONS[index]
        reviewed.append({
            "review_case": f"R25-C{index}",
            "video": candidate["video"],
            "class": candidate["class"],
            "from_track_id": int(candidate["old_id"]),
            "to_track_id": int(candidate["alternate_id"]),
            "decision": verdict,
            "left_frame": int(candidate["left_frame"]),
            "right_frame": int(candidate["right_frame"]),
            "gap_frames": int(candidate["gap_frames"]),
            "bridge_hits": int(candidate["hits"]),
            "evidence": evidence,
        })
    merge = reviewed[6]
    merge.update({
        "remap_from_track_id": 37662,
        "remap_to_track_id": 41676,
        "remapped_observation_count": 121,
        "duplicate_rows_removed": [
            {"frame": 883, "class": "person", "track_id": 37662, "xyxy": [685.0, 385.5, 743.0, 426.5]},
            {"frame": 884, "class": "person", "track_id": 37662, "xyxy": [686.0, 388.0, 742.0, 431.0]},
        ],
        "duplicate_resolution": "Keep the old-ID row at f883-f884; both rows are overlapping detections of the same visible person, and the old-ID boxes better preserve the vertical person extent through this seated/leaning pose.",
    })
    result = {
        "source_version": 227,
        "target_version": 228,
        "review_batch": str(BATCH.relative_to(PROJECT)),
        "review_summary": "Three independent read-only reviewers screened disjoint candidate ranges; root cross-checked full lifetimes and same-frame overlaps for the proposed same-ID cases. One person ID reacquisition was confirmed; all other ambiguous pairs remain HOLD, and simultaneous distinct objects remain DIFFERENT.",
        "reviewed_bridges": reviewed,
        "applied_remaps": [{
            "video": "vutm_001", "class": "person", "from_track_id": 37662,
            "to_track_id": 41676, "remapped_observations": 121,
            "duplicate_frames_suppressed": [883, 884],
        }],
        "no_other_ids_merged": True,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    counts = {}
    for item in reviewed:
        counts[item["decision"]] = counts.get(item["decision"], 0) + 1
    print(json.dumps({"status": "written", "decisions": counts, "path": str(OUT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
