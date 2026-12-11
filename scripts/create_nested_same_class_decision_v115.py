"""Create the reviewed V114-to-V115 nested-box repair decision file."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
REPORT = GAP / "nested_same_class_track_pairs_v114.json"
SOURCE = ROOT / "botsort_by_class_60_repaired_v114"
OUTPUT = GAP / "nested_same_class_track_pairs_v114_review_decision.json"


def frames(*ranges):
    return sorted({frame for first, last in ranges for frame in range(first, last + 1)})


def main():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    manual = {
        ("huce_003", 8, 14): (frames((0, 8), (20, 46), (49, 49), (51, 51), (61, 62), (64, 86), (89, 90), (92, 92)), "high_confidence", "ID14 is a tiny persistent patch on the same recurring white SUV; remove only strict full-containment frames."),
        ("huce_003", 1514, 1496): (frames((1354, 1372), (1374, 1384), (1389, 1394), (1398, 1408), (1410, 1419), (1421, 1429), (1432, 1433)), "high_confidence", "ID1496 is a partial detection on the same white SUV tracked by ID1514."),
        ("huce_003", 1514, 1598): (frames((1453, 1473), (1475, 1476), (1479, 1479), (1492, 1492), (1496, 1496), (1502, 1502), (1508, 1508), (1510, 1510), (1512, 1518), (1520, 1522), (1524, 1524)), "high_confidence", "ID1598 is a partial detection on the same SUV in this segment; only strictly contained rows are removed."),
        ("huce_003", 350, 524): (frames((382, 382), (395, 395), (421, 421), (428, 445)), "high_confidence", "ID524 is a small partial detection on the recurring white SUV inside ID350."),
        ("huce_003", 182, 140): (frames((137, 137), (142, 142), (154, 154), (158, 160), (164, 165), (167, 167)), "high_confidence", "ID140 is a small partial detection on the same white SUV inside ID182."),
        ("huce_003", 770, 980): (frames((776, 815),), "high_confidence", "ID980 is a partial detection on the same white SUV inside ID770."),
        ("huce_003", 1652, 1664): (frames((1611, 1611), (1614, 1614), (1616, 1616), (1618, 1620)), "medium_high_confidence", "ID1664 is a small partial box on the same white SUV in the later part of this interval."),
        ("huce_003", 1238, 1220): (frames((1191, 1192), (1195, 1199), (1202, 1204), (1206, 1208), (1210, 1211), (1213, 1216), (1218, 1218), (1221, 1222)), "high_confidence", "ID1220 is a partial detection on the same white SUV."),
        ("huce_003", 1628, 1598): (frames((1528, 1530), (1532, 1538), (1540, 1547), (1549, 1551), (1553, 1555)), "high_confidence", "ID1598 continues as a partial detection on the SUV after a large-track ID transition."),
        ("huce_003", 1322, 1340): (frames((1249, 1249), (1268, 1269), (1271, 1276)), "high_confidence", "ID1340 is a partial detection on the same white SUV inside ID1322."),
        ("huce_003", 350, 608): (frames((448, 449), (451, 454)), "high_confidence", "ID608 is a partial detection on the same white SUV within ID350 for these strict frames only; its later overlap with ID52611 is excluded."),
        ("huce_003", 1382, 1340): (frames((1281, 1297), (1300, 1300)), "high_confidence", "ID1340 continues as a partial detection across a large-track ID transition."),
        ("huce_003", 1394, 1472): (frames((1316, 1316), (1318, 1319), (1321, 1322)), "high_confidence", "ID1472 is a partial detection on the same SUV inside ID1394."),
    }
    visual = {
        ("neu_001", 56, 2540): ("high_confidence", "At f1301/f1334/f1369 the orange box lies on the same dark car inside green ID56."),
        ("neu_001", 30163, 32533): ("high_confidence", "At f797/f817/f847 the small box follows the same red motorcycle inside ID30163."),
        ("neu_002", 32407, 32227): ("high_confidence", "At f801/f829/f857 the small box is a close crop of the same scooter inside ID32407."),
        ("neu_002", 26563, 27637): ("medium_high_confidence", "At f681/f700/f730 the small box follows the same front-facing scooter; one sample is partly clipped at the edge."),
        ("neu_002", 29725, 28381): ("high_confidence", "At f738/f771/f788 the small box is a close crop of the same motorcycle inside ID29725."),
        ("neu_003", 38419, 40483): ("medium_high_confidence", "At f872/f896/f923 the small box follows the same dark scooter while nearby riders pass."),
        ("vutm_001", 73, 21103): ("medium_high_confidence", "At f710/f751/f800 the small box tracks the same white scooter within ID73; suppress only where strict geometry passes."),
        ("vutm_002", 18739, 19369): ("high_confidence", "At f606/f764/f890 both boxes follow the same dark parked motorcycle under the umbrella."),
        ("vutm_002", 51775, 71719): ("high_confidence", "At f2153/f2275/f2389 both boxes follow the same parked scooter under the umbrella; limit to this interval."),
        ("vutm_002", 44683, 63511): ("high_confidence", "At f1929/f2022/f2173 the small box is a partial of the same white parked scooter by the fence."),
        ("vutm_002", 53353, 54721): ("high_confidence", "At f1714/f1734/f1766 the small box is nested on the same dark scooter by the curb."),
        ("vutm_002", 45967, 47749): ("high_confidence", "At f1465/f1483/f1503 both boxes follow the same white/red motorcycle on the roadway."),
        ("vutm_002", 24007, 23809): ("high_confidence", "At f756/f783/f823 the small box is a tighter crop of the same white scooter with rider."),
        ("vutm_002", 46225, 49687): ("high_confidence", "At f1521/f1536/f1559 both boxes move together on the same motorcycle on the road."),
    }
    reviewed = []
    for (video, keep_id, drop_id), (selected_frames, status, reason) in manual.items():
        candidate = next(row for row in report["videos"][video]
                         if row["larger_track_id"] == keep_id and row["smaller_track_id"] == drop_id)
        if not set(selected_frames).issubset(candidate["nested_frames_list"]):
            raise AssertionError(f"Reviewer strict frames fail the scanner criteria: {video} {keep_id}/{drop_id}")
        reviewed.append({
            "video": video, "class": candidate["class"],
            "keep_track_id": keep_id, "drop_track_id": drop_id,
            "frames": selected_frames, "expected_nested_frames": len(selected_frames),
            "audit_matched_frames": candidate["nested_frames"],
            "visual_review_status": status, "reason": reason,
            "evidence": ["gap_redetection_review/nested_same_class_followup_v114/review_cases.json"]
                        + [f"gap_redetection_review/nested_same_class_followup_v114/page_{i:02d}.jpg" for i in range(1, 5)],
            "frame_rule": "Only reviewer-listed strict full-containment frames; all other rows retained.",
        })
    for (video, keep_id, drop_id), (status, reason) in visual.items():
        candidate = next(row for row in report["videos"][video]
                         if row["larger_track_id"] == keep_id and row["smaller_track_id"] == drop_id)
        page = (5 if video in ("hust_002", "neu_001") else
                6 if video == "neu_002" else
                7 if video in ("neu_003", "vutm_001") else
                8 if keep_id in (18739, 51775) else
                9 if keep_id == 44683 else 10)
        reviewed.append({
            "video": video, "class": candidate["class"],
            "keep_track_id": keep_id, "drop_track_id": drop_id,
            "frames": candidate["nested_frames_list"],
            "expected_nested_frames": len(candidate["nested_frames_list"]),
            "co_present_frames": candidate["co_present_frames"],
            "nested_share": candidate["nested_share"],
            "median_small_box_coverage": candidate["median_small_box_coverage"],
            "median_area_ratio": candidate["median_area_ratio"],
            "longest_nested_run": candidate["longest_nested_run"],
            "visual_review_status": status, "reason": reason,
            "evidence": ["gap_redetection_review/nested_same_class_followup_v114/review_cases.json",
                         f"gap_redetection_review/nested_same_class_followup_v114/page_{page:02d}.jpg"],
            "frame_rule": "Only exact audited frames where coverage >=0.90 and area ratio >=1.20.",
        })

    planned = set()
    by_video = {}
    for spec in reviewed:
        for frame in spec["frames"]:
            op = (spec["video"], frame, spec["drop_track_id"])
            if op in planned:
                raise AssertionError(f"Duplicate drop operation {op}")
            planned.add(op)
            by_video.setdefault(spec["video"], {}).setdefault(frame, []).append(spec["drop_track_id"])

    association_remaps = []
    for video, frame_map in by_video.items():
        with (SOURCE / f"{video}.jsonl").open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                if frame not in frame_map:
                    continue
                record = json.loads(line)
                drop_to_keep = {
                    spec["drop_track_id"]: spec["keep_track_id"]
                    for spec in reviewed if spec["video"] == video and frame in spec["frames"]
                }
                for row_index, row in enumerate(record["detections"]):
                    for field in ("rider_vehicle_track_id", "bicycle_rider_track_id"):
                        old_id = row.get(field)
                        if old_id not in drop_to_keep:
                            continue
                        association_remaps.append({
                            "video": video, "frame": frame, "row_index": row_index,
                            "person_track_id": row.get("track_id"), "field": field,
                            "from_track_id": old_id, "to_track_id": drop_to_keep[old_id],
                        })

    changed_frames = {(spec["video"], frame) for spec in reviewed for frame in spec["frames"]}
    changed_frames.update((item["video"], item["frame"]) for item in association_remaps)
    decision = {
        "source_version": 114, "target_version": 115,
        "pattern": "Recurring partial/sub-box detections on the same vehicle, including partial boxes on one fixed-scene white SUV in HUCE_003",
        "criteria": report["criteria"],
        "review_method": "Three independent read-only AI reviewers inspected representative source-frame contact sheets. For HUCE_003 only explicitly reviewed strict full-containment frame sets are approved. Ambiguous and distinct-target pairs were excluded. The assistant checked frame membership, geometry, and rider links.",
        "reviewed_pairs": reviewed,
        "association_remaps": association_remaps,
        "expected_removed_rows": len(planned),
        "expected_changed_video_frame_pairs": len(changed_frames),
    }
    OUTPUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "reviewed_pairs": len(reviewed), "expected_removed_rows": len(planned),
        "association_remaps": len(association_remaps),
        "changed_video_frame_pairs": len(changed_frames), "output": str(OUTPUT),
    }, indent=2))


if __name__ == "__main__":
    main()
