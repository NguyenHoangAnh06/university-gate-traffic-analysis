"""Record V172 visual review and the exact, cross-reviewed V173 row removals."""
import json
from collections import defaultdict
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
REVIEW_ROOT = ROOT / "gap_redetection_review"
BATCH = REVIEW_ROOT / "short_track_noise_review_v172_batch1"
SOURCE = ROOT / "botsort_by_class_60_repaired_v171"
CANDIDATES = BATCH / "review_candidates.json"
OUTCOMES = BATCH / "review_outcomes.json"
NOTES = BATCH / "review_notes.md"
DECISION = REVIEW_ROOT / "short_track_noise_decision_v173.json"


# Exact V171 rows approved after source-frame review. Track IDs are scoped to
# the video; null means the row was an untracked detector hypothesis.
SPECS = []


def add(video, frame, label, track_id, box):
    SPECS.append({
        "video": video, "frame": frame, "class": label,
        "track_id": track_id, "box": box,
    })


# HUST003: car hypotheses on the fixed white gate/pillar/roof panel.
for frame, track_id, box in [
    (213, 230, [101.8, 432.0, 212.2, 478.0]),
    (214, 230, [102.8, 432.5, 210.8, 478.5]),
    (215, 230, [103.6, 429.0, 209.9, 478.0]),
    (217, 230, [99.8, 430.5, 208.0, 479.5]),
    (220, None, [94.2, 428.2, 204.2, 478.2]),
    (233, 54686, [105.0, 427.5, 212.8, 476.5]),
    (236, 230, [106.9, 427.5, 195.4, 472.5]),
    (247, 230, [99.6, 425.0, 206.6, 471.0]),
    (321, None, [110.8, 426.0, 220.0, 471.5]),
    (325, None, [104.6, 428.2, 198.5, 472.2]),
    (326, None, [104.3, 428.2, 199.8, 472.8]),
    (640, 1076, [118.0, 432.2, 212.5, 476.8]),
    (642, 1076, [114.9, 432.5, 210.0, 477.0]),
    (646, 1076, [109.5, 434.0, 219.5, 475.0]),
    (652, 1076, [102.1, 435.5, 210.4, 478.5]),
    (700, 1076, [98.2, 431.5, 205.5, 477.0]),
    (1028, 1454, [96.1, 428.5, 203.6, 473.5]),
    (1029, 1454, [95.4, 428.0, 203.4, 473.0]),
    (1031, 1454, [94.8, 426.5, 202.8, 472.5]),
]:
    add("hust_003", frame, "car", track_id, box)

# HUST002: person detections on a fixed tree/white-vehicle edge strip.
for frame, track_id, box in [
    (1110, None, [846.5, 336.5, 869.5, 404.0]),
    (1114, None, [847.5, 335.0, 870.5, 404.0]),
    (1115, None, [847.0, 335.0, 871.0, 404.0]),
    (1116, 18234, [848.0, 334.8, 872.0, 403.8]),
    (1118, None, [847.5, 320.8, 872.5, 403.2]),
]:
    add("hust_002", frame, "person", track_id, box)

# NEU001: repeated truck-on-fixed-blue-board/gate-sign hypotheses. Only the
# listed truck rows are removed; nearby cars, people and a separate f1808 row
# are retained.
for frame, track_id, box in [
    (730, None, [1068.0, 594.0, 1256.0, 758.0]),
    (730, None, [1136.0, 663.0, 1248.0, 763.0]),
    (730, None, [1067.0, 594.0, 1171.0, 742.0]),
    (1654, None, [1078.0, 589.0, 1182.0, 724.0]),
    (1657, None, [1078.0, 591.5, 1182.0, 742.5]),
    (1659, None, [1078.0, 593.0, 1182.0, 747.0]),
    (1660, None, [1080.0, 593.0, 1182.0, 747.0]),
    (1674, 1078, [1083.0, 602.0, 1185.0, 692.0]),
    (1675, 1078, [1082.0, 602.0, 1186.0, 694.0]),
    (1676, 1078, [1084.0, 603.0, 1186.0, 697.0]),
    (1677, 1078, [1084.0, 602.5, 1186.0, 701.5]),
    (1678, 1078, [1082.0, 603.0, 1186.0, 709.0]),
    (1679, 1078, [1084.0, 603.0, 1186.0, 693.0]),
    (1680, 1078, [1084.0, 603.5, 1186.0, 724.5]),
    (1681, 1078, [1084.0, 603.0, 1184.0, 695.0]),
    (1682, 1078, [1083.0, 603.0, 1185.0, 746.0]),
    (1683, 1078, [1083.0, 603.0, 1185.0, 695.0]),
    (1684, 1078, [1082.0, 603.0, 1186.0, 741.0]),
    (1686, None, [1082.0, 602.5, 1184.0, 738.5]),
    (1687, None, [1081.0, 602.0, 1183.0, 734.0]),
    (1689, None, [1078.0, 601.0, 1182.0, 715.0]),
    (1690, 1078, [1078.0, 601.0, 1182.0, 730.0]),
    (1691, 1078, [1076.0, 600.0, 1180.0, 740.0]),
    (1715, None, [1086.0, 615.0, 1190.0, 707.0]),
    (1741, None, [1088.0, 616.0, 1192.0, 752.0]),
    (1746, None, [1086.0, 609.0, 1190.0, 701.0]),
    (1747, None, [1086.0, 608.0, 1190.0, 700.0]),
    (1748, None, [1087.0, 606.0, 1189.0, 698.0]),
    (1749, None, [1086.0, 606.0, 1190.0, 722.0]),
    (1750, 1138, [1086.0, 605.0, 1190.0, 726.0]),
    (1751, 1138, [1086.0, 604.0, 1188.0, 732.0]),
    (1752, 1138, [1086.0, 604.0, 1188.0, 736.0]),
    (1753, 1138, [1084.0, 604.0, 1240.0, 764.0]),
    (1783, None, [1082.0, 610.0, 1186.0, 760.0]),
    (1793, None, [1082.0, 615.0, 1186.0, 756.0]),
    (1800, None, [1080.0, 618.0, 1184.0, 745.0]),
    (1802, None, [1078.0, 617.0, 1182.0, 728.0]),
    (1806, None, [1079.0, 617.0, 1181.0, 724.0]),
    (1807, 1180, [1079.0, 616.0, 1181.0, 724.0]),
    (1808, 1180, [1079.0, 616.0, 1181.0, 724.0]),
]:
    add("neu_001", frame, "truck", track_id, box)

# Exact cross-class duplicates of an established continuing vehicle.
add("huce_002", 641, "truck", 148, [1836.0, 772.0, 1920.0, 886.0])
add("huce_002", 809, "truck", 178, [1832.0, 873.0, 1920.0, 985.0])
add("hust_002", 1038, "truck", 430, [366.8, 296.5, 481.2, 401.5])
# At f317, car ID1568 is the real black van. Both untracked bus/truck rows are
# exact duplicate class hypotheses and are suppressed; retain car ID1568.
add("hust_002", 317, "bus", None, [653.0, 293.5, 895.0, 423.5])
add("hust_002", 317, "truck", None, [653.5, 293.0, 894.5, 423.5])


VERDICTS = {
    1: ("KEEP_REAL_MOTORCYCLE", "A tiny motorcycle is visible in the moving roadway; duration alone is not evidence of noise."),
    2: ("HOLD_TINY_TRAFFIC_OBJECT", "A very small object sits amid real traffic; the crop does not resolve its class well enough to delete."),
    3: ("KEEP_REAL_PERSON_OR_RIDER", "A person-sized moving road user is visible among traffic; retain the short fragment."),
    4: ("KEEP_REAL_MOTORCYCLE", "A small motorcycle is visible in the traffic stream under the overpass."),
    5: ("HOLD_PERSON_NEAR_FOLIAGE", "A person-sized shape is present by the tree; foliage/occlusion makes the box uncertain."),
    6: ("HOLD_PERSON_VEHICLE_GLARE", "The night box touches a vehicle under headlight glare; keep pending clearer evidence."),
    7: ("KEEP_REAL_DISTANT_PERSON", "A tiny human-shaped figure shifts slightly between frames 1712 and 1713; not a fixed sign."),
    8: ("HOLD_PERSON_GATE_OCCLUSION", "A narrow box overlaps gate bars and people; the crop cannot isolate the target confidently."),
    9: ("KEEP_REAL_ROAD_USER", "The small person box covers a real road user beside the roadway."),
    10: ("HOLD_EDGE_CLIPPED_CAR", "The top-right box is clipped and repeated detections may follow traffic along the frame edge; retain."),
    11: ("CLEAR_FALSE_CAR_FIXED_STRUCTURE", "Across 19 detections and several fragmented IDs, the car boxes remain on the same fixed white gate/pillar/roof panel. Source frames show no car body or wheels; actual road vehicles are separately boxed."),
    12: ("KEEP_REAL_PERSON", "A real person/rider is visible in the roadside scene."),
    13: ("HOLD_PARTIALLY_OCCLUDED_PERSON", "The person box is partly hidden by a tree and nearby motorcycle; retain."),
    14: ("CLEAR_FALSE_PERSON_FIXED_FOLIAGE", "Five person hypotheses at frames 1110, 1114, 1115, 1116 and 1118 hit the same fixed tree/vehicle-edge patch; no person silhouette is present."),
    15: ("KEEP_REAL_MOTORCYCLE", "The box covers a real motorcycle/rider in the night scene."),
    16: ("HOLD_BICYCLE_CLASS_UNCERTAIN", "The brief, blurry crop does not distinguish bicycle from another road user; retain."),
    17: ("KEEP_REAL_BICYCLE", "A bicycle-sized object is visible beside the fence; static position alone is not noise."),
    18: ("HOLD_TRUCK_OR_NEARBY_VEHICLE", "A truck-sized box overlaps a bus/roadside cluster; the exact object boundary is unclear."),
    19: ("CLEAR_FALSE_TRUCK_FIXED_BOARD", "Forty truck rows across repeated IDs/untracked hypotheses cover the same fixed blue information board and gate sign in NEU001; pedestrians/cars have separate boxes."),
    20: ("KEEP_REAL_MOVING_BUS", "Source frames 1160–1176 show a blue bus advancing behind columns; retain all bus detections."),
}


def collect_exact_specs():
    by_video = defaultdict(list)
    for spec in SPECS:
        by_video[spec["video"]].append(spec)
    rows = []
    frame_keys = set()
    for video, specs in by_video.items():
        wanted = {int(spec["frame"]) for spec in specs}
        records = {}
        with (SOURCE / f"{video}.jsonl").open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                if frame in wanted:
                    record = json.loads(line)
                    if int(record.get("canonical_frame_index", -1)) != frame:
                        raise AssertionError(f"Noncanonical source frame {video}:{frame}")
                    records[frame] = record["detections"]
        for spec in specs:
            frame = int(spec["frame"])
            matches = [row for row in records[frame]
                       if row.get("class") == spec["class"]
                       and row.get("track_id") == spec["track_id"]
                       and row.get("xyxy") == spec["box"]]
            if len(matches) != 1:
                raise AssertionError(f"Expected one exact reviewed row at {video}:{frame}: {spec}; found {len(matches)}")
            row = matches[0]
            rows.append({
                "video": video, "frame": frame, "class": spec["class"],
                "track_id": spec["track_id"], "exact_xyxy": row["xyxy"],
                "exact_conf": row["conf"], "reason": reason_for(video, frame, row),
            })
            frame_keys.add((video, frame))
    if len(rows) != len(SPECS) or len({(r["video"], r["frame"], r["class"], r["track_id"], tuple(r["exact_xyxy"])) for r in rows}) != len(rows):
        raise AssertionError("Suppression rows are duplicated in the manifest")
    return rows, frame_keys


def reason_for(video, frame, row):
    if video == "neu_001":
        return "Independently cross-reviewed truck hypothesis on the fixed blue information board/gate sign; remove only this exact truck row."
    if video == "hust_003":
        return "Independently reviewed car hypothesis on the stationary white gate/pillar/roof panel; no vehicle silhouette or motion in the ROI."
    if video == "hust_002" and row["class"] == "person" and frame in {1110, 1114, 1115, 1116, 1118}:
        return "Independently cross-reviewed person hypothesis on fixed foliage/vehicle-edge strip; moving pedestrians outside this box are preserved."
    if video == "huce_002":
        return "Exact same-frame duplicate wrong-class truck row; the continuing car track follows the sedan."
    if video == "hust_002" and frame == 1038:
        return "Exact same-frame duplicate wrong-class truck row on the continuing bus/shuttle track."
    return "Exact same-frame duplicate bus/truck hypothesis on the continuing car ID1568 van; retain the car row."


def main():
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    if len(candidates) != 20:
        raise AssertionError(f"Expected 20 review candidates, found {len(candidates)}")
    by_index = {int(row["review_index"]): row for row in candidates}
    if set(by_index) != set(VERDICTS):
        raise AssertionError("Candidate indexes differ from the reviewed batch")

    reviewed = []
    for index, (verdict, evidence) in VERDICTS.items():
        row = by_index[index]
        row["verdict"] = verdict
        row["evidence"] = evidence
        reviewed.append({
            "review_index": index, "video": row["video"],
            "track_id": row["track_id"], "class": row["class"],
            "frames": row["frames"], "verdict": verdict,
            "evidence": evidence,
            "review_image": f"focus_tracks/track_{index:02d}_{row['video']}_id{row['track_id']}.jpg",
        })
    CANDIDATES.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")

    suppressions, changed_pairs = collect_exact_specs()
    source_audit = json.loads((SOURCE / "audit.json").read_text(encoding="utf-8"))
    input_count = int(source_audit["output_boxes"])
    frame_count = int(source_audit["frames"])
    removed = len(suppressions)
    decision = {
        "source_version": 171,
        "target_version": 173,
        "review_batch": "short_track_noise_review_v172_batch1",
        "method": "Risk-ranked 1-5-box review plus ROI recurrence and exact cross-class duplicate checks. No rule removed boxes without visual/source-frame review. All edits are row-exact.",
        "reviewed_tracks_count": 20,
        "clear_false_positive_tracks": 3,
        "reviewed_keep_or_hold_count": 17,
        "reviewed_removals": [
            {"video": "hust_003", "class": "car", "track_id": 54686, "frames": [233], "cluster_rows_removed": 19, "verdict": VERDICTS[11][0], "evidence": VERDICTS[11][1]},
            {"video": "hust_002", "class": "person", "track_id": 18234, "frames": [1116], "cluster_rows_removed": 5, "verdict": VERDICTS[14][0], "evidence": VERDICTS[14][1]},
            {"video": "neu_001", "class": "truck", "track_id": 1138, "frames": [1750, 1751, 1752, 1753], "cluster_rows_removed": 40, "verdict": VERDICTS[19][0], "evidence": VERDICTS[19][1]},
            {"video": "huce_002", "class": "truck", "track_ids": [148, 178], "frames": [641, 809], "cluster_rows_removed": 2, "verdict": "CLEAR_WRONG_CLASS_DUPLICATE_OF_CAR", "evidence": "Each single-frame truck row exactly overlaps the same sedan continuously tracked as car ID896; source crops show one vehicle."},
            {"video": "hust_002", "class": "truck", "track_id": 430, "frames": [1038], "cluster_rows_removed": 1, "verdict": "CLEAR_WRONG_CLASS_DUPLICATE_OF_BUS", "evidence": "The one-frame truck row exactly overlaps the green bus/shuttle tracked as bus ID195."},
            {"video": "hust_002", "class": "bus/truck", "track_id": None, "frames": [317], "cluster_rows_removed": 2, "verdict": "CLEAR_DUPLICATE_OF_CAR", "evidence": "Two untracked bus/truck boxes duplicate the same black van tracked as car ID1568; preserve the moving car track."},
        ],
        "reviewed_suppressions": suppressions,
        "expected_removed_rows": removed,
        "expected_input_box_count": input_count,
        "expected_output_box_count": input_count - removed,
        "expected_frame_count": frame_count,
        "expected_changed_video_frame_pairs": len(changed_pairs),
        "retained_ambiguous_candidates": [
            {"video": by_index[i]["video"], "track_id": by_index[i]["track_id"], "reason": VERDICTS[i][1]}
            for i in (2, 5, 6, 8, 10, 13, 16, 18)
        ],
        "important_retain_decisions": [
            "VUTM001 bus ID21 and same-location untracked bus boxes are real moving-bus detections behind columns; retain frames 1160-1176.",
            "VUTM002 car ID458 at the top-right edge is inconclusive and may be moving edge-clipped traffic; retain.",
            "Keep the distinct truck hypothesis at NEU001 f1808 [1177,623,1321,696]; only the ID1180 board row is removed.",
            "Keep all independent pedestrian and car rows inside the broader NEU001 board-region truck boxes.",
            "Keep HUST002 car ID1568; remove only its duplicate untracked bus/truck rows at f317.",
        ],
        "cross_review": [
            {"scope": "HUST003 car static-panel rows", "reviewers": 2, "verdict": "fixed gate/pillar/roof panel; 19 exact car rows removed"},
            {"scope": "HUST002 person fixed foliage/vehicle-edge rows", "reviewers": 2, "verdict": "no person silhouette; 5 exact person rows removed; nearby pedestrians preserved"},
            {"scope": "NEU001 truck board cluster", "reviewers": 2, "verdict": "fixed board/sign; 40 exact truck rows removed, including f730 and widened f1753 rows after frame-specific checks"},
            {"scope": "HUCE002/HUST002 exact cross-class duplicates", "reviewers": "2 for HUST002 f317; visual review for all rows", "verdict": "remove only short wrong-class duplicates; preserve continuing car/bus tracks"},
            {"scope": "VUTM001 bus ID21", "reviewers": 2, "verdict": "real bus moves behind columns; retain"},
            {"scope": "VUTM002 car ID458", "reviewers": 2, "verdict": "edge-clipped ROI inconclusive; retain"},
        ],
    }
    DECISION.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")

    outcomes = {
        "batch": "short_track_noise_review_v172_batch1",
        "source_version": 171,
        "target_version": 173,
        "reviewed_tracks": len(reviewed),
        "clear_false_positive_tracks": decision["clear_false_positive_tracks"],
        "exact_rows_removed": removed,
        "reviewed": reviewed,
        "cross_review": decision["cross_review"],
        "retained_ambiguous_candidates": decision["retained_ambiguous_candidates"],
        "important_retain_decisions": decision["important_retain_decisions"],
    }
    OUTCOMES.write_text(json.dumps(outcomes, ensure_ascii=False, indent=2), encoding="utf-8")
    notes = f"""# V172 short-track and recurring-error review

Reviewed 20 new 1–5-box tracklets from V171 using full source frames, enlarged crops and temporal context. Three sampled tracks were confirmed false positives. A broader static-region sweep and a cross-class exact-overlap scan then located additional rows belonging to the same fixed artifacts or duplicate class hypotheses. Independent reviewers checked the source-frame clusters; edits are restricted to the exact rows listed in `short_track_noise_decision_v173.json`.

## Exact reviewed repairs

- HUST003: remove 19 car rows that repeatedly hit the same stationary white gate/pillar/roof panel across fragmented IDs; there is no vehicle silhouette in the region.
- HUST002: remove 5 person rows over one fixed foliage/white-vehicle-edge strip at frames 1110, 1114–1116 and 1118. Keep separate moving pedestrians and vehicles.
- NEU001: remove 40 truck rows over the fixed blue information board/gate sign. This includes fragmented truck IDs 1078, 1138 and 1180 plus untracked hypotheses. Keep people/cars and the separate truck-class detection at f1808 that lies to the right of the sign.
- HUCE002: remove two one-frame truck duplicates at f641 and f809; car ID896 continuously tracks the same sedan.
- HUST002: remove truck ID430 at f1038, an exact duplicate of bus ID195; at f317 remove only the untracked bus/truck duplicates of car ID1568.

Total approved change: {removed} exact rows in {len(changed_pairs)} video-frame pairs. All 13 videos and canonical frame indices must remain unchanged; all other rows and metadata must match V171 exactly.

## Cases retained

- VUTM001 bus ID21 is a real bus moving behind columns; its similar-looking boxes at frames 1160–1176 are retained.
- VUTM002 car ID458 at the top-right edge is inconclusive and may be moving traffic; retain it.
- Retain other tiny/occluded road users where the source crop does not prove a fixed-background or duplicate error.

This is a risk-ranked visual review, not clearance of every short track in the dataset. The refreshed V173 audit will report the remaining 1–5-box population.
"""
    NOTES.write_text(notes, encoding="utf-8")
    print(json.dumps({
        "reviewed_tracks": len(reviewed),
        "clear_false_positive_tracks": decision["clear_false_positive_tracks"],
        "exact_rows_removed": removed,
        "changed_video_frame_pairs": len(changed_pairs),
        "input_boxes": input_count,
        "output_boxes": input_count - removed,
        "decision": str(DECISION),
        "notes": str(NOTES),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
