"""Apply exact, visually confirmed fixed-panel false-positive removals to V176."""

import copy
import json
import shutil
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v176"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v180"
STAGING = ROOT / "botsort_by_class_60_repaired_v180.partial"
REVIEW_ROOT = ROOT / "gap_redetection_review"
BATCH = REVIEW_ROOT / "short_track_noise_review_v179_batch1"
DECISION_FILE = REVIEW_ROOT / "short_track_noise_decision_v180.json"


# Exact rows confirmed on fixed physical panels, with no vehicle occupying these
# image regions in the adjacent-frame sequences. The untracked rows matter too.
ROW_SPECS = [
    # NEU001: kiosk and roadside information/sign panels.
    ("neu_001", 253, "truck", None, [1104, 600, 1212, 692], 0.1896),
    ("neu_001", 253, "bus", None, [1043, 530, 1145, 682], 0.1268),
    ("neu_001", 254, "truck", None, [1110, 600, 1212, 694], 0.2751),
    ("neu_001", 254, "truck", None, [1044, 531, 1144, 685], 0.1442),
    ("neu_001", 255, "truck", 274, [1110, 600, 1210, 694], 0.4785),
    ("neu_001", 256, "truck", 274, [1109, 600, 1211, 694], 0.1790),
    ("neu_001", 257, "truck", 274, [1108, 600, 1212, 695], 0.4243),
    ("neu_001", 258, "bus", None, [1038, 530, 1142, 677], 0.1093),
    ("neu_001", 259, "truck", None, [1038, 531, 1142, 677], 0.1871),
    ("neu_001", 260, "truck", None, [1040, 531.5, 1142, 670.5], 0.1268),
    ("neu_001", 261, "bus", None, [1042, 532, 1142, 670], 0.1384),
    ("neu_001", 263, "truck", None, [1110, 601, 1210, 696], 0.1968),
    # NEU003: fixed blue CẤM Ô TÔ / information board.
    ("neu_003", 1745, "truck", None, [1006, 573, 1108, 709], 0.1074),
    ("neu_003", 1749, "truck", None, [997.5, 572, 1098, 659], 0.1225),
    ("neu_003", 1750, "truck", None, [995.5, 571.5, 1096, 706.5], 0.1192),
    ("neu_003", 1751, "truck", None, [993, 571, 1093, 663], 0.1614),
    ("neu_003", 1752, "truck", None, [991, 571, 1091, 688], 0.3486),
    ("neu_003", 1753, "truck", None, [987.5, 571, 1088, 678], 0.2690),
    ("neu_003", 1754, "truck", None, [985, 571, 1085, 695], 0.2861),
    ("neu_003", 1755, "truck", 262, [981.5, 571, 1082, 695], 0.3738),
    ("neu_003", 1756, "truck", 262, [979, 571, 1081, 697], 0.2134),
    ("neu_003", 1757, "truck", 262, [976, 571.5, 1076, 701.5], 0.2451),
    ("neu_003", 1758, "truck", 262, [974, 571, 1074, 705], 0.1824),
    ("neu_003", 1759, "truck", 262, [971, 570.5, 1072, 705.5], 0.2056),
    ("neu_003", 1764, "truck", None, [955, 571, 1055, 715], 0.1442),
]

ROW_REASON = {
    "neu_001": "Truck/bus hypothesis is on the fixed kiosk/information panel across adjacent frames; moving pedestrians/vehicles are separate objects.",
    "neu_003": "Truck hypothesis is on the fixed blue roadside board across adjacent frames; moving motorcycles/vehicles are separate objects.",
}

VERDICTS = {
    1: ("KEEP", "A pedestrian is visible beside the curbside motorcycle/tree."),
    2: ("KEEP", "A pedestrian is visible among the sidewalk crowd."),
    3: ("HOLD", "Tiny distant person-like box; reviewers disagree on whether it is a pedestrian or a fixed roadside object."),
    4: ("KEEP", "Rider/person is visible on the approaching scooter."),
    5: ("HOLD", "Only a narrow left-edge motorcycle sliver is visible; not enough context for safe deletion."),
    6: ("HOLD", "Partly clipped left-edge motorcycle; retained because the object is not fully visible."),
    7: ("KEEP", "Red-shirt pedestrian is visible at the roadside."),
    8: ("KEEP", "Live person silhouette is visible by the cafe frontage across adjacent frames."),
    9: ("HOLD", "Small left-edge pedestrian-like detection; insufficient detail to classify confidently."),
    10: ("KEEP", "Box is on a moving dark SUV."),
    11: ("KEEP", "Box is on a real white car beside the green bus."),
    12: ("HOLD", "Small figure behind the red car; one reviewer considers it a person, another cannot verify."),
    13: ("KEEP", "Live pedestrians are visible by the building entrance across adjacent frames."),
    14: ("KEEP", "A person is visible beside the parked motorcycles."),
    15: ("KEEP", "Adjacent-frame crops f425–429 show an upright person in front of the poster and behind the passing/parked car; the person's position changes while the printed portraits remain fixed."),
    16: ("HOLD", "A real two-wheeler is visible, but bicycle versus motorcycle is unclear in the dark frame."),
    17: ("HOLD", "The bicycle-like shape is partly hidden in bright foliage; object identity is uncertain."),
    18: ("DELETE", "The exact three detections align with the fixed NEU001 kiosk/sign, not a vehicle."),
    19: ("DELETE", "The exact five detections align with the fixed NEU003 blue board, not a vehicle."),
    20: ("KEEP", "A green bus moves through the scene; its boxes follow the vehicle."),
}


def build_operations():
    grouped = defaultdict(list)
    for video, frame, cls, track_id, xyxy, conf in ROW_SPECS:
        grouped[video].append({
            "frame": frame, "class": cls, "track_id": track_id,
            "xyxy": xyxy, "conf": conf, "reason": ROW_REASON[video],
        })
    operations = {}
    identities = set()
    for video, rows in grouped.items():
        wanted_frames = {row["frame"] for row in rows}
        source_rows = {}
        with (SOURCE / f"{video}.jsonl").open(encoding="utf-8") as stream:
            for frame, line in enumerate(stream):
                if frame in wanted_frames:
                    record = json.loads(line)
                    if int(record.get("canonical_frame_index", -1)) != frame:
                        raise AssertionError(f"Noncanonical source frame {video}:{frame}")
                    source_rows[frame] = record["detections"]
        for spec in rows:
            frame = spec["frame"]
            matches = [row for row in source_rows[frame]
                       if row.get("class") == spec["class"]
                       and row.get("track_id") == spec["track_id"]
                       and row.get("xyxy") == spec["xyxy"]
                       and row.get("conf") == spec["conf"]]
            if len(matches) != 1:
                raise AssertionError(f"Expected exactly one source row at {video}:{frame}: {spec}; found {len(matches)}")
            identity = (video, frame, spec["class"], spec["track_id"], tuple(spec["xyxy"]))
            if identity in identities:
                raise AssertionError(f"Duplicate suppression row: {identity}")
            identities.add(identity)
            operation = {
                "video": video, "frame": frame, "class": spec["class"],
                "track_id": spec["track_id"], "exact_xyxy": matches[0]["xyxy"],
                "exact_conf": matches[0]["conf"], "reason": spec["reason"],
            }
            operations.setdefault((video, frame), []).append(operation)
    if len(identities) != 25:
        raise AssertionError(f"Expected 25 unique reviewed rows, got {len(identities)}")
    return operations


def apply_exact(record, video, frame, operations):
    remove_indexes = set()
    for operation in operations.get((video, frame), []):
        matches = [i for i, row in enumerate(record["detections"])
                   if row.get("class") == operation["class"]
                   and row.get("track_id") == operation["track_id"]
                   and row.get("xyxy") == operation["exact_xyxy"]
                   and row.get("conf") == operation["exact_conf"]]
        if len(matches) != 1:
            raise AssertionError(f"Exact row missing/ambiguous at {video}:{frame}: {operation}")
        if matches[0] in remove_indexes:
            raise AssertionError(f"Duplicate removal at {video}:{frame}")
        remove_indexes.add(matches[0])
    if remove_indexes:
        record["detections"] = [row for i, row in enumerate(record["detections"]) if i not in remove_indexes]
    ids = [row.get("track_id") for row in record["detections"] if row.get("track_id") is not None]
    if len(ids) != len(set(ids)):
        raise AssertionError(f"Duplicate track ID remains at {video}:{frame}")
    return record, len(remove_indexes)


def reviewed_candidates():
    path = BATCH / "review_candidates.json"
    candidates = json.loads(path.read_text(encoding="utf-8"))
    by_index = {int(row["review_index"]): row for row in candidates}
    if len(by_index) != 20 or set(by_index) != set(VERDICTS):
        raise AssertionError("V179 review candidate set differs from the recorded review")
    outcomes = []
    for index, row in sorted(by_index.items()):
        verdict, evidence = VERDICTS[index]
        row["verdict"] = verdict
        row["evidence"] = evidence
        outcomes.append({
            "review_index": index, "video": row["video"], "class": row["class"],
            "track_id": row["track_id"], "frames": row["frames"],
            "verdict": verdict, "evidence": evidence,
        })
    return path, candidates, outcomes


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("V180 output or staging directory already exists; refusing to overwrite")
    if len(list(SOURCE.glob("*.jsonl"))) != 13:
        raise AssertionError("Expected exactly 13 V176 source videos")

    operations = build_operations()
    input_audit = json.loads((SOURCE / "audit.json").read_text(encoding="utf-8"))
    expected_frames = int(input_audit["frames"])
    expected_input_boxes = int(input_audit["output_boxes"])
    expected_removed = 25
    expected_pairs = len(operations)
    if expected_pairs != 23:
        raise AssertionError(f"Expected 23 changed video-frame pairs, got {expected_pairs}")

    STAGING.mkdir()
    source_files = sorted(SOURCE.glob("*.jsonl"))
    frames = before_boxes = after_boxes = removed = 0
    changed = set()
    try:
        for source_path in source_files:
            video = source_path.stem
            with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(
                "w", encoding="utf-8", newline="\n"
            ) as dst:
                for frame, line in enumerate(src):
                    record = json.loads(line)
                    if int(record.get("canonical_frame_index", -1)) != frame:
                        raise AssertionError(f"Noncanonical frame {video}:{frame}")
                    before_boxes += len(record["detections"])
                    record, removed_now = apply_exact(record, video, frame, operations)
                    removed += removed_now
                    if removed_now:
                        changed.add((video, frame))
                    after_boxes += len(record["detections"])
                    frames += 1
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

        expected = (expected_frames, expected_input_boxes, expected_removed,
                    expected_input_boxes - expected_removed, expected_pairs)
        actual = (frames, before_boxes, removed, after_boxes, len(changed))
        if actual != expected:
            raise AssertionError(f"V180 totals differ: actual={actual}, expected={expected}")

        checked = checked_boxes = 0
        for source_path in source_files:
            video = source_path.stem
            with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(encoding="utf-8") as out:
                for frame, (before_line, after_line) in enumerate(zip(src, out)):
                    before = json.loads(before_line)
                    expected_record, _ = apply_exact(copy.deepcopy(before), video, frame, operations)
                    after = json.loads(after_line)
                    if expected_record != after:
                        raise AssertionError(f"Unapproved change at {video}:{frame}")
                    checked += 1
                    checked_boxes += len(after["detections"])
                if src.readline() or out.readline():
                    raise AssertionError(f"Frame count changed for {video}")
        if (checked, checked_boxes) != (frames, after_boxes):
            raise AssertionError("Independent reconstruction totals differ")

        checks = [
            "only the 25 exact detections in the reviewed suppression manifest were removed",
            "all 13 videos and 26,667 canonical frames were preserved",
            "all other detections, IDs, classes, confidences, coordinates and metadata match V176",
            "independent reconstruction from V176 and the exact manifest passed",
        ]
        audit = {
            "status": "passed", "version": 180, "parent_version": 176,
            "videos": len(source_files), "frames": frames,
            "input_boxes": before_boxes, "output_boxes": after_boxes,
            "removed_boxes": removed, "changed_video_frame_pairs": len(changed),
            "decision_file": DECISION_FILE.name, "checks": checks,
        }
        (STAGING / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        (STAGING / "integrity_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

        source_audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
        if source_audit.get("status") != "passed":
            raise AssertionError("V176 source integrity audit is not passed")

        candidate_path, candidates, outcomes = reviewed_candidates()
        decision = {
            "source_version": 176,
            "target_version": 180,
            "review_batch": "short_track_noise_review_v179_batch1",
            "method": "Reviewed 20 risk-ranked 1–5-box tracklets with temporal context and cross-review. Expanded a recurring fixed-panel sweep on NEU001 and NEU003, then removed only exact truck/bus rows visually confirmed on stationary panels. Uncertain single-track candidates were kept or held.",
            "reviewed_short_tracks_count": 20,
            "reviewed_candidates": outcomes,
            "reviewed_suppressions": [row for rows in operations.values() for row in rows],
            "recurring_fixed_panel_sweeps": [
                {
                    "video": "neu_001", "frames_reviewed": [250, 265],
                    "removed_rows": 12,
                    "finding": "Truck/bus detections were aligned with fixed kiosk/information panels. Nearby moving buses and all other classes were retained.",
                    "evidence": "short_track_noise_review_v179_batch1/sequence_checks/neu001_panel_253_263_contact.jpg",
                },
                {
                    "video": "neu_003", "frames_reviewed": [1743, 1766],
                    "removed_rows": 13,
                    "finding": "Truck detections were aligned with the fixed blue CẤM Ô TÔ board; moving road vehicles outside the panel were retained.",
                    "evidence": "short_track_noise_review_v179_batch1/sequence_checks/neu003_board_1745_1764_contact.jpg",
                },
            ],
            "expected_frame_count": expected_frames,
            "expected_input_box_count": expected_input_boxes,
            "expected_removed_rows": expected_removed,
            "expected_output_box_count": expected_input_boxes - expected_removed,
            "expected_changed_video_frame_pairs": expected_pairs,
            "integrity_audit": audit,
        }

        # Publish the immutable label version only after every reconstruction check passes.
        STAGING.rename(OUTPUT)
        candidate_path.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
        (BATCH / "review_outcomes.json").write_text(json.dumps({"version": 179, "outcomes": outcomes}, ensure_ascii=False, indent=2), encoding="utf-8")
        (BATCH / "review_notes.md").write_text(
            "# V179 short-track review\n\n"
            "Reviewed 20 new 1–5-box candidates with adjacent-frame context. Only candidate tracks 18 and 19 were confirmed false; the other candidates were kept or held. Candidate 15 (HUCE001 person ID 9450, f427) was retained after comparing f425–429: the upright figure shifts in front of the poster while the printed portraits stay fixed.\n\n"
            "A broader temporal sweep confirmed 12 NEU001 truck/bus rows on fixed kiosk panels and 13 NEU003 truck rows on a fixed blue roadside board. Nearby moving vehicles were retained.\n",
            encoding="utf-8",
        )
        DECISION_FILE.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"status": "passed", "output": str(OUTPUT), **audit}, ensure_ascii=False, indent=2))
    except Exception:
        # Keep the partial directory for inspection; never delete or overwrite it.
        raise


if __name__ == "__main__":
    main()
