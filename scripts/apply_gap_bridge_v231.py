"""Apply the two full-lifetime cross-checked R27 person-ID repairs as V232."""

import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v231"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v232"
DECISION = ROOT / "gap_redetection_review" / "gap_bridge_decision_v232.json"
EXPECTED_FRAMES = 26667
EXPECTED_INPUT_BOXES = 2162192
EXPECTED_REMAPPED = 40
EXPECTED_SUPPRESSED = 9


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    source_audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if source_audit.get("status") != "passed" or source_audit.get("version") != 231:
        raise AssertionError("V231 source integrity must pass before applying repairs")
    decision = json.loads(DECISION.read_text(encoding="utf-8-sig"))
    pairs = decision.get("applied_remaps", [])
    if decision.get("target_label_version") != 232 or decision.get("labels_updated") is not False or len(pairs) != 2:
        raise AssertionError("Expected the reviewed, unapplied V232 decision with two pairs")
    pair_by_video = {p["video"]: p for p in pairs}
    if set(pair_by_video) != {"vutm_001", "hust_001"}:
        raise AssertionError("Unexpected V232 merge videos")

    total_frames = total_input = total_output = remapped = suppressed = 0
    changed_frames = {video: set() for video in pair_by_video}
    for source_path in sorted(SOURCE.glob("*.jsonl")):
        video = source_path.stem
        pair = pair_by_video.get(video)
        output_path = OUTPUT / source_path.name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if pair:
            from_id = int(pair["from_track_id"])
            to_id = int(pair["to_track_id"])
            class_name = pair["class"]
            remap_frames = {int(f) for f in pair["remapped_frames"]}
            suppressed_by_frame = {int(x["frame"]): x for x in pair["suppressed_rows"]}
            expected_changed = remap_frames | set(suppressed_by_frame)
        with source_path.open(encoding="utf-8") as src, output_path.open("w", encoding="utf-8", newline="\n") as dst:
            for frame, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {video}:{frame}")
                rows = record.get("detections", [])
                total_input += len(rows)
                changed = False
                if pair:
                    from_rows = [r for r in rows if r.get("track_id") == from_id]
                    to_rows = [r for r in rows if r.get("track_id") == to_id]
                    if len(from_rows) > 1 or len(to_rows) > 1:
                        raise AssertionError(f"Repeated source ID in {video}:{frame}")
                    if frame in suppressed_by_frame:
                        if len(from_rows) != 1 or len(to_rows) != 1:
                            raise AssertionError(f"Expected duplicate pair missing at {video}:{frame}")
                        expected = suppressed_by_frame[frame]
                        duplicate, keeper = from_rows[0], to_rows[0]
                        if (duplicate.get("class"), duplicate.get("xyxy"), duplicate.get("conf")) != (class_name, expected["xyxy"], expected.get("conf")):
                            raise AssertionError(f"Reviewed duplicate row changed at {video}:{frame}")
                        if (keeper.get("class"), keeper.get("xyxy"), keeper.get("conf")) != (class_name, expected["keeper_box"], expected.get("keeper_conf")):
                            raise AssertionError(f"Reviewed keeper row changed at {video}:{frame}")
                        rows = [r for r in rows if r is not duplicate]
                        suppressed += 1
                        changed = True
                    elif frame in remap_frames:
                        if len(from_rows) != 1 or to_rows:
                            raise AssertionError(f"Expected alternate-only row at {video}:{frame}")
                        if from_rows[0].get("class") != class_name:
                            raise AssertionError(f"Unexpected class at {video}:{frame}")
                        from_rows[0]["track_id"] = to_id
                        remapped += 1
                        changed = True
                    elif from_rows:
                        raise AssertionError(f"Unreviewed source ID row at {video}:{frame}")
                    ids = [r.get("track_id") for r in rows if r.get("track_id") is not None]
                    if len(ids) != len(set(ids)):
                        raise AssertionError(f"Duplicate track ID after repair at {video}:{frame}")
                    if changed:
                        changed_frames[video].add(frame)
                total_output += len(rows)
                if changed:
                    record["detections"] = rows
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    dst.write(line)
                total_frames += 1

    if len(list(SOURCE.glob("*.jsonl"))) != 13:
        raise AssertionError("Expected all 13 source videos")
    if (total_frames, total_input, total_output, remapped, suppressed) != (
        EXPECTED_FRAMES, EXPECTED_INPUT_BOXES, EXPECTED_INPUT_BOXES - EXPECTED_SUPPRESSED,
        EXPECTED_REMAPPED, EXPECTED_SUPPRESSED,
    ):
        raise AssertionError({"frames": total_frames, "input": total_input, "output": total_output,
                              "remapped": remapped, "suppressed": suppressed})
    for video, pair in pair_by_video.items():
        expected = {int(f) for f in pair["remapped_frames"]} | {int(x["frame"]) for x in pair["suppressed_rows"]}
        if changed_frames[video] != expected:
            raise AssertionError(f"Unexpected changed-frame set for {video}")

    checked_frames = checked_changed = 0
    for source_path in sorted(SOURCE.glob("*.jsonl")):
        video = source_path.stem
        pair = pair_by_video.get(video)
        with source_path.open("rb") as src, (OUTPUT / source_path.name).open("rb") as dst:
            for frame, (before_line, after_line) in enumerate(zip(src, dst)):
                if before_line != after_line:
                    if pair is None or frame not in changed_frames[video]:
                        raise AssertionError(f"Unexpected byte change at {video}:{frame}")
                    before, after = json.loads(before_line), json.loads(after_line)
                    expected_rows = []
                    suppressed_rows = {int(x["frame"]): x for x in pair["suppressed_rows"]}
                    for row in before["detections"]:
                        if frame in suppressed_rows and row.get("track_id") == pair["from_track_id"]:
                            expected = suppressed_rows[frame]
                            if row.get("xyxy") != expected["xyxy"] or row.get("conf") != expected.get("conf"):
                                raise AssertionError(f"Suppressed-row reconstruction mismatch at {video}:{frame}")
                            continue
                        if frame in pair["remapped_frames"] and row.get("track_id") == pair["from_track_id"]:
                            row = dict(row)
                            row["track_id"] = pair["to_track_id"]
                        expected_rows.append(row)
                    if before.get("canonical_frame_index") != after.get("canonical_frame_index") or expected_rows != after.get("detections"):
                        raise AssertionError(f"Independent reconstruction mismatch at {video}:{frame}")
                    checked_changed += 1
                checked_frames += 1
    if checked_frames != EXPECTED_FRAMES or checked_changed != EXPECTED_REMAPPED + EXPECTED_SUPPRESSED:
        raise AssertionError({"checked_frames": checked_frames, "checked_changed": checked_changed})

    audit = {
        "status": "passed",
        "version": 232,
        "parent_version": 231,
        "repair": "merge_two_cross_checked_person_identity_fragments_and_remove_only_duplicate_rows",
        "merges": [
            {"video": p["video"], "class": p["class"], "from_track_id": p["from_track_id"],
             "to_track_id": p["to_track_id"], "remapped_observations": p["remapped_observations"],
             "duplicate_rows_removed": len(p["suppressed_rows"]),
             "suppressed_frames": [x["frame"] for x in p["suppressed_rows"]]}
            for p in pairs
        ],
        "counts": {"videos": 13, "frames": total_frames, "input_boxes": total_input, "output_boxes": total_output},
        "changed_frames_by_video": {v: sorted(frames) for v, frames in changed_frames.items() if frames},
        "independent_reconstruction": {"status": "passed", "frames_checked": checked_frames, "changed_frames_checked": checked_changed},
        "decision_file": str(DECISION.relative_to(PROJECT)),
        "checks": [
            "V231 integrity passed before repair",
            "both merged IDs were reviewed over their complete lifetimes and independently cross-checked",
            "HUST001 suppresses only the nine overlapping partial duplicate rows; f697 is a single old-ID row remapped to the continuous target",
            "no duplicate track IDs remain in any changed frame",
            "all untouched frames are byte-identical and every changed frame reconstructs from exact decision fingerprints",
        ],
        "notes": "Conservative cleaned pseudo-labels, not ground truth. All other R27 pairs remain unchanged.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "frames": total_frames, "input_boxes": total_input,
                      "output_boxes": total_output, "remapped": remapped, "suppressed": suppressed,
                      "output": str(OUTPUT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
