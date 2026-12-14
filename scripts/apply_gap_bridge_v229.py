"""Apply the one cross-checked V229 motorcycle reacquisition repair."""

import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v229"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v230"
DECISION = ROOT / "gap_redetection_review" / "gap_bridge_decision_v229.json"
VIDEO = "hust_002"
OLD_ID = 6073
ALT_ID = 7645
EXPECTED_FRAMES = 26_667
EXPECTED_INPUT_BOXES = 2_162_218
EXPECTED_REMAPPED = 32
EXPECTED_SUPPRESSED = 23


def exact_row(row, expected):
    return all(row.get(key) == expected.get(key) for key in ("class", "conf", "xyxy", "track_id"))


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    source_audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if source_audit.get("status") != "passed" or source_audit.get("version") != 229:
        raise AssertionError("V229 source integrity must pass before applying the merge")
    decision = json.loads(DECISION.read_text(encoding="utf-8"))
    if decision.get("target_label_version") != 230 or decision.get("labels_updated") is not False:
        raise AssertionError("Expected a pre-apply V230 decision")
    remaps = [x for x in decision.get("applied_remaps", []) if x.get("video") == VIDEO]
    if len(remaps) != 1 or (remaps[0].get("from_track_id"), remaps[0].get("to_track_id")) != (ALT_ID, OLD_ID):
        raise AssertionError("Expected only the reviewed HUST002 motorcycle merge")
    pair = remaps[0]
    suppress_by_frame = {int(x["frame"]): x for x in pair["suppressed_alternate_rows"]}
    alt_only = set(int(f) for f in pair["alternate_only_frames"])
    overlap = set(int(f) for f in pair["overlap_frames"])
    if len(suppress_by_frame) != EXPECTED_SUPPRESSED or set(suppress_by_frame) != overlap or len(alt_only) != EXPECTED_REMAPPED or alt_only & overlap:
        raise AssertionError("Decision row fingerprints/frame partitions are inconsistent")

    paths = sorted(SOURCE.glob("*.jsonl"))
    if len(paths) != 13:
        raise AssertionError(f"Expected 13 videos, got {len(paths)}")
    OUTPUT.mkdir(parents=True)
    frames = input_boxes = output_boxes = remapped = suppressed = 0
    changed_frames = []
    removed_details = []
    remapped_frames = []
    for source_path in paths:
        output_path = OUTPUT / source_path.name
        with source_path.open(encoding="utf-8") as src, output_path.open("w", encoding="utf-8", newline="\n") as dst:
            for frame_index, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame_index:
                    raise AssertionError(f"Noncanonical frame {source_path.stem}:{frame_index}")
                rows = record["detections"]
                input_boxes += len(rows)
                changed = False
                if source_path.stem == VIDEO:
                    old_rows = [r for r in rows if r.get("track_id") == OLD_ID]
                    alt_rows = [r for r in rows if r.get("track_id") == ALT_ID]
                    if len(old_rows) > 1 or len(alt_rows) > 1:
                        raise AssertionError(f"Repeated source ID at {VIDEO}:{frame_index}")
                    if old_rows and alt_rows:
                        if frame_index not in overlap or frame_index not in suppress_by_frame:
                            raise AssertionError(f"Unexpected simultaneous observations at f{frame_index}")
                        alternate = alt_rows[0]
                        expected = suppress_by_frame[frame_index]
                        if alternate.get("track_id") != ALT_ID or not exact_row(alternate, expected):
                            raise AssertionError(f"Alternate row changed at overlap f{frame_index}")
                        keeper = old_rows[0]
                        if keeper.get("class") != "motorcycle" or keeper.get("xyxy") != expected.get("keeper_box") or keeper.get("conf") != expected.get("keeper_conf"):
                            raise AssertionError(f"Keeper row changed at overlap f{frame_index}")
                        rows = [r for r in rows if r is not alternate]
                        suppressed += 1
                        removed_details.append({"frame": frame_index, "class": alternate["class"], "track_id": ALT_ID, "xyxy": alternate["xyxy"], "conf": alternate.get("conf")})
                        changed = True
                    elif alt_rows:
                        if frame_index not in alt_only:
                            raise AssertionError(f"Unexpected alternate-only row at f{frame_index}")
                        alternate = alt_rows[0]
                        if alternate.get("class") != "motorcycle":
                            raise AssertionError(f"Unexpected alternate class at f{frame_index}")
                        alternate["track_id"] = OLD_ID
                        remapped += 1
                        remapped_frames.append(frame_index)
                        changed = True
                    elif frame_index in overlap or frame_index in alt_only:
                        raise AssertionError(f"Expected alternate observation missing at f{frame_index}")
                    ids = [r.get("track_id") for r in rows if r.get("track_id") is not None]
                    if len(ids) != len(set(ids)):
                        raise AssertionError(f"Duplicate track ID in {VIDEO}:{frame_index} after repair")
                    if changed:
                        changed_frames.append(frame_index)
                output_boxes += len(rows)
                if changed:
                    record["detections"] = rows
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    dst.write(line)
                frames += 1
    if (frames, input_boxes, output_boxes, remapped, suppressed) != (
        EXPECTED_FRAMES, EXPECTED_INPUT_BOXES, EXPECTED_INPUT_BOXES - EXPECTED_SUPPRESSED, EXPECTED_REMAPPED, EXPECTED_SUPPRESSED
    ):
        raise AssertionError({"frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes, "remapped": remapped, "suppressed": suppressed})
    if set(changed_frames) != alt_only | overlap or set(remapped_frames) != alt_only or set(x["frame"] for x in removed_details) != overlap:
        raise AssertionError("Changed-frame partition differs from the reviewed decision")

    # Independent line-level reconstruction: untouched frames must be byte-identical;
    # only the reviewed alternate rows may differ on the 55 changed frames.
    checked_frames = 0
    for source_path in paths:
        with source_path.open("rb") as src, (OUTPUT / source_path.name).open("rb") as dst:
            for frame_index, (before_line, after_line) in enumerate(zip(src, dst)):
                if before_line != after_line:
                    if source_path.stem != VIDEO or frame_index not in alt_only | overlap:
                        raise AssertionError(f"Unexpected changed row at {source_path.stem}:{frame_index}")
                    before, after = json.loads(before_line), json.loads(after_line)
                    if before.get("canonical_frame_index") != after.get("canonical_frame_index"):
                        raise AssertionError(f"Frame metadata changed at {VIDEO}:{frame_index}")
                    expected_rows = list(before["detections"])
                    if frame_index in overlap:
                        expected = suppress_by_frame[frame_index]
                        hits = [r for r in expected_rows if r.get("track_id") == ALT_ID and exact_row(r, expected)]
                        if len(hits) != 1:
                            raise AssertionError(f"Cannot independently reconstruct suppressed row at f{frame_index}")
                        expected_rows = [r for r in expected_rows if r is not hits[0]]
                    else:
                        hits = [r for r in expected_rows if r.get("track_id") == ALT_ID]
                        if len(hits) != 1:
                            raise AssertionError(f"Cannot independently reconstruct remapped row at f{frame_index}")
                        row = dict(hits[0])
                        row["track_id"] = OLD_ID
                        expected_rows[expected_rows.index(hits[0])] = row
                    if expected_rows != after["detections"]:
                        raise AssertionError(f"Independent reconstruction mismatch at {VIDEO}:{frame_index}")
                checked_frames += 1
    if checked_frames != EXPECTED_FRAMES:
        raise AssertionError(f"Independent reconstruction checked {checked_frames} frames")

    audit = {
        "status": "passed",
        "version": 230,
        "parent_version": 229,
        "repair": "merge_same_motorcycle_track_after_partial_reacquisition",
        "video": VIDEO,
        "class": "motorcycle",
        "from_track_id": ALT_ID,
        "to_track_id": OLD_ID,
        "remapped_observations": remapped,
        "duplicate_rows_removed": suppressed,
        "duplicate_details": removed_details,
        "changed_frames": len(changed_frames),
        "changed_frame_ranges": [min(changed_frames), max(changed_frames)],
        "counts": {"videos": 13, "frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes},
        "independent_reconstruction": {"status": "passed", "frames_checked": checked_frames, "changed_frames_checked": len(changed_frames)},
        "decision_file": str(DECISION.relative_to(PROJECT)),
        "checks": [
            "source V229 integrity passed",
            "full lifetimes and all 23 same-frame overlaps were checked against the cross-reviewed R26 decision",
            "only the 32 alternate-only observations were remapped to ID6073",
            "only the 23 visually reviewed narrower alternate rows were suppressed where the broader ID6073 row exists",
            "all untouched frames are byte-identical; all other rows and metadata reconstruct exactly",
            "no duplicate track IDs remain in any changed frame",
        ],
        "notes": "Conservative pseudo-label identity repair, not ground truth. Other R26 pairs are preserved.",
    }
    (OUTPUT / "integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "frames": frames, "input_boxes": input_boxes, "output_boxes": output_boxes, "remapped": remapped, "suppressed": suppressed, "output": str(OUTPUT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
