"""Consolidate reviewed VUTM001 car/truck/bus hypotheses for one moving van."""

import copy
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v198"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v199"
STAGING = ROOT / "botsort_by_class_60_repaired_v199.partial"
VIDEO = "vutm_001"
TRACK_ID = 152


def find_one(rows, predicate, context):
    matches = [row for row in rows if predicate(row)]
    if len(matches) != 1:
        raise AssertionError(f"Expected exactly one {context}, found {len(matches)}")
    return matches[0]


def box_is(row, box):
    return row.get("xyxy") == box


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError("V199 output/staging already exists; refusing to overwrite")
    audit = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "passed" or audit.get("version") != 198:
        raise AssertionError("V198 source integrity must pass")

    files = sorted(SOURCE.glob("*.jsonl"))
    if len(files) != 13:
        raise AssertionError(f"Expected 13 videos, found {len(files)}")
    input_frames = input_boxes = output_boxes = removed = relinked = relabeled = 0
    changed_pairs = []

    STAGING.mkdir()
    for path in files:
        video = path.stem
        with path.open(encoding="utf-8") as src, (STAGING / path.name).open(
            "w", encoding="utf-8", newline="\n"
        ) as dst:
            for frame_index, line in enumerate(src):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame_index:
                    raise AssertionError(f"Noncanonical frame {video}:{frame_index}")
                input_frames += 1
                rows = record["detections"]
                input_boxes += len(rows)
                changed = False

                if video == VIDEO and frame_index == 55:
                    bus = find_one(
                        rows,
                        lambda d: d.get("class") == "bus"
                        and d.get("track_id") is None
                        and box_is(d, [1844.0, 289.5, 1920.0, 392.5]),
                        "f55 bus hypothesis for the passenger van",
                    )
                    bus["class"] = "car"
                    bus["track_id"] = TRACK_ID
                    relabeled += 1
                    relinked += 1
                    changed = True

                if video == VIDEO and frame_index == 56:
                    duplicate = find_one(
                        rows,
                        lambda d: d.get("class") == "truck"
                        and d.get("track_id") is None
                        and box_is(d, [1846.0, 283.0, 1920.0, 384.5]),
                        "f56 untracked truck duplicate",
                    )
                    rows.remove(duplicate)
                    removed += 1
                    changed = True

                if video == VIDEO and 57 <= frame_index <= 60:
                    duplicate = find_one(
                        rows,
                        lambda d: d.get("class") == "truck" and d.get("track_id") == 52,
                        f"f{frame_index} truck ID52 duplicate",
                    )
                    car = find_one(
                        rows,
                        lambda d: d.get("class") == "car" and d.get("track_id") == TRACK_ID,
                        f"f{frame_index} car ID152 keeper",
                    )
                    # Require near-identical boxes before removing the duplicate.
                    a, b = duplicate["xyxy"], car["xyxy"]
                    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
                        0.0, min(a[3], b[3]) - max(a[1], b[1])
                    )
                    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
                    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
                    iou = intersection / max(area_a + area_b - intersection, 1e-9)
                    if iou < 0.95:
                        raise AssertionError(f"Unexpected duplicate IoU at f{frame_index}: {iou}")
                    rows.remove(duplicate)
                    removed += 1
                    changed = True

                if video == VIDEO and frame_index == 61:
                    truck = find_one(
                        rows,
                        lambda d: d.get("class") == "truck" and d.get("track_id") == 52
                        and box_is(d, [1858.0, 283.5, 1900.0, 355.5]),
                        "f61 truck ID52 duplicate",
                    )
                    car = find_one(
                        rows,
                        lambda d: d.get("class") == "car" and d.get("track_id") is None
                        and box_is(d, [1858.0, 283.5, 1900.0, 355.5]),
                        "f61 untracked car keeper",
                    )
                    rows.remove(truck)
                    car["track_id"] = TRACK_ID
                    removed += 1
                    relinked += 1
                    changed = True

                if video == VIDEO and frame_index == 62:
                    car = find_one(
                        rows,
                        lambda d: d.get("class") == "car" and d.get("track_id") is None
                        and box_is(d, [1862.0, 280.0, 1886.0, 348.0]),
                        "f62 partially occluded continuation of the van",
                    )
                    car["track_id"] = TRACK_ID
                    relinked += 1
                    changed = True

                # The consolidated vehicle now has one continuous car ID through f62.
                if video == VIDEO and 51 <= frame_index <= 62:
                    matches = [d for d in rows if d.get("track_id") == TRACK_ID]
                    if len(matches) != 1 or matches[0].get("class") != "car":
                        raise AssertionError(f"ID152 is not a single car row at f{frame_index}: {matches}")
                    if matches[0].get("raw_label") not in {"car", "bus"}:
                        raise AssertionError(f"Unexpected raw class provenance at f{frame_index}")
                if video == VIDEO and any(d.get("track_id") == 52 for d in rows):
                    if 57 <= frame_index <= 61:
                        raise AssertionError(f"Superseded duplicate truck ID52 remains at f{frame_index}")

                output_boxes += len(rows)
                if changed:
                    changed_pairs.append((video, frame_index))
                    dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                else:
                    dst.write(line)

    expected = {
        "input_frames": 26667,
        "input_boxes": 2163081,
        "output_boxes": 2163075,
        "removed_rows": 6,
        "relinked_rows": 3,
        "relabeled_rows": 1,
        "changed_frame_pairs": 8,
    }
    actual = {
        "input_frames": input_frames,
        "input_boxes": input_boxes,
        "output_boxes": output_boxes,
        "removed_rows": removed,
        "relinked_rows": relinked,
        "relabeled_rows": relabeled,
        "changed_frame_pairs": len(changed_pairs),
    }
    if actual != expected:
        raise AssertionError(f"V199 totals differ: {actual}")

    # Independently reconstruct every output frame from V198 and the exact edits.
    checked_frames = checked_boxes = 0
    for source_path in files:
        video = source_path.stem
        with source_path.open(encoding="utf-8") as src, (STAGING / source_path.name).open(encoding="utf-8") as dst:
            for frame_index, (before_line, after_line) in enumerate(zip(src, dst)):
                before = json.loads(before_line)
                after = json.loads(after_line)
                if video == VIDEO and 51 <= frame_index <= 62:
                    keeper = next((d for d in before["detections"] if d.get("track_id") == TRACK_ID), None)
                    if frame_index == 55:
                        keeper = next(d for d in before["detections"] if d.get("class") == "bus" and d.get("track_id") is None and d.get("xyxy") == [1844.0, 289.5, 1920.0, 392.5])
                    if frame_index == 61:
                        keeper = next(d for d in before["detections"] if d.get("class") == "car" and d.get("track_id") is None and d.get("xyxy") == [1858.0, 283.5, 1900.0, 355.5])
                    if frame_index == 62:
                        keeper = next(d for d in before["detections"] if d.get("class") == "car" and d.get("track_id") is None and d.get("xyxy") == [1862.0, 280.0, 1886.0, 348.0])
                    expected_rows = []
                    for row in before["detections"]:
                        is_duplicate = (
                            (frame_index == 56 and row.get("class") == "truck" and row.get("track_id") is None and row.get("xyxy") == [1846.0, 283.0, 1920.0, 384.5])
                            or (57 <= frame_index <= 60 and row.get("class") == "truck" and row.get("track_id") == 52)
                            or (frame_index == 61 and row.get("class") == "truck" and row.get("track_id") == 52)
                        )
                        if is_duplicate:
                            continue
                        copy_row = copy.deepcopy(row)
                        if keeper is row:
                            copy_row["class"] = "car"
                            copy_row["track_id"] = TRACK_ID
                        expected_rows.append(copy_row)
                    if expected_rows != after["detections"]:
                        raise AssertionError(f"Independent reconstruction failed at {video}:{frame_index}")
                elif before != after:
                    raise AssertionError(f"Unapproved frame mutation at {video}:{frame_index}")
                checked_frames += 1
                checked_boxes += len(after["detections"])
            if src.readline() or dst.readline():
                raise AssertionError(f"Frame count changed for {video}")
    if (checked_frames, checked_boxes) != (26667, output_boxes):
        raise AssertionError("Independent reconstruction totals failed")

    audit_out = {
        "status": "passed",
        "version": 199,
        "parent_version": 198,
        "videos": 13,
        "frames": input_frames,
        "input_boxes": input_boxes,
        "output_boxes": output_boxes,
        "removed_rows": removed,
        "relinked_rows": relinked,
        "relabeled_rows": relabeled,
        "changed_video_frame_pairs": len(changed_pairs),
        "vehicle_track": {
            "video": VIDEO,
            "track_id": TRACK_ID,
            "canonical_class": "car",
            "frames": list(range(51, 63)),
            "basis": "Passenger-style van/MPV: side/rear passenger windows and no identifiable cargo body; the project plan places MPVs in car.",
        },
        "checks": [
            "only the exact reviewed VUTM001 bus/truck/car duplicate rows and track links changed",
            "the 12-frame passenger-van trajectory is represented once as car ID152",
            "the f62 edge-occluded continuation is linked by adjacent-frame box motion; no competing vehicle occupies the ROI",
            "all 13 videos and 26,667 canonical frames were retained",
            "independent frame-by-frame reconstruction from V198 passed",
        ],
    }
    (STAGING / "audit.json").write_text(json.dumps(audit_out, ensure_ascii=False, indent=2), encoding="utf-8")
    (STAGING / "integrity_audit.json").write_text(json.dumps(audit_out, ensure_ascii=False, indent=2), encoding="utf-8")
    STAGING.rename(OUTPUT)

    decision = {
        "source_label_version": 198,
        "target_label_version": 199,
        "review_batch": "untracked_short_cross_class_review_v200_batch1 plus temporal context f51-f62",
        "reviewer_adjudication": "Three independent reviewers agree these are duplicate hypotheses for one moving passenger-style van/MPV; root adjudication uses car ID152 as the single trajectory.",
        "exact_changes": [
            {"frame": 55, "action": "relabel_and_link", "source_class": "bus", "target_class": "car", "track_id": 152, "reason": "low-confidence bus row is the same van between adjacent car ID152 observations"},
            {"frame": 56, "action": "remove", "class": "truck", "track_id": None, "reason": "near-exact duplicate of car ID152"},
            {"frames": [57, 58, 59, 60], "action": "remove", "class": "truck", "track_id": 52, "reason": "co-frame IoU >=0.95 with the same car ID152 passenger van"},
            {"frame": 61, "action": "remove_duplicate_and_link_keeper", "removed_class": "truck", "removed_track_id": 52, "keeper_class": "car", "track_id": 152, "reason": "exact same-box duplicate; preserve the higher-confidence car row and continue ID152"},
            {"frame": 62, "action": "link_track_id", "class": "car", "track_id": 152, "reason": "adjacent-frame vehicle box narrows behind the pier; no competing car in the ROI"},
        ],
        "review_notes": [
            "The vehicle is real and moving; the correction removes duplicate hypotheses, not the object.",
            "Earlier V193 restored truck ID52 correctly as a real vehicle. This adjudication supersedes that separate track representation because it duplicates the longer car ID152 trajectory.",
            "raw_label is retained on relabeled rows as provenance for the original detector class.",
        ],
        "integrity_audit": audit_out,
    }
    (GAP / "sparse_cross_class_decision_v199.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit_out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
