"""Build exact V169 removals/remap from the V168 cross-reviewed short-track audit."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v167"
REVIEW = ROOT / "gap_redetection_review" / "short_track_noise_review_v168_batch1"
OUT = ROOT / "gap_redetection_review" / "short_track_noise_decision_v169.json"
PATCH_FRAMES = (672, 673, 674, 675, 676, 679, 680, 681, 683, 684, 685, 686, 687, 705)
PATCH_REFERENCE = [57.8, 501.5, 87.6, 523.5]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, aa + ab - inter)


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    outcomes = json.loads((REVIEW / "review_outcomes.json").read_text(encoding="utf-8"))
    if outcomes.get("source_version") != 167 or outcomes.get("reviewed_tracks") != 20:
        raise AssertionError("V168 review outcomes are missing or have the wrong source version")
    by_index = {int(row["review_index"]): row for row in outcomes["reviewed"]}

    suppressions = []
    changed = set()
    input_boxes = frame_count = 0
    for path in sorted(SOURCE.glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for frame, line in enumerate(handle):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame {path.stem}:{frame}")
                frame_count += 1
                input_boxes += len(record["detections"])
                rows = record["detections"]
                if path.stem == "neu_001" and frame in PATCH_FRAMES:
                    matches = [row for row in rows if row.get("class") == "car"
                               and iou(row["xyxy"], PATCH_REFERENCE) >= (0.40 if frame == 705 else 0.55)]
                    if len(matches) != 1:
                        raise AssertionError(f"Expected one reviewed fixed-patch car at neu_001:{frame}, found {len(matches)}")
                    row = matches[0]
                    suppressions.append({
                        "video": path.stem, "frame": frame, "class": row["class"],
                        "track_id": row.get("track_id"), "exact_xyxy": row["xyxy"],
                        "reason": by_index[10]["evidence"],
                    })
                    changed.add((path.stem, frame))
                if path.stem == "neu_002" and frame == 665:
                    row = by_index[19]
                    matches = [d for d in rows if d.get("track_id") == row["track_id"]
                               and d.get("class") == row["class"]]
                    if len(matches) != 1:
                        raise AssertionError("Expected exact NEU002 truck ID82 duplicate")
                    d = matches[0]
                    suppressions.append({
                        "video": path.stem, "frame": frame, "class": row["class"],
                        "track_id": row["track_id"], "exact_xyxy": d["xyxy"],
                        "reason": row["evidence"],
                    })
                    changed.add((path.stem, frame))

    remap_item = by_index[16]
    remaps = []
    source_file = SOURCE / "vutm_001.jsonl"
    with source_file.open(encoding="utf-8") as handle:
        for frame, line in enumerate(handle):
            if frame != 2709:
                continue
            rows = json.loads(line)["detections"]
            matches = [d for d in rows if d.get("track_id") == remap_item["track_id"]
                       and d.get("class") == remap_item["class"]]
            if len(matches) != 1:
                raise AssertionError("Expected exact VUTM001 bicycle ID1313 at frame 2709")
            row = matches[0]
            if any(d.get("track_id") == 83293 for d in rows):
                raise AssertionError("Motorcycle ID83293 already exists in frame 2709")
            remaps.append({
                "video": "vutm_001", "frame": 2709,
                "old_class": "bicycle", "old_track_id": 1313,
                "exact_xyxy": row["xyxy"],
                "new_class": "motorcycle", "new_track_id": 83293,
                "remove_fields": ["annotation_scope"],
                "reason": remap_item["evidence"],
            })
            changed.add(("vutm_001", 2709))
            break
    if len(suppressions) != 15 or len(remaps) != 1:
        raise AssertionError(f"Expected 15 suppressions and one remap, got {len(suppressions)} and {len(remaps)}")

    clear = [by_index[10], by_index[19]]
    keep = [row for row in outcomes["reviewed"] if not row["verdict"].startswith("CLEAR_")
            and not row["verdict"].startswith("REMAP_")]
    decision = {
        "source_version": 167, "target_version": 169,
        "review_batch": "short_track_noise_review_v168_batch1",
        "method": "Risk-rank 1–5-box tracks, inspect source/crop and temporal context, independently cross-review fixed-background/duplicate candidates, and preserve real objects through class/ID correction when supported.",
        "reviewed_tracks_count": 20,
        "reviewed_removals": [
            {"video": "neu_001", "track_id": 1748, "class": "car", "frames": [675, 676],
             "removed_rows_in_fixed_patch_cluster": 14, "verdict": by_index[10]["verdict"], "evidence": by_index[10]["evidence"]},
            {"video": "neu_002", "track_id": 82, "class": "truck", "frames": [665],
             "removed_rows_in_fixed_patch_cluster": 1, "verdict": by_index[19]["verdict"], "evidence": by_index[19]["evidence"]},
        ],
        "reviewed_remaps": [{
            "video": "vutm_001", "old_track_id": 1313, "old_class": "bicycle", "frames": [2709],
            "new_track_id": 83293, "new_class": "motorcycle", "verdict": by_index[16]["verdict"],
            "evidence": by_index[16]["evidence"],
        }],
        "reviewed_keep_count": len(keep), "reviewed_keep": keep,
        "reviewed_suppressions": suppressions, "reviewed_remap_operations": remaps,
        "expected_removed_rows": len(suppressions), "expected_remapped_rows": len(remaps),
        "expected_input_box_count": input_boxes, "expected_output_box_count": input_boxes - len(suppressions),
        "expected_frame_count": frame_count, "expected_changed_video_frame_pairs": len(changed),
        "held_candidates": [
            {"video": "hust_001", "track_id": 22897, "reason": "Tree-edge artifact versus occluded road-user fragment unresolved; retain."},
            {"video": "ptit_001", "track_id": 1340, "reason": "Tiny box in dense traffic overlap; retain pending clearer evidence."},
        ],
        "excluded_spatial_candidates": [
            {"video": "neu_001", "frames": [691, 692], "reason": "Nearby larger boxes move and grow; not part of the fixed-patch cluster."},
            {"video": "neu_001", "frames": [696, 704], "reason": "Displaced boxes not confirmed as the same artifact; not removed."},
        ],
    }
    OUT.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"decision": str(OUT), "reviewed_tracks": 20,
                      "removed_rows": len(suppressions), "remapped_rows": len(remaps),
                      "input_boxes": input_boxes, "output_boxes": input_boxes - len(suppressions),
                      "changed_pairs": len(changed),
                      "patch_frames": [op["frame"] for op in suppressions if op["video"] == "neu_001"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
