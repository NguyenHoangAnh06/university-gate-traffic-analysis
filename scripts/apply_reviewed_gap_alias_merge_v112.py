"""Merge a visually confirmed intermittent car ID into its longer alias."""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "review" / "tracker_all13"
SOURCE = ROOT / "botsort_by_class_60_repaired_v111"
OUTPUT = ROOT / "botsort_by_class_60_repaired_v112"
STAGING = ROOT / "botsort_by_class_60_repaired_v112.partial"
DECISION = ROOT / "gap_redetection_review" / "alias_merge_v111_review.json"


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2-x1) * max(0.0, y2-y1)
    aa = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
    bb = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
    return inter / max(aa+bb-inter, 1e-9)


def expected_after(before, spec, frame):
    rows = before["detections"]
    alias = [r for r in rows if r.get("track_id") == spec["alias_id"]]
    canonical = [r for r in rows if r.get("track_id") == spec["canonical_id"]]
    if not alias:
        return copy.deepcopy(before), None
    if len(alias) != 1 or len(canonical) > 1:
        raise AssertionError(f"Repeated pair ID at {spec['video']}:{frame}")
    alias_row = alias[0]
    if alias_row.get("class") != spec["class"]:
        raise AssertionError(f"Unexpected alias class at frame {frame}")
    if canonical:
        canonical_row = canonical[0]
        if canonical_row.get("class") != spec["class"]:
            raise AssertionError(f"Unexpected canonical class at frame {frame}")
        overlap = iou(alias_row["xyxy"], canonical_row["xyxy"])
        if overlap < spec["minimum_duplicate_iou"]:
            raise AssertionError(f"Insufficient duplicate IoU {overlap:.4f} at frame {frame}")
        # Keep the more confident of two visually verified boxes; ties favor the longer ID.
        winner = alias_row if float(alias_row["conf"]) > float(canonical_row["conf"]) else canonical_row
        out = copy.deepcopy(before)
        out["detections"] = []
        for row in rows:
            if row is alias_row or row is canonical_row:
                if row is winner:
                    kept = copy.deepcopy(row)
                    kept["track_id"] = spec["canonical_id"]
                    out["detections"].append(kept)
            else:
                out["detections"].append(copy.deepcopy(row))
        return out, {"frame": frame, "iou": round(overlap, 4), "winner_source_id": winner["track_id"],
                     "winner_conf": winner["conf"], "alias_conf": alias_row["conf"],
                     "canonical_conf": canonical_row["conf"], "duplicate_removed": True}
    out = copy.deepcopy(before)
    for row in out["detections"]:
        if row.get("track_id") == spec["alias_id"]:
            row["track_id"] = spec["canonical_id"]
    return out, {"frame": frame, "duplicate_removed": False, "alias_remapped": True}


def main():
    if OUTPUT.exists() or STAGING.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT} or {STAGING}")
    decision = json.loads(DECISION.read_text(encoding="utf-8"))
    if (decision["source_version"], decision["target_version"]) != (111, 112):
        raise AssertionError("Decision file has incorrect version pair")
    specs = {s["video"]: s for s in decision["merges"]}
    if len(specs) != 1:
        raise AssertionError("Expected exactly one reviewed merge")
    spec = specs["vutm_001"]
    assert (spec["class"], spec["canonical_id"], spec["alias_id"]) == ("car", 130, 734)
    expected_alias_frames = set(spec["alias_frames"])
    expected_co_frames = set(spec["co_present_duplicate_frames"])
    if len(expected_alias_frames) != 48 or len(expected_co_frames) != 27:
        raise AssertionError("Reviewed frame scope changed")
    source_files = sorted(SOURCE.glob("*.jsonl"))
    if len(source_files) != 13:
        raise AssertionError(f"Expected 13 videos, found {len(source_files)}")
    STAGING.mkdir()
    videos = frames = input_boxes = output_boxes = 0
    remapped = removed = 0
    observed_alias = set()
    co_details = []
    changed_frames = []
    for src_path in source_files:
        video = src_path.stem
        videos += 1
        active = spec if video == "vutm_001" else None
        with src_path.open(encoding="utf-8") as src, (STAGING/src_path.name).open("w",encoding="utf-8",newline="\n") as dst:
            for frame, line in enumerate(src):
                before = json.loads(line)
                if int(before.get("canonical_frame_index", -1)) != frame:
                    raise AssertionError(f"Noncanonical frame at {video}:{frame}")
                input_boxes += len(before["detections"])
                if active:
                    alias_rows = [r for r in before["detections"] if r.get("track_id") == active["alias_id"]]
                    if alias_rows:
                        observed_alias.add(frame)
                        expected, detail = expected_after(before, active, frame)
                        if detail and detail.get("duplicate_removed"):
                            removed += 1
                            if detail.get("winner_source_id") == active["alias_id"]:
                                remapped += 1
                            co_details.append(detail)
                        elif detail and detail.get("alias_remapped"):
                            remapped += 1
                        elif detail and detail.get("winner_source_id") == active["alias_id"]:
                            remapped += 1
                        if expected != before:
                            changed_frames.append(frame)
                    else:
                        expected = copy.deepcopy(before)
                else:
                    expected = copy.deepcopy(before)
                ids = [r.get("track_id") for r in expected["detections"] if r.get("track_id") is not None]
                if len(ids) != len(set(ids)):
                    raise AssertionError(f"Duplicate tracked ID at {video}:{frame}")
                output_boxes += len(expected["detections"])
                frames += 1
                dst.write(json.dumps(expected,ensure_ascii=False,separators=(",",":"))+"\n")
            if src.readline(): raise AssertionError(f"Unread tail in {video}")
    if observed_alias != expected_alias_frames:
        raise AssertionError(f"Alias frame mismatch: expected {sorted(expected_alias_frames)}, observed {sorted(observed_alias)}")
    if {x["frame"] for x in co_details} != expected_co_frames:
        raise AssertionError("Co-present duplicate frames do not match review")
    min_iou = min(x["iou"] for x in co_details)
    max_iou = max(x["iou"] for x in co_details)
    if min_iou < spec["minimum_duplicate_iou"] or (videos,frames,input_boxes,output_boxes)!=(13,26667,2172961,2172934):
        raise AssertionError("Unexpected V112 totals/duplicate geometry")
    if removed != 27 or remapped != 34 or len(changed_frames) != 48:
        raise AssertionError(f"Unexpected changes: {removed=} {remapped=} changed={len(changed_frames)}")
    audit={"status":"passed","version":112,"parent_version":111,"videos":videos,"frames":frames,
           "input_boxes":input_boxes,"output_boxes":output_boxes,"alias_rows_remapped":remapped,
           "duplicate_observations_removed":removed,"alias_frames_changed":len(changed_frames),
           "co_present_duplicate_iou":{"count":len(co_details),"min":min_iou,"max":max_iou},
           "decision":decision,"co_present_resolution":co_details,
           "checks":["all 13 videos and 26,667 canonical frame mappings retained",
                     "only VUTM_001 IDs 734 and 130 changed on the reviewed 48 alias frames",
                     "all 27 co-present pair rows meet the visually reviewed duplicate IoU threshold",
                     "one higher-confidence pair detection retained per co-present frame; ties favor ID 130",
                     "all ID 734-only frames remapped to ID 130",
                     "no duplicate tracked ID remains in any frame",
                     "all unrelated annotations and ordering remain unchanged"],
           "evidence":["gap_redetection_review/internal_gap_visual_review_v111_round2/vutm_001_734_130_context.jpg",
                       "gap_redetection_review/internal_gap_visual_review_v111_round2/coexistence_check/vutm_001_coexist_1.jpg"],
           "human_review_required":True}
    payload=json.dumps(audit,ensure_ascii=False,indent=2)
    (STAGING/"audit.json").write_text(payload,encoding="utf-8")
    (STAGING/"integrity_audit.json").write_text(payload,encoding="utf-8")
    STAGING.replace(OUTPUT)
    print(json.dumps({k:audit[k] for k in ("status","version","videos","frames","input_boxes","output_boxes","alias_rows_remapped","duplicate_observations_removed","co_present_duplicate_iou")},indent=2))

if __name__=="__main__":main()
