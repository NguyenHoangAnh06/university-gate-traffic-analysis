"""Add the template-confirmed car observation in HUCE_003 to V97."""

import json
from collections import Counter
from pathlib import Path

from audit_vehicle_observation_gaps import ROOT, matching_rows


SOURCE = ROOT / "botsort_by_class_60_repaired_v96"
DEST = ROOT / "botsort_by_class_60_repaired_v97"
TEMP = ROOT / "botsort_by_class_60_repaired_v97.build1"
REVIEW = ROOT / "gap_redetection_review"
PROPOSALS = REVIEW / "observation_template_review_v95/candidates.json"
EXPECTED_FRAMES = 26_667
EXPECTED_BOXES = 2_174_346


def main():
    if DEST.exists() or TEMP.exists():
        raise FileExistsError(f"Refusing to overwrite {DEST} or {TEMP}")
    candidates = json.loads(PROPOSALS.read_text(encoding="utf-8"))["huce_003"]
    if len(candidates) != 1:
        raise ValueError(f"Expected one template candidate, got {len(candidates)}")
    case = candidates[0]
    if (case["track_id"], case["class"], case["left"], case["right"]) != (140, "car", 154, 156):
        raise ValueError("Unexpected template candidate")
    observation = case["observations"]
    if len(observation) != 1 or observation[0]["frame"] != 155:
        raise ValueError("Template candidate does not cover exactly frame 155")
    scores = observation[0]["image_scores"]
    if min(scores) < .90:
        raise ValueError(f"Template scores below threshold: {scores}")

    TEMP.mkdir()
    totals = Counter()
    proposal = observation[0]["chosen"]["xyxy"]
    for source_path in sorted(SOURCE.glob("*.jsonl")):
        target_path = TEMP / source_path.name
        with source_path.open(encoding="utf-8") as src, target_path.open(
                "w", encoding="utf-8", newline="\n") as dst:
            for frame_index, line in enumerate(src):
                frame = json.loads(line)
                if int(frame["canonical_frame_index"]) != frame_index:
                    raise ValueError(f"Frame order mismatch: {source_path.stem}:{frame_index}")
                rows = frame["detections"]
                before = len(rows)
                if source_path.stem == "huce_003" and frame_index == 155:
                    ids = {row["track_id"]: row for row in rows if row.get("track_id") is not None}
                    if len(ids) != sum(row.get("track_id") is not None for row in rows):
                        raise ValueError("Duplicate track IDs at target frame")
                    if 140 in ids:
                        raise ValueError("Target track already present at frame 155")
                    state, _ = matching_rows(proposal, "car", enumerate(rows))
                    if state != "no_detection":
                        raise ValueError(f"Template proposal conflicts with an existing box: {state}")
                    box = {
                        "class": "car", "raw_label": "car", "conf": min(a["conf"] for a in case["anchors"]),
                        "xyxy": proposal, "track_id": 140,
                        "confidence_source": "neighboring_detector_boxes",
                        "track_repair": "reviewed_bidirectional_template",
                    }
                    rows.append(box)
                    totals["recovered_boxes"] += 1
                    totals["after_boxes"] += len(rows)
                    dst.write(json.dumps(frame, separators=(",", ":"), ensure_ascii=False) + "\n")
                else:
                    totals["after_boxes"] += before
                    dst.write(line if line.endswith("\n") else line + "\n")
                totals["frames"] += 1
                totals["before_boxes"] += before

    if totals["frames"] != EXPECTED_FRAMES or totals["before_boxes"] != EXPECTED_BOXES:
        raise ValueError(f"Unexpected V96 size: {dict(totals)}")
    if totals["recovered_boxes"] != 1 or totals["after_boxes"] != EXPECTED_BOXES + 1:
        raise ValueError(f"Unexpected recovery totals: {dict(totals)}")
    report = {
        "version": 97,
        "parent_version": 96,
        "status": "pseudo_label_gap_recovery",
        "video": "huce_003",
        "track_id": 140,
        "frame": 155,
        "class": "car",
        "xyxy": proposal,
        "evidence": {
            "method": "two-anchor template matching with unique peaks and matching trajectory",
            "scores": scores,
            "anchors": case["anchors"],
            "review_image": "gap_redetection_review/observation_template_review_v95/huce_003_track140_hires/context_154_156_enlarged.jpg",
        },
        "counts": dict(totals),
        "notes": "The exact sampled frame was visually inspected. The visible car front is partly occluded; no competing vehicle box overlaps the proposal. All other V96 annotations are unchanged.",
    }
    (TEMP / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (TEMP / "huce_003_gap_recovery_v97.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    TEMP.rename(DEST)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
