"""Add only the confirmed two-frame motorcycle gap in HUCE_001 to V96."""

import json
from collections import Counter
from pathlib import Path

import cv2

from audit_vehicle_observation_gaps import ROOT, matching_rows


SOURCE = ROOT / "botsort_by_class_60_repaired_v95"
DEST = ROOT / "botsort_by_class_60_repaired_v96"
TEMP = ROOT / "botsort_by_class_60_repaired_v96.build2"
REVIEW = ROOT / "gap_redetection_review"
FLOW_AUDIT = REVIEW / "observation_flow_review_v95/audit.json"
HIRES = REVIEW / "observation_flow_review_v95/huce_001_track73_hires"
EXPECTED_FRAMES = 26_667
EXPECTED_BOXES = 2_174_344


def match_anchor_to_target(source, target, box):
    x, y, u, v = map(round, box)
    left, top, right, bottom = round(x + 5), round(y + 7), round(u - 5), round(v - 7)
    template = source[top:bottom, left:right]
    if min(template.shape) < 7 or template.std() < 9:
        return None
    margin = 18
    search = target[top - margin:bottom + margin, left - margin:right + margin]
    surface = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, peak = cv2.minMaxLoc(surface)
    px, py = peak
    suppressed = surface.copy()
    gap = max(3, round(min(u - x, v - y) * .16))
    suppressed[max(0, py - gap):py + gap + 1, max(0, px - gap):px + gap + 1] = -1
    shift = (px - margin, py - margin)
    margin_score = float(score - suppressed.max())
    return {"score": round(float(score), 4), "margin": round(margin_score, 4), "shift": list(shift)}


def main():
    if DEST.exists() or TEMP.exists():
        raise FileExistsError(f"Refusing to overwrite {DEST} or {TEMP}")

    flow = json.loads(FLOW_AUDIT.read_text(encoding="utf-8"))
    candidates = flow["huce_001"]["eligible"]
    if len(candidates) != 1:
        raise ValueError(f"Expected one flow-supported case, got {len(candidates)}")
    case = candidates[0]
    if (case["track_id"], case["left"], case["right"], case["class"]) != (73, 468, 471, "motorcycle"):
        raise ValueError("Unexpected optical-flow case")
    flow_row = next(row for row in case["observations"] if row["frame"] == 469)
    if flow_row["flow_iou"] < .90 or flow_row["linear_iou"] < .90:
        raise ValueError("Flow candidate fell below review thresholds")

    images = {i: cv2.imread(str(HIRES / f"{i - 467:04d}.jpg"), cv2.IMREAD_GRAYSCALE)
              for i in (468, 469, 470, 471)}
    if any(image is None or image.shape != (1080, 1920) for image in images.values()):
        raise ValueError("Missing or incorrectly sized exact sampled frames")
    anchor_boxes = [row["xyxy"] for row in case["anchors"]]
    scores = [match_anchor_to_target(images[i], images[470], anchor_boxes[j])
              for j, i in enumerate((468, 471))]
    if any(score is None or score["score"] < .85 or score["margin"] < .08 or score["shift"] != [0, 0]
           for score in scores):
        raise ValueError(f"Frame 470 template evidence failed: {scores}")

    template_box = [round((a + b) / 2, 2) for a, b in zip(*anchor_boxes)]
    proposals = {
        469: {"xyxy": flow_row["chosen"]["xyxy"], "method": "reviewed_bidirectional_optical_flow",
             "flow_iou": flow_row["flow_iou"], "linear_iou": flow_row["linear_iou"]},
        470: {"xyxy": template_box, "method": "reviewed_bidirectional_template",
             "template_scores": scores},
    }

    if len(list(SOURCE.glob("*.jsonl"))) != 13:
        raise ValueError("Source V95 does not contain 13 videos")
    TEMP.mkdir()
    total = Counter()
    for source_path in sorted(SOURCE.glob("*.jsonl")):
        target_path = TEMP / source_path.name
        if source_path.stem != "huce_001":
            with source_path.open(encoding="utf-8") as src, target_path.open(
                    "w", encoding="utf-8", newline="\n") as dst:
                for frame_index, line in enumerate(src):
                    frame = json.loads(line)
                    if int(frame["canonical_frame_index"]) != frame_index:
                        raise ValueError(f"Bad frame order in {source_path.stem}:{frame_index}")
                    count = len(frame["detections"])
                    total["frames"] += 1
                    total["before_boxes"] += count
                    total["after_boxes"] += count
                    dst.write(line if line.endswith("\n") else line + "\n")
            continue

        with source_path.open(encoding="utf-8") as src, target_path.open(
                "w", encoding="utf-8", newline="\n") as dst:
            for frame_index, line in enumerate(src):
                frame = json.loads(line)
                if int(frame["canonical_frame_index"]) != frame_index:
                    raise ValueError(f"Bad frame order in source: {frame_index}")
                rows = frame["detections"]
                before = len(rows)
                if frame_index in proposals:
                    ids = {row["track_id"]: row for row in rows if row.get("track_id") is not None}
                    if len(ids) != sum(row.get("track_id") is not None for row in rows):
                        raise ValueError(f"Duplicate IDs at frame {frame_index}")
                    if 73 in ids:
                        raise ValueError(f"Target track already exists at frame {frame_index}")
                    state, _ = matching_rows(proposals[frame_index]["xyxy"], "motorcycle", enumerate(rows))
                    if state != "no_detection":
                        raise ValueError(f"Candidate conflicts with existing box at frame {frame_index}: {state}")
                    box = {
                        "class": "motorcycle", "raw_label": "motorcycle",
                        "conf": min(r["conf"] for r in case["anchors"]),
                        "xyxy": proposals[frame_index]["xyxy"], "track_id": 73,
                        "confidence_source": "neighboring_detector_boxes",
                        "track_repair": proposals[frame_index]["method"],
                    }
                    rows.append(box)
                    total["recovered_boxes"] += 1
                    total["after_boxes"] += len(rows)
                    dst.write(json.dumps(frame, separators=(",", ":"), ensure_ascii=False) + "\n")
                else:
                    total["after_boxes"] += before
                    dst.write(line if line.endswith("\n") else line + "\n")
                total["frames"] += 1
                total["before_boxes"] += before

    if total["frames"] != EXPECTED_FRAMES or total["before_boxes"] != EXPECTED_BOXES:
        raise ValueError(f"Unexpected source dimensions: {dict(total)}")
    if total["recovered_boxes"] != 2 or total["after_boxes"] != EXPECTED_BOXES + 2:
        raise ValueError(f"Unexpected repair totals: {dict(total)}")

    report = {
        "version": 96,
        "parent_version": 95,
        "status": "pseudo_label_gap_recovery",
        "method": "bidirectional optical flow for frame 469; unique bidirectional anchor-template match for frame 470",
        "video": "huce_001",
        "track_id": 73,
        "anchors": {"left_frame": 468, "right_frame": 471, "boxes": anchor_boxes},
        "proposals": proposals,
        "template_match": scores,
        "evidence_image": "gap_redetection_review/observation_flow_review_v95/huce_001_track73_hires/context_468_471_enlarged.jpg",
        "counts": dict(total),
        "notes": "Exact sampled frames were visually inspected. No existing same-class detection competes with either proposed box. All other frames and videos are copied unchanged from V95.",
    }
    (TEMP / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (TEMP / "huce_001_gap_recovery_v96.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    TEMP.rename(DEST)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
