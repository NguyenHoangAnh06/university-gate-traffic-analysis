"""Cross-check the 13 likely-same-object internal-gap V99 candidates.

Reports same-ID/alternate-ID crop similarity, full alternate-ID lifetime,
co-detections, and source-frame contact sheets. Candidate-only; no edits.
"""
import json
import math
import urllib.request
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
LABELS = ROOT / "botsort_by_class_60_repaired_v99"
SOURCE_REVIEW = ROOT / "gap_redetection_review" / "internal_gap_visual_review_v99"
SOURCE_CACHE = SOURCE_REVIEW / "source_frames"
OUT = ROOT / "gap_redetection_review" / "internal_gap_candidate_identity_v99"
SUMMARY = SOURCE_REVIEW / "summary.json"
BASE_URL = "http://127.0.0.1:8766"


def box_center(box):
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)


def box_diag(box):
    return max(1.0, math.hypot(box[2] - box[0], box[3] - box[1]))


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-9)


def hist_descriptor(image, box):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    bw, bh = x2 - x1, y2 - y1
    ix, iy = 0.06 * bw, 0.06 * bh
    xa, ya = max(0, int(x1 + ix)), max(0, int(y1 + iy))
    xb, yb = min(w, int(x2 - ix)), min(h, int(y2 - iy))
    crop = image[ya:yb, xa:xb]
    if crop.size == 0:
        return None, {"width": round(bw, 1), "height": round(bh, 1), "quality": "missing"}
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hs = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).astype(np.float32).ravel()
    vv = cv2.calcHist([hsv], [2], None, [8], [0, 256]).astype(np.float32).ravel()
    hs /= max(float(hs.sum()), 1e-9)
    vv /= max(float(vv.sum()), 1e-9)
    desc = np.concatenate([math.sqrt(0.65) * np.sqrt(hs), math.sqrt(0.35) * np.sqrt(vv)])
    quality = "usable" if bw >= 20 and bh >= 24 and crop.shape[0] * crop.shape[1] >= 500 else "low_resolution"
    return desc, {
        "width": round(bw, 1),
        "height": round(bh, 1),
        "area": round(max(0.0, bw * bh), 1),
        "quality": quality,
    }


def sim(a, b):
    if a is None or b is None:
        return None
    return round(float(np.clip(np.dot(a, b), 0.0, 1.0)), 4)


def fetch_image(video, frame):
    target = SOURCE_CACHE / f"{video}_{frame:05d}.jpg"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"{BASE_URL}/api/image/{video}/{frame}.jpg"
        with urllib.request.urlopen(url, timeout=45) as response:
            target.write_bytes(response.read())
    image = cv2.imread(str(target))
    if image is None:
        raise RuntimeError(f"Cannot read source image {target}")
    return image


def track_row(record, tid):
    return next((row for row in record["detections"] if row.get("track_id") == tid), None)


def describe_runs(frames):
    if not frames:
        return []
    values = sorted(set(frames))
    runs = []
    start = prev = values[0]
    for frame in values[1:]:
        if frame == prev + 1:
            prev = frame
            continue
        runs.append([start, prev])
        start = prev = frame
    runs.append([start, prev])
    return runs


def frame_crop(image, case, record, frame, label, width=260, height=180):
    old = track_row(record, case["old_id"])
    alt = track_row(record, case["alternate_id"])
    active = old or alt
    if active is None:
        return np.zeros((height, width, 3), dtype=np.uint8)
    box = active["xyxy"]
    pad = max(50, int(max(box[2] - box[0], box[3] - box[1]) * 1.5))
    h, w = image.shape[:2]
    xa, ya = max(0, int(box[0]) - pad), max(0, int(box[1]) - pad)
    xb, yb = min(w, int(box[2]) + pad), min(h, int(box[3]) + pad)
    crop = image[ya:yb, xa:xb].copy()
    for row, color in ((old, (40, 235, 40)), (alt, (0, 165, 255))):
        if row is None:
            continue
        a, b, c, d = [round(value) for value in row["xyxy"]]
        cv2.rectangle(crop, (max(0, a - xa), max(0, b - ya)),
                      (min(xb - xa - 1, c - xa), min(yb - ya - 1, d - ya)),
                      color, 2)
    if crop.size == 0:
        crop = np.zeros((height, width, 3), dtype=np.uint8)
    crop = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
    cv2.rectangle(crop, (0, 0), (width - 1, 24), (20, 22, 28), -1)
    text = f"f{frame} {label}"
    cv2.putText(crop, text[:42], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40,
                (255, 255, 255), 1, cv2.LINE_AA)
    return crop


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = json.loads(SUMMARY.read_text(encoding="utf-8"))
    cases = [row for row in source["visual_review"]["assessments"]
             if row["visual_assessment"] == "likely_same_object"]
    candidate_rows = source["candidates"]
    if len(cases) != 13:
        raise RuntimeError(f"Expected the 13 likely_same_object cases, got {len(cases)}")

    by_video = defaultdict(list)
    for case in cases:
        by_video[case["video"]].append(case)
    output_cases = []
    sheet_rows = []
    candidate_map = {(row["video"], row["old_id"], row["alternate_id"]): row
                     for row in candidate_rows}
    case_index = 0
    for video, video_cases in by_video.items():
        id_obs = {}
        for case in video_cases:
            id_obs[(case["old_id"], case["alternate_id"])] = {
                "old": [], "alt": [], "alt_duplicate_frames": [], "co_frames": []}
        frame_rows = defaultdict(list)
        with (LABELS / f"{video}.jsonl").open(encoding="utf-8") as stream:
            for frame_index, line in enumerate(stream):
                record = json.loads(line)
                if int(record.get("canonical_frame_index", -1)) != frame_index:
                    raise RuntimeError(f"Frame-order mismatch in {video}:{frame_index}")
                for case in video_cases:
                    key = (case["old_id"], case["alternate_id"])
                    state = id_obs[key]
                    alt_rows = [row for row in record["detections"]
                                if row.get("track_id") == case["alternate_id"]]
                    old_rows = [row for row in record["detections"]
                                if row.get("track_id") == case["old_id"]]
                    if alt_rows:
                        state["alt"].append((frame_index, alt_rows[0]))
                        if len(alt_rows) > 1:
                            state["alt_duplicate_frames"].append(frame_index)
                        frame_rows[frame_index].extend(alt_rows)
                    if old_rows:
                        state["old"].append((frame_index, old_rows[0]))
                        frame_rows[frame_index].extend(old_rows)
                    if alt_rows and old_rows:
                        a, b = alt_rows[0]["xyxy"], old_rows[0]["xyxy"]
                        ca, cb = box_center(a), box_center(b)
                        candidate = candidate_map[(video, case["old_id"], case["alternate_id"])]
                        left, right = candidate["left_frame"], candidate["right_frame"]
                        state["co_frames"].append({
                            "frame": frame_index,
                            "outside_bridge": not (left < frame_index < right),
                            "overlap_iou": round(iou(a, b), 4),
                            "center_distance_over_alt_diag": round(
                                math.hypot(ca[0] - cb[0], ca[1] - cb[1]) / box_diag(a), 4),
                            "alt_box": a,
                            "old_box": b,
                        })

        for case in video_cases:
            case_index += 1
            old, alt = case["old_id"], case["alternate_id"]
            candidate = candidate_map[(video, old, alt)]
            left, right = candidate["left_frame"], candidate["right_frame"]
            state = id_obs[(old, alt)]
            alt_obs, old_obs = state["alt"], state["old"]
            in_bridge = [(f, row) for f, row in alt_obs if left < f < right]
            before = [(f, row) for f, row in alt_obs if f <= left]
            after = [(f, row) for f, row in alt_obs if f >= right]
            if not in_bridge:
                raise RuntimeError(f"No alternate-ID observations inside bridge: {video} {old}->{alt}")
            alt_first, alt_mid, alt_last = in_bridge[0], in_bridge[len(in_bridge) // 2], in_bridge[-1]
            old_before = next(((f, row) for f, row in old_obs if f == left), None)
            old_after = next(((f, row) for f, row in old_obs if f == right), None)
            if old_before is None:
                old_before = next(((f, row) for f, row in reversed(old_obs) if f < right), old_obs[0])
            if old_after is None:
                old_after = next(((f, row) for f, row in old_obs if f > left), old_obs[-1])
            ext_before = before[-1] if before else None
            ext_after = next(((f, row) for f, row in after if f > right), None)

            sample_points = [
                ("old_before", old_before),
                ("alt_bridge_first", alt_first),
                ("alt_bridge_mid", alt_mid),
                ("alt_bridge_last", alt_last),
                ("old_after", old_after),
            ]
            used_frames = {point[0] for _, point in sample_points}
            if ext_before is not None and ext_before[0] not in used_frames:
                sample_points.append(("alt_nearest_before_bridge", ext_before))
                used_frames.add(ext_before[0])
            if ext_after is not None and ext_after[0] not in used_frames:
                sample_points.append(("alt_nearest_after_bridge", ext_after))

            descs, qualities, images = {}, {}, {}
            for name, (frame_index, row) in sample_points:
                image = fetch_image(video, frame_index)
                images[frame_index] = image
                descs[name], qualities[name] = hist_descriptor(image, row["xyxy"])
            bridge_names = ["alt_bridge_first", "alt_bridge_mid", "alt_bridge_last"]
            pre_sims = [sim(descs["old_before"], descs[name]) for name in bridge_names]
            post_sims = [sim(descs["old_after"], descs[name]) for name in bridge_names]
            internal_sims = [sim(descs[bridge_names[i]], descs[bridge_names[j]])
                             for i, j in ((0, 1), (1, 2), (0, 2))]
            co_frames = state["co_frames"]
            co_outside = [row for row in co_frames if row["outside_bridge"]]
            extra_co = []
            for co in sorted(co_outside, key=lambda r: (abs(r["frame"] - left), -r["overlap_iou"])):
                if co["frame"] not in images:
                    image = fetch_image(video, co["frame"])
                    images[co["frame"]] = image
                    extra_co.append((co["frame"], {"detections": frame_rows[co["frame"]]}, image))
                    break

            eval_obj = {
                **{k: case[k] for k in ("video", "class", "old_id", "alternate_id",
                                        "gap_seconds", "hits", "gap_frames", "coverage")},
                "left_frame": left,
                "right_frame": right,
                "old_id_lifetime": {
                    "observations": len(old_obs),
                    "first_frame": old_obs[0][0],
                    "last_frame": old_obs[-1][0],
                    "runs": describe_runs([f for f, _ in old_obs]),
                },
                "alternate_id_lifetime": {
                    "observations": len(alt_obs),
                    "first_frame": alt_obs[0][0],
                    "last_frame": alt_obs[-1][0],
                    "runs": describe_runs([f for f, _ in alt_obs]),
                    "observations_before_or_at_bridge": len(before),
                    "observations_inside_bridge": len(in_bridge),
                    "observations_after_or_at_bridge": len(after),
                    "nearest_before_frame": ext_before[0] if ext_before else None,
                    "nearest_after_frame": ext_after[0] if ext_after else None,
                    "same_id_duplicate_detection_frames": state["alt_duplicate_frames"],
                },
                "same_frame_old_alt_co_detections": {
                    "count": len(co_frames),
                    "outside_bridge_count": len(co_outside),
                    "frames": co_frames,
                    "interpretation": "co-detection with old ID is direct evidence against a global merge unless both boxes visibly duplicate one physical object",
                },
                "appearance_similarity": {
                    "old_before_vs_alt_bridge": pre_sims,
                    "old_after_vs_alt_bridge": post_sims,
                    "alt_bridge_internal": internal_sims,
                    "old_before_vs_old_after": sim(descs["old_before"], descs["old_after"]),
                    "sample_crop_quality": qualities,
                    "method": "fixed HSV H-S 12x4 plus V 8-bin Bhattacharyya coefficient; ranking/context evidence only",
                },
                "visual_assessment_from_first_pass": case["visual_assessment"],
                "first_pass_reason": case["reason"],
                "second_pass_category": None,
                "second_pass_reason": None,
            }
            output_cases.append(eval_obj)

            tiles = [
                (frame, f"{name} alt{alt}" if name.startswith("alt") else f"{name} old{old}")
                for name, (frame, _) in sample_points
            ]
            if extra_co:
                if len(tiles) >= 7:
                    tiles.pop()
                tiles.append((extra_co[0][0], "co-detect old+alt"))
            used = {frame for frame, _ in tiles}
            sample_records = {frame: {"detections": frame_rows.get(frame, [])} for frame in used}
            sheet_rows.append((case_index, case, candidate, tiles, images, sample_records))

    # Initial evidence-based categorization. Any ID that overlaps the old ID
    # in the same frame is held for review unless full visuals prove duplicate boxes.
    for item in output_cases:
        co = item["same_frame_old_alt_co_detections"]
        evidence_values = (item["appearance_similarity"]["old_before_vs_alt_bridge"]
                          + item["appearance_similarity"]["old_after_vs_alt_bridge"])
        usable = sum(value is not None for value in evidence_values)
        avg = float(np.mean([value for value in evidence_values if value is not None])) if usable else None
        item["appearance_summary_mean"] = round(avg, 4) if avg is not None else None
        if item["visual_assessment_from_first_pass"] == "likely_different_objects":
            item["second_pass_category"] = "likely false"
            item["second_pass_reason"] = "First-pass sequence review already found a different object; geometry bridge and crop color cannot override the visible mismatch."
        elif co["count"] >= 2:
            item["second_pass_category"] = "needs more review"
            item["second_pass_reason"] = "Old and alternate IDs are co-detected in the same frame outside/at the bridge boundary; verify whether the two boxes duplicate one physical object before any local merge."
        elif avg is not None and avg >= 0.90 and usable >= 4:
            item["second_pass_category"] = "needs more review"
            item["second_pass_reason"] = "Appearance is consistent, but this remains a candidate-only crop score and the alternate-ID lifetime must be checked in the full scene."
        else:
            item["second_pass_category"] = "needs more review"
            item["second_pass_reason"] = "Available appearance/track evidence does not meet a safe merge decision; retain as a reviewer candidate."

    # Make a compact visual sheet for every candidate.
    for page_start in range(0, len(sheet_rows), 3):
        page_cases = sheet_rows[page_start:page_start + 3]
        rendered_rows = []
        for case_index, case, candidate, tiles, images, records in page_cases:
            panels = []
            for frame_index, label in tiles:
                image = images[frame_index]
                panels.append(frame_crop(image, case, records[frame_index], frame_index, label))
            while len(panels) < 7:
                panels.append(np.zeros_like(panels[0]))
            title = (f'{case["video"]} {case["class"]} old {case["old_id"]} -> alt {case["alternate_id"]} | '
                     f'{case["gap_seconds"]}s | co-detect {len(next(r for r in output_cases if r["old_id"]==case["old_id"] and r["alternate_id"]==case["alternate_id"])["same_frame_old_alt_co_detections"]["frames"])}')
            strip = np.zeros((24, 7 * 260, 3), dtype=np.uint8)
            cv2.putText(strip, title, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                        (235, 235, 235), 1, cv2.LINE_AA)
            rendered_rows.append(np.vstack([strip, np.hstack(panels[:7])]))
        page = np.vstack(rendered_rows)
        if not cv2.imwrite(str(OUT / f"page_{page_start // 3 + 1:02d}.jpg"), page):
            raise RuntimeError("Could not write contact sheet")

    report = {
        "version": 99,
        "source": str(SUMMARY.relative_to(ROOT)),
        "case_count": len(output_cases),
        "method": "For each likely-same-object case, compare endpoint and alternate-bridge box HSV crop histograms, scan the full V99 track lifetime of both IDs, and test same-frame old/alternate co-detections.",
        "warning": "HSV is ranking/context evidence only; persistent IDs can be co-detected on overlapping or nearby objects. No labels or IDs were changed.",
        "counts": {
            category: sum(row["second_pass_category"] == category for row in output_cases)
            for category in ("merge-safe", "needs more review", "likely false")
        },
        "contact_sheets": [f"page_{i:02d}.jpg" for i in range(1, math.ceil(len(output_cases) / 3) + 1)],
        "cases": output_cases,
    }
    (OUT / "evidence.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    notes = [
        "# V99 internal-gap identity cross-check",
        "",
        f"Reviewed all {len(output_cases)} first-pass likely-same-object candidates.",
        "For each alternate ID, the audit scanned its full lifetime, counted detections before/inside/after the bridge, checked same-frame co-detections with the old ID, and compared endpoint/bridge crop color histograms.",
        "HSV scores are only supporting evidence. Same-frame co-detections can mean either duplicate boxes on one object or two adjacent objects, so those cases remain for full-frame review.",
        "",
        "## Results",
        "",
        f'- Merge-safe: {report["counts"]["merge-safe"]}',
        f'- Needs more review: {report["counts"]["needs more review"]}',
        f'- Likely false: {report["counts"]["likely false"]}',
        "",
        "See evidence.json for each alternate ID's full frame span/runs and co-detection frames. Contact sheets include the old-ID endpoints, first/middle/last alternate bridge observations, nearest alternate observations outside the bridge, and one representative co-detection where available.",
        "No annotations were changed.",
    ]
    (OUT / "README.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
    print(json.dumps(report["counts"], ensure_ascii=False), flush=True)
    print("Wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
