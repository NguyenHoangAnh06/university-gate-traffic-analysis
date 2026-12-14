"""Render a compact visual audit of V143 long gaps with alternate IDs on the bridge.

This script reads only. It ranks candidate same-ID gaps, then overlays both the
resumed ID and the alternate ID on source-frame crops. It does not edit labels.
"""
import json
import math
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
REPORT = ROOT / "gap_redetection_review" / "long_gap_reacquisition_all_classes_v143.json"
LABELS = ROOT / "botsort_by_class_60_repaired_v143"
OUT = ROOT / "gap_redetection_review" / "internal_gap_visual_review_v143_round19"
IMAGE_CACHE = OUT / "source_frames"
BASE_URL = "http://127.0.0.1:8774"
MAX_CASES = 20


def candidate_score(gap, alt):
    missing = gap["missing_frames"]
    hits = alt["hits"]
    if missing < 10 or hits < max(8, math.ceil(0.70 * missing)):
        return None
    distances = [float(x.get("center_distance_over_diag", x.get("center_distance_over_diagonal", 1.0)))
                 for x in alt.get("frames", [])]
    mean_distance = float(np.mean(distances)) if distances else 1.0
    coverage = min(1.0, hits / max(missing, 1))
    score = coverage * max(0.0, 1.0 - 0.30 * mean_distance)
    # Modestly favor multi-second intervals without discarding short occlusions.
    score *= 0.75 + 0.25 * min(1.0, missing / 30.0)
    return score, coverage, mean_distance


def select_candidates(report):
    ranked = []
    for video, data in report["videos"].items():
        for gap in data.get("same_id_long_gaps", []):
            for alt in gap.get("same_class_alternative_ids_inside_bridge", []):
                ranking = candidate_score(gap, alt)
                if ranking is None:
                    continue
                score, coverage, mean_distance = ranking
                ranked.append({
                    "video": video,
                    "class": gap["class"],
                    "old_id": gap["track_id"],
                    "alternate_id": alt["track_id"],
                    "left_frame": gap["left_frame"],
                    "right_frame": gap["right_frame"],
                    "gap_frames": gap["missing_frames"],
                    "gap_seconds": gap["seconds_at_10fps"],
                    "hits": alt["hits"],
                    "coverage": round(coverage, 4),
                    "mean_center_distance_over_diag": round(mean_distance, 4),
                    "rank_score": round(score, 4),
                    "alt_frames": alt["frames"],
                    "endpoint_boxes": gap["endpoint_boxes"],
                })
    ranked.sort(key=lambda x: (x["rank_score"], x["hits"], x["gap_frames"]), reverse=True)
    # Skip the 20 V99 visual cases and 12 V100 lifetime follow-ups already reviewed.
    review_root = ROOT / "gap_redetection_review"
    reviewed = set()
    old_review = json.loads((review_root / "internal_gap_visual_review_v99" / "summary.json").read_text(encoding="utf-8"))
    for row in old_review.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    followup = json.loads((review_root / "internal_gap_followup_v101" / "evidence.json").read_text(encoding="utf-8"))
    for row in followup.get("cases", []):
        pair_ids = tuple(sorted((row["old"], row["alt"])))
        reviewed.add((row["video"], row["klass"], pair_ids))
    prior_round = json.loads((review_root / "internal_gap_visual_review_v111_round2" / "summary.json").read_text(encoding="utf-8"))
    for row in prior_round.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    current_round = json.loads((review_root / "internal_gap_visual_review_v122_round1" / "summary.json").read_text(encoding="utf-8"))
    for row in current_round.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    previous_round = json.loads((review_root / "internal_gap_visual_review_v125_round2" / "summary.json").read_text(encoding="utf-8"))
    for row in previous_round.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    latest_round = json.loads((review_root / "internal_gap_visual_review_v126_round3" / "summary.json").read_text(encoding="utf-8"))
    for row in latest_round.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    current_review = json.loads((review_root / "internal_gap_visual_review_v127_round4" / "summary.json").read_text(encoding="utf-8"))
    for row in current_review.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    round5 = json.loads((review_root / "internal_gap_visual_review_v128_round5" / "summary.json").read_text(encoding="utf-8"))
    for row in round5.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    prior_v129 = json.loads((review_root / "internal_gap_visual_review_v129_round6" / "summary.json").read_text(encoding="utf-8"))
    for row in prior_v129.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    prior_v130 = json.loads((review_root / "internal_gap_visual_review_v130_round7" / "summary.json").read_text(encoding="utf-8"))
    for row in prior_v130.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    prior_v131 = json.loads((review_root / "internal_gap_visual_review_v131_round8" / "summary.json").read_text(encoding="utf-8"))
    for row in prior_v131.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    prior_round9 = json.loads((review_root / "internal_gap_visual_review_v132_round9" / "summary.json").read_text(encoding="utf-8"))
    for row in prior_round9.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    prior_round10 = json.loads((review_root / "internal_gap_visual_review_v133_round10" / "summary.json").read_text(encoding="utf-8"))
    for row in prior_round10.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    prior_round11 = json.loads((review_root / "internal_gap_visual_review_v134_round11" / "summary.json").read_text(encoding="utf-8"))
    for row in prior_round11.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    prior_round12 = json.loads((review_root / "internal_gap_visual_review_v136_round12" / "summary.json").read_text(encoding="utf-8"))
    for row in prior_round12.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    prior_round13 = json.loads((review_root / "internal_gap_visual_review_v137_round13" / "summary.json").read_text(encoding="utf-8"))
    for row in prior_round13.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    prior_round14 = json.loads((review_root / "internal_gap_visual_review_v138_round14" / "summary.json").read_text(encoding="utf-8"))
    for row in prior_round14.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    prior_round15 = json.loads((review_root / "internal_gap_visual_review_v139_round15" / "summary.json").read_text(encoding="utf-8"))
    for row in prior_round15.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    # Round 17 was initially rendered before corrected Round 16 existed.
    prior_round16_corrected = json.loads((review_root / "internal_gap_visual_review_v140_round16_corrected" / "summary.json").read_text(encoding="utf-8"))
    for row in prior_round16_corrected.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    prior_round17_corrected = json.loads((review_root / "internal_gap_visual_review_v141_round17_corrected" / "summary.json").read_text(encoding="utf-8"))
    for row in prior_round17_corrected.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    prior_round18 = json.loads((review_root / "internal_gap_visual_review_v142_round18" / "summary.json").read_text(encoding="utf-8"))
    for row in prior_round18.get("candidates", []):
        pair_ids = tuple(sorted((row["old_id"], row["alternate_id"])))
        reviewed.add((row["video"], row["class"], pair_ids))
    ranked = [row for row in ranked
              if (row["video"], row["class"], tuple(sorted((row["old_id"], row["alternate_id"])))) not in reviewed]
    # Diversify across video/class; a crowded clip must not consume the sheet.
    selected, used = [], set()
    for row in ranked:
        key = (row["video"], row["class"])
        if key in used:
            continue
        selected.append(row)
        used.add(key)
        if len(selected) >= MAX_CASES:
            break
    return ranked, selected


def chosen_frames(case):
    alts = case["alt_frames"]
    mid = len(alts) // 2
    picks = [alts[0]["frame"], alts[mid]["frame"], alts[-1]["frame"]]
    # Keep first, middle, and last alternate-ID observations; endpoints anchor
    # the same ID before and after the occlusion/dropout.
    values = [case["left_frame"], *picks, case["right_frame"]]
    return list(dict.fromkeys(values))


def load_records(cases):
    needed = defaultdict(set)
    for case in cases:
        needed[case["video"]].update(chosen_frames(case))
    records = defaultdict(dict)
    for video, indices in needed.items():
        with (LABELS / f"{video}.jsonl").open(encoding="utf-8") as stream:
            for frame_i, line in enumerate(stream):
                if frame_i in indices:
                    records[video][frame_i] = json.loads(line)
                if frame_i > max(indices):
                    break
    return records


def fetch_image(video, frame):
    IMAGE_CACHE.mkdir(parents=True, exist_ok=True)
    target = IMAGE_CACHE / f"{video}_{frame:05d}.jpg"
    if not target.exists():
        url = f"{BASE_URL}/api/image/{video}/{frame}.jpg"
        try:
            with urllib.request.urlopen(url, timeout=50) as response:
                target.write_bytes(response.read())
        except Exception as exc:
            raise RuntimeError(f"Could not fetch source image {video}:{frame}; is local image viewer server on port 8774? {exc}") from exc
    image = cv2.imread(str(target))
    if image is None:
        raise RuntimeError(f"Could not decode {target}")
    return image


def find_box(record, track_id):
    for row in record["detections"]:
        if row.get("track_id") == track_id:
            return row["xyxy"]
    return None


def panel(image, case, frame, record, width=300, height=190):
    old_box = find_box(record, case["old_id"])
    alt_box = find_box(record, case["alternate_id"])
    active = alt_box if alt_box is not None else old_box
    if active is None:
        active = case["endpoint_boxes"][0]
    x1, y1, x2, y2 = active
    pad = max(55, int(max(x2 - x1, y2 - y1) * 1.6))
    h, w = image.shape[:2]
    xa, ya = max(0, int(x1 - pad)), max(0, int(y1 - pad))
    xb, yb = min(w, int(x2 + pad)), min(h, int(y2 + pad))
    crop = image[ya:yb, xa:xb].copy()
    if old_box:
        a, b, c, d = [round(q) for q in old_box]
        cv2.rectangle(crop, (a - xa, b - ya), (c - xa, d - ya), (30, 230, 30), 2)
    if alt_box:
        a, b, c, d = [round(q) for q in alt_box]
        cv2.rectangle(crop, (a - xa, b - ya), (c - xa, d - ya), (0, 165, 255), 2)
    if crop.size == 0:
        crop = np.zeros((height, width, 3), dtype=np.uint8)
    crop = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
    if frame == case["left_frame"]:
        state = f"old ID {case['old_id']} before gap"
    elif frame == case["right_frame"]:
        state = f"old ID {case['old_id']} after gap"
    else:
        state = f"alt ID {case['alternate_id']} in gap"
    text = f"f{frame}  {state}"
    cv2.putText(crop, text, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(crop, text, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 255, 255), 1, cv2.LINE_AA)
    return crop


def render(cases, records):
    OUT.mkdir(parents=True, exist_ok=True)
    all_frames = sorted({(c["video"], f) for c in cases for f in chosen_frames(c)})
    images = {}
    # Small bounded concurrency keeps the local FFmpeg/CUDA still endpoint stable.
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pair: pool.submit(fetch_image, *pair) for pair in all_frames}
        for pair, future in futures.items():
            images[pair] = future.result()
    for page_start in range(0, len(cases), 4):
        rows = []
        for case in cases[page_start:page_start + 4]:
            frames = chosen_frames(case)
            row = []
            for frame in frames:
                record = records[case["video"]][frame]
                row.append(panel(images[(case["video"], frame)], case, frame, record))
            while len(row) < 5:
                row.append(np.zeros_like(row[0]))
            title = (f"{case['video']} {case['class']} | old {case['old_id']} -> alt {case['alternate_id']} | "
                     f"gap {case['gap_seconds']}s | bridge hits {case['hits']}/{case['gap_frames']} | "
                     f"mean offset {case['mean_center_distance_over_diag']:.2f} diag")
            title_strip = np.zeros((26, 1500, 3), dtype=np.uint8)
            cv2.putText(title_strip, title, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                        (235, 235, 235), 1, cv2.LINE_AA)
            rows.append(np.vstack([title_strip, np.hstack(row)]))
        page = np.vstack(rows)
        cv2.imwrite(str(OUT / f"page_{page_start // 4 + 1:02d}.jpg"), page)


def main():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    ranked, selected = select_candidates(report)
    if not selected:
        raise RuntimeError("No qualifying internal-gap review candidates")
    records = load_records(selected)
    render(selected, records)
    summary = {
        "version": 143,
        "candidate_total_before_diversification": len(ranked),
        "visual_candidates": len(selected),
        "selection_rule": "same-ID gap >= 1.0s; top alternative ID occupies >=70% of missing bridge frames and has low normalized center offset; one case per video/class",
        "overlay_legend": {"green": "same ID before/after the gap", "orange": "alternate ID detected within the gap"},
        "candidates": [{k: v for k, v in row.items() if k != "alt_frames"} for row in selected],
        "interpretation": "Candidate-only. Even persistent bridge occupancy can be a different object crossing the path; source-frame review is required before any ID merge.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    notes = [
        "# V143 Round 19 internal-gap review",
        "",
        f"The report contains {len(ranked):,} high-persistence same-class bridge candidates. This review renders {len(selected)} diversified cases.",
        "Each row shows the same ID before and after the dropout, and three frames where an alternate ID was detected within the predicted bridge.",
        "Green marks the original ID; orange marks the alternate ID. A repeated alternate ID on the bridge does not prove identity: it may be another person or vehicle crossing nearby.",
        "No annotations were changed. Use the sheets only to decide which candidates merit frame-by-frame identity review.",
        "",
        "## Files",
        "",
        "- `summary.json`: selected candidates and selection rule.",
        "- `page_01.jpg`–`page_05.jpg`: source-frame contact sheets.",
        "- `source_frames/`: still images extracted by the local source-frame endpoint.",
    ]
    (OUT / "review_notes.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
    print(json.dumps({"ranked": len(ranked), "selected": len(selected), "output": str(OUT)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()



