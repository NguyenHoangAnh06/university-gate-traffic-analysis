from __future__ import annotations

import csv
import json
import math
import statistics
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
GAP = HERE.parent
TRACKER = GAP.parent
PROJECT = TRACKER.parent.parent
AUDIT = GAP / "short_track_audit_v102.json"
OLD_BROAD = GAP / "short_track_noise_review_v99" / "candidates.json"
OLD_TARGETED = GAP / "short_track_noise_review_v101_targeted" / "review_outcomes.json"
MANIFEST = PROJECT / "data" / "manifest.csv"
BASE_URL = "http://127.0.0.1:8765"

STRICT_OLD = {
    ("ptit_001", 84), ("ptit_001", 18936), ("ptit_001", 24282),
    ("ptit_001", 1670), ("ptit_001", 3806), ("ptit_001", 6134),
    ("ptit_001", 7628), ("ptit_001", 8420),
    ("ptit_002", 343), ("ptit_002", 4992), ("ptit_002", 14478),
}


def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def track_features(video, track, dimensions):
    boxes = track["boxes"]
    widths = [b[2] - b[0] for b in boxes]
    heights = [b[3] - b[1] for b in boxes]
    areas = [box_area(b) for b in boxes]
    centers = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
    displacement = max((math.hypot(x - centers[0][0], y - centers[0][1]) for x, y in centers), default=0.0)
    size_delta = max((max(abs(w - widths[0]), abs(h - heights[0])) for w, h in zip(widths, heights)), default=0.0)
    w, h = dimensions[video]
    edge = any(b[0] < 3 or b[1] < 3 or b[2] > w - 3 or b[3] > h - 3 for b in boxes)
    median_w = statistics.median(widths)
    median_h = statistics.median(heights)
    aspect = median_w / median_h if median_h else float("inf")
    area = statistics.median(areas)
    cls = track["class"]
    odd_shape = (
        (cls == "person" and (aspect < 0.20 or aspect > 1.60))
        or (cls == "car" and (aspect < 0.18 or aspect > 5.00))
        or (cls == "motorcycle" and (aspect < 0.10 or aspect > 4.00))
        or (cls == "bicycle" and (aspect < 0.15 or aspect > 4.00))
        or (cls in ("bus", "truck") and aspect < 0.20)
    )
    return {
        "median_width": round(median_w, 2),
        "median_height": round(median_h, 2),
        "median_area_px2": round(area, 2),
        "aspect_ratio_w_h": round(aspect, 3),
        "center_displacement_max_px": round(displacement, 2),
        "box_size_delta_max_px": round(size_delta, 2),
        "touches_frame_edge": edge,
        "odd_class_shape": bool(odd_shape),
    }


def fetch_frame(video, frame):
    url = f"{BASE_URL}/api/image/{video}/{frame}.jpg"
    request = urllib.request.Request(url, headers={"Cache-Control": "no-cache"})
    raw = urllib.request.urlopen(request, timeout=60).read()
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not decode {video} frame {frame}")
    return image


def fit(image, width, height):
    scale = min(width / image.shape[1], height / image.shape[0])
    size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale <= 1 else cv2.INTER_CUBIC)


def make_tile(item, cache):
    panels = []
    frames = item["frames"]
    boxes = item["boxes"]
    for frame, box in zip(frames, boxes):
        image = cache[(item["video"], frame)]
        height, width = image.shape[:2]
        x1, y1, x2, y2 = map(float, box)
        pad = max(75, round(max(x2 - x1, y2 - y1) * 2.6))
        xa, ya = max(0, int(x1) - pad), max(0, int(y1) - pad)
        xb, yb = min(width, int(math.ceil(x2)) + pad), min(height, int(math.ceil(y2)) + pad)
        crop = image[ya:yb, xa:xb].copy()
        cv2.rectangle(crop, (max(0, int(x1 - xa)), max(0, int(y1 - ya))),
                      (min(crop.shape[1] - 1, int(x2 - xa)), min(crop.shape[0] - 1, int(y2 - ya))),
                      (0, 255, 60), 2)
        crop = fit(crop, 250, 170)
        panel = np.full((195, 260, 3), 27, dtype=np.uint8)
        panel[20 + (170 - crop.shape[0]) // 2:20 + (170 - crop.shape[0]) // 2 + crop.shape[0],
              (260 - crop.shape[1]) // 2:(260 - crop.shape[1]) // 2 + crop.shape[1]] = crop
        cv2.putText(panel, f"f{frame}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (245, 245, 245), 1, cv2.LINE_AA)
        panels.append(panel)
    while len(panels) < 5:
        panels.append(np.full((195, 260, 3), 45, dtype=np.uint8))
    row = np.hstack(panels[:5])
    f = item["features"]
    title = f"{item['video']} ID{item['track_id']} {item['class']} n{item['length']} frames={','.join(map(str, frames))}"
    details = (f"conf={item['median_conf']:.3f} area={f['median_area_px2']:.0f}px2 "
               f"disp={f['center_displacement_max_px']:.1f}px sizeDelta={f['box_size_delta_max_px']:.1f}px "
               f"w/h={f['aspect_ratio_w_h']:.2f} repeats={item['nearby_same_class_tracks']}")
    header = np.full((42, row.shape[1], 3), 32, dtype=np.uint8)
    cv2.putText(header, title[:130], (7, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(header, details[:130], (7, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 140), 1, cv2.LINE_AA)
    return np.vstack([header, row])


def main():
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    old_broad = json.loads(OLD_BROAD.read_text(encoding="utf-8"))
    old_targeted = json.loads(OLD_TARGETED.read_text(encoding="utf-8"))
    reviewed = {(x["video"], x["track_id"]) for x in old_broad}
    reviewed.update(STRICT_OLD)
    reviewed.update((x["video"], x["track_id"]) for x in old_targeted)
    with MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
        dimensions = {r["video_id"]: (int(r["width"]), int(r["height"])) for r in csv.DictReader(stream)}

    all_rows = []
    short_count = 0
    box_count = 0
    for video, data in audit["videos"].items():
        tracks = data["short_tracks"]
        short_count += len(tracks)
        box_count += sum(t["length"] for t in tracks)
        for track in tracks:
            f = track_features(video, track, dimensions)
            length = track["length"]
            conf = track["median_conf"]
            area = f["median_area_px2"]
            static = (length >= 2 and f["center_displacement_max_px"] <= 5.0
                      and f["box_size_delta_max_px"] <= 7.0 and not f["touches_frame_edge"])
            strict_static = (length >= 3 and f["center_displacement_max_px"] <= 2.5
                             and f["box_size_delta_max_px"] <= 4.0 and not f["touches_frame_edge"])
            shape_candidate = f["odd_class_shape"] and not f["touches_frame_edge"]
            # Extended threshold admits two-frame and less extreme cases for review only.
            eligible = ((static and conf < 0.68 and area < 8000)
                        or (shape_candidate and conf < 0.62 and area < 8000)
                        or (length == 1 and f["odd_class_shape"] and conf < 0.35 and area < 900))
            if not eligible or (video, track["track_id"]) in reviewed:
                continue
            s = max(0.0, 1.0 - f["center_displacement_max_px"] / 12.0) if length >= 2 else 0.15
            c = max(0.0, 1.0 - conf / 0.75)
            a = max(0.0, 1.0 - area / 8000.0)
            score = 0.38 * s + 0.22 * c + 0.15 * a + 0.12 * bool(shape_candidate) + 0.08 * bool(strict_static) + 0.05 * min(1.0, (length - 1) / 3.0)
            all_rows.append({
                "video": video, "track_id": track["track_id"], "class": track["class"],
                "length": length, "median_conf": track["median_conf"],
                "frames": track["frames"], "boxes": track["boxes"], "features": f,
                "is_static_candidate": static, "is_strict_static": strict_static,
                "nearby_same_class_tracks": 1, "review_score": round(score, 4),
                "review_priority_only": True,
            })

    # Count other short tracks of the same class within 30 px at the candidate's
    # average center; this catches repeated short-ID detections on one fixture.
    for item in all_rows:
        box = item["boxes"][0]
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        matches = 1
        for other in all_rows:
            if other is item or other["video"] != item["video"] or other["class"] != item["class"]:
                continue
            ob = other["boxes"][0]
            ox, oy = (ob[0] + ob[2]) / 2, (ob[1] + ob[3]) / 2
            if math.hypot(cx - ox, cy - oy) <= 30:
                matches += 1
        item["nearby_same_class_tracks"] = matches
        item["review_score"] = round(min(1.0, item["review_score"] + 0.08 * min(3, matches - 1)), 4)

    by_video = defaultdict(list)
    for item in all_rows:
        by_video[item["video"]].append(item)
    selected = []
    for video, candidates in by_video.items():
        candidates.sort(key=lambda x: (-x["review_score"], -x["nearby_same_class_tracks"], x["track_id"]))
        chosen = []
        # Top three candidates per video; first priority is recurrence signal,
        # then diversify classes so one failure mode cannot fill the sample.
        if candidates:
            chosen.append(candidates[0])
        for candidate in candidates[1:]:
            if candidate["class"] not in {x["class"] for x in chosen}:
                chosen.append(candidate)
                break
        for candidate in candidates:
            if candidate not in chosen:
                chosen.append(candidate)
                break
        selected.extend(chosen[:3])

    selected.sort(key=lambda x: (x["video"], -x["review_score"], x["track_id"]))
    (HERE / "candidate_triage.json").write_text(json.dumps({
        "audit_version": audit["version"], "source": audit["source"],
        "short_tracklets": short_count, "short_boxes": box_count,
        "prior_examples_excluded": len(reviewed), "algorithmic_candidates": len(all_rows),
        "reviewed_new_candidates": len(selected),
        "criteria": "Extended rank-only triage: stable low-motion boxes with moderate confidence/small area, class-shape outliers, plus nearby same-class short tracks; no labels or thresholds changed.",
        "candidates": selected,
    }, indent=2), encoding="utf-8")

    cache = {}
    for item in selected:
        for frame in item["frames"]:
            key = (item["video"], frame)
            if key not in cache:
                print("Fetching", *key, flush=True)
                cache[key] = fetch_frame(*key)
    pages = []
    for start in range(0, len(selected), 3):
        page = np.vstack([make_tile(item, cache) for item in selected[start:start + 3]])
        pages.append(page)
    for index, page in enumerate(pages, 1):
        cv2.imwrite(str(HERE / f"contact_page_{index:02d}.jpg"), page, [cv2.IMWRITE_JPEG_QUALITY, 93])
    counts = Counter(x["video"] for x in selected)
    summary = {
        "audit_version": audit["version"], "source": audit["source"],
        "short_tracklets": short_count, "short_boxes": box_count,
        "prior_examples_excluded": len(reviewed),
        "algorithmic_candidates_remaining_after_exclusion": len(all_rows),
        "source_frame_candidates_reviewed": len(selected),
        "videos_covered": len(counts), "per_video_reviewed": dict(counts),
        "selection": "Top 2–3 per video from broader low-motion, shape, small-area, confidence, and same-location recurrence rank. Review score is for candidate ordering only.",
        "annotation_files_changed": False,
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    for x in selected:
        print(x["video"], x["track_id"], x["class"], x["frames"], x["features"],
              "conf", x["median_conf"], "repeat", x["nearby_same_class_tracks"], "score", x["review_score"], flush=True)


if __name__ == "__main__":
    main()
