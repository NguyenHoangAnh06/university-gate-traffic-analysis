import json
import math
import statistics
import urllib.request
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


BASE = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
AUDIT = BASE / "short_track_audit_v101.json"
OLD_REVIEW = BASE / "short_track_noise_review_v99" / "candidates.json"
MANIFEST = BASE / "../../../data/manifest.csv"


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def features(video, track, frame_width, frame_height):
    boxes = track["boxes"]
    widths = [b[2] - b[0] for b in boxes]
    heights = [b[3] - b[1] for b in boxes]
    med_w = statistics.median(widths)
    med_h = statistics.median(heights)
    med_area = statistics.median([area(b) for b in boxes])
    aspect = med_w / med_h if med_h else float("inf")
    edge = any(
        b[0] < 2 or b[1] < 2 or b[2] > frame_width - 2 or b[3] > frame_height - 2
        for b in boxes
    )
    displacement = None
    size_delta = None
    if len(boxes) >= 3:
        centers = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
        displacement = max(math.hypot(x - centers[0][0], y - centers[0][1]) for x, y in centers)
        size_delta = max(
            max(abs((b[2] - b[0]) - widths[0]), abs((b[3] - b[1]) - heights[0]))
            for b in boxes
        )
    return {
        "median_width": med_w,
        "median_height": med_h,
        "median_area_px2": med_area,
        "aspect_ratio_w_h": aspect,
        "touches_frame_edge": edge,
        "center_displacement_max_px": displacement,
        "box_size_delta_max_px": size_delta,
    }


def static_shape_candidate(track, f):
    static = (
        track["length"] >= 3
        and f["center_displacement_max_px"] is not None
        and f["center_displacement_max_px"] <= 2.2
        and f["box_size_delta_max_px"] <= 3.0
        and not f["touches_frame_edge"]
        and track["median_conf"] < 0.45
        and f["median_area_px2"] < 3000
    )
    r = f["aspect_ratio_w_h"]
    cls = track["class"]
    odd_shape = (
        (cls == "person" and (r < 0.20 or r > 1.60))
        or (cls == "car" and (r < 0.14 or r > 5.00))
        or (cls == "motorcycle" and (r < 0.08 or r > 4.00))
        or (cls == "bicycle" and (r < 0.15 or r > 4.00))
        or (cls in ("bus", "truck") and r < 0.20)
    )
    shape = odd_shape and not f["touches_frame_edge"] and track["median_conf"] < 0.50
    return static, shape


def fetch_frame(video, frame):
    url = f"http://127.0.0.1:8765/api/image/{video}/{frame}.jpg"
    req = urllib.request.Request(url, headers={"Cache-Control": "no-cache"})
    raw = urllib.request.urlopen(req, timeout=60).read()
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not decode {video} frame {frame}")
    return image


def fit(image, width, height):
    scale = min(width / image.shape[1], height / image.shape[0])
    size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale <= 1 else cv2.INTER_CUBIC)


def make_tile(item, cache):
    frames = item["frames"]
    boxes = item["boxes"]
    panels = []
    for frame, box in zip(frames, boxes):
        image = cache[(item["video"], frame)]
        h, w = image.shape[:2]
        x1, y1, x2, y2 = map(float, box)
        pad = max(55, round(max(x2 - x1, y2 - y1) * 2.0))
        xa, ya = max(0, int(x1) - pad), max(0, int(y1) - pad)
        xb, yb = min(w, int(math.ceil(x2)) + pad), min(h, int(math.ceil(y2)) + pad)
        crop = image[ya:yb, xa:xb].copy()
        cv2.rectangle(
            crop,
            (max(0, int(round(x1 - xa))), max(0, int(round(y1 - ya)))),
            (min(crop.shape[1] - 1, int(round(x2 - xa))), min(crop.shape[0] - 1, int(round(y2 - ya)))),
            (0, 255, 60),
            2,
        )
        crop = fit(crop, 250, 155)
        panel = np.full((180, 260, 3), 27, dtype=np.uint8)
        px = (260 - crop.shape[1]) // 2
        py = 22 + (155 - crop.shape[0]) // 2
        panel[py : py + crop.shape[0], px : px + crop.shape[1]] = crop
        cv2.putText(panel, f"f{frame}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)
        panels.append(panel)
    while len(panels) < 5:
        panels.append(np.full((180, 260, 3), 45, dtype=np.uint8))

    row = np.hstack(panels)
    f = item["features"]
    tags = "+".join(item["review_flags"])
    title = f"{item['video']} ID{item['track_id']} {item['class']} n{item['length']} frames={','.join(map(str, frames))}"
    details = f"conf={item['median_conf']:.3f} area={f['median_area_px2']:.0f}px2 w/h={f['aspect_ratio_w_h']:.2f} {tags}"
    header = np.full((42, row.shape[1], 3), 32, dtype=np.uint8)
    cv2.putText(header, title[:130], (7, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(header, details[:130], (7, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 220, 140), 1, cv2.LINE_AA)
    return np.vstack([header, row])


def main():
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    old = json.loads(OLD_REVIEW.read_text(encoding="utf-8"))
    with MANIFEST.open(encoding="utf-8-sig", newline="") as handle:
        dimensions = {
            row["video_id"]: (int(row["width"]), int(row["height"]))
            for row in csv.DictReader(handle)
        }
    previously_reviewed = {(x["video"], x["track_id"]) for x in old}
    previously_reviewed.update(
        ("ptit_001", track_id)
        for track_id in (84, 18936, 24282, 1670, 3806, 6134, 7628, 8420)
    )
    previously_reviewed.update(("ptit_002", track_id) for track_id in (343, 4992, 14478))

    selected = []
    for video, video_data in audit["videos"].items():
        candidates = []
        for track in video_data["short_tracks"]:
            key = (video, track["track_id"])
            if key in previously_reviewed:
                continue
            f = features(video, track, *dimensions[video])
            static, shape = static_shape_candidate(track, f)
            if not (static or shape):
                continue
            flags = []
            if static:
                flags.append("stationary_stable_box")
            if shape:
                flags.append("extreme_class_box_aspect")
            if f["median_area_px2"] < 250:
                flags.append("small_box")
            if track["median_conf"] < 0.25:
                flags.append("low_confidence")
            # Ranking only for inspection. It is not a deletion rule.
            score = (
                (0.60 if static else 0.0)
                + (0.35 if shape else 0.0)
                + 0.25 * max(0.0, 1.0 - track["median_conf"] / 0.5)
                + 0.15 * max(0.0, 1.0 - f["median_area_px2"] / 3000.0)
            )
            candidates.append((score, track, f, flags, static, shape))

        # Keep no more than two stable-background candidates per video, then add
        # one strong class-shape outlier when present. This guarantees coverage
        # without recreating the previous broad review set.
        stable = sorted((x for x in candidates if x[4]), key=lambda x: -x[0])[:2]
        chosen = list(stable)
        shape = sorted((x for x in candidates if x[5]), key=lambda x: -x[0])
        for item in shape:
            if all(item[1]["track_id"] != prior[1]["track_id"] for prior in chosen):
                chosen.append(item)
                break
        # Some videos have only a class-shape candidate; retain it as coverage.
        if not chosen and candidates:
            chosen.append(max(candidates, key=lambda x: x[0]))

        for score, track, f, flags, _, _ in chosen:
            selected.append(
                {
                    "video": video,
                    "track_id": track["track_id"],
                    "class": track["class"],
                    "length": track["length"],
                    "median_conf": track["median_conf"],
                    "frames": track["frames"],
                    "boxes": track["boxes"],
                    "features": f,
                    "review_flags": flags,
                    "inspection_priority": round(score, 4),
                    "disposition": "pending_visual_review",
                }
            )

    selected.sort(key=lambda x: (x["video"], -x["inspection_priority"], x["track_id"]))
    # The source frames are canonical 10 FPS images; frames in this file and the
    # display correspond exactly to IDs in the v101 audit.
    cache = {}
    for item in selected:
        for frame in item["frames"]:
            key = (item["video"], frame)
            if key not in cache:
                cache[key] = fetch_frame(*key)

    (OUT / "review_candidates.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    pages = []
    for start in range(0, len(selected), 4):
        tiles = [make_tile(item, cache) for item in selected[start : start + 4]]
        pages.append(np.vstack(tiles))
    for page_index, page in enumerate(pages, 1):
        cv2.imwrite(str(OUT / f"contact_page_{page_index:02d}.jpg"), page, [cv2.IMWRITE_JPEG_QUALITY, 94])

    counts = Counter(item["video"] for item in selected)
    summary = {
        "audit_version": audit["version"],
        "prior_examples_excluded": len(previously_reviewed),
        "targeted_tracklets": len(selected),
        "videos_covered": len(counts),
        "per_video": dict(counts),
        "criteria": "Stable sub-2.2 px boxes across 3+ detections with weak confidence/small area, or extreme class-specific median aspect ratio; selection is review priority only.",
        "source_frames": "All listed frame IDs refer to canonical sampled 10 FPS source frames. Each candidate strip shows every frame and its box.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
