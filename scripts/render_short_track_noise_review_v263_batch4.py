"""Render a class-balanced batch of short-track candidates from V263."""

import csv
import json
import math
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review" / "tracker_all13"
GAP = ROOT / "gap_redetection_review"
SOURCE = ROOT / "botsort_by_class_60_repaired_v263"
AUDIT = GAP / "short_track_audit_v263.json"
OUT = GAP / "short_track_noise_review_v263_batch4"
SOURCE_FRAMES = OUT / "source_frames"
FOCUS = OUT / "focus_tracks"
COUNT = 40
VERSION = 263


def load_manifest():
    with (PROJECT / "data" / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        return {row["video_id"]: row for row in csv.DictReader(stream)}


def add_track_ids(value, inherited_video=None, result=None):
    if result is None:
        result = set()
    if isinstance(value, list):
        for item in value:
            add_track_ids(item, inherited_video, result)
        return result
    if not isinstance(value, dict):
        return result
    video = value.get("video") or value.get("video_id") or inherited_video
    if isinstance(video, str):
        for key in ("track_id", "weak_id", "keeper_id", "tracked_id", "candidate_track_id"):
            track_id = value.get(key)
            if track_id is not None:
                try:
                    result.add((video, int(track_id)))
                except (TypeError, ValueError):
                    pass
    for child in value.values():
        if isinstance(child, (dict, list)):
            add_track_ids(child, video, result)
    return result


def collect_previously_reviewed():
    reviewed = set()
    files = []
    for filename in ("review_candidates.json", "candidates.json", "manifest.json"):
        files.extend(GAP.rglob(filename))
    for path in files:
        if OUT.name in path.parts:
            continue
        try:
            reviewed.update(add_track_ids(json.loads(path.read_text(encoding="utf-8"))))
        except (OSError, json.JSONDecodeError):
            continue
    return reviewed


def risk_for(track):
    boxes = track["boxes"]
    areas = [max(0, b[2] - b[0]) * max(0, b[3] - b[1]) for b in boxes]
    widths = [max(0, b[2] - b[0]) for b in boxes]
    heights = [max(0, b[3] - b[1]) for b in boxes]
    confidences = [float(d["conf"]) for d in track["detections"]]
    length = int(track["length"])
    conf = float(np.median(confidences))
    area = float(np.median(areas))
    width = float(np.median(widths))
    height = float(np.median(heights))
    length_risk = {1: 1.0, 2: 0.78, 3: 0.56, 4: 0.34, 5: 0.12}[length]
    conf_risk = max(0.0, min(1.0, (0.50 - conf) / 0.42))
    size_risk = max(0.0, min(1.0, (math.log(6000) - math.log(max(area, 1))) / (math.log(6000) - math.log(60))))
    score = 0.48 * length_risk + 0.34 * conf_risk + 0.18 * size_risk
    flags = []
    if conf < 0.20:
        flags.append("median_conf<0.20")
    if area < 200:
        flags.append("median_box_area<200px2")
    if length == 1:
        flags.append("singleton")
    if all(b[0] < 2 or b[1] < 2 or b[2] > 1918 or b[3] > 1078 for b in boxes):
        flags.append("all_boxes_touch_image_edge")
    track.update({
        "median_conf": round(conf, 4),
        "min_conf": round(min(confidences), 4),
        "median_area_px2": round(area, 1),
        "median_width_px": round(width, 1),
        "median_height_px": round(height, 1),
        "risk_score": round(score, 4),
        "risk_flags": flags,
    })
    return track


def choose_tracks(audit, reviewed):
    ranked = []
    for video, video_data in audit["videos"].items():
        for item in video_data["short_tracks"]:
            if (video, int(item["track_id"])) in reviewed:
                continue
            track = dict(item)
            track["video"] = video
            risk_for(track)
            ranked.append(track)
    ranked.sort(key=lambda row: (-row["risk_score"], row["median_conf"], row["median_area_px2"], row["video"], int(row["track_id"])))
    selected = []
    selected_keys = set()
    by_video = Counter()
    by_class = Counter()
    class_order = ("bus", "truck", "bicycle", "car", "motorcycle", "person")
    per_class_target = 10
    max_per_video = 10
    buckets = {label: {} for label in class_order}
    for track in ranked:
        label = track["class"]
        if label in buckets:
            buckets[label].setdefault(track["video"], []).append(track)
    targets = {label: min(per_class_target, sum(len(items) for items in buckets[label].values())) for label in class_order}
    # Reserve review slots for rare classes first; round-robin across videos to spread coverage.
    for label in class_order:
        cursors = Counter()
        while by_class[label] < targets[label]:
            progress = False
            videos = sorted(buckets[label], key=lambda v: (by_video[v], v))
            for video in videos:
                if by_class[label] >= targets[label]:
                    break
                if by_video[video] >= max_per_video:
                    continue
                items = buckets[label][video]
                while cursors[video] < len(items) and (items[cursors[video]]["video"], int(items[cursors[video]]["track_id"])) in selected_keys:
                    cursors[video] += 1
                if cursors[video] >= len(items):
                    continue
                track = items[cursors[video]]
                cursors[video] += 1
                key = (track["video"], int(track["track_id"]))
                selected_keys.add(key)
                selected.append(track)
                by_video[video] += 1
                by_class[label] += 1
                progress = True
            if not progress:
                break
    # Fill any slots left by a rare class with the next risk-ranked unreviewed tracks.
    for track in ranked:
        if len(selected) >= COUNT:
            break
        label = track["class"]
        key = (track["video"], int(track["track_id"]))
        if key in selected_keys or by_video[track["video"]] >= max_per_video or by_class[label] >= 20:
            continue
        selected_keys.add(key)
        selected.append(track)
        by_video[track["video"]] += 1
        by_class[label] += 1
    if not selected:
        raise RuntimeError(f"No new tracks could be selected after exclusions: {dict(by_class)}")
    return ranked, selected


def make_select_filter(indices):
    runs = []
    for index in sorted(indices):
        if runs and runs[-1][1] == index - 1:
            runs[-1][1] = index
        else:
            runs.append([index, index])
    terms = [f"eq(n,{a})" if a == b else f"between(n,{a},{b})" for a, b in runs]
    while len(terms) > 1:
        terms = [f"max({left},{right})" for left, right in zip(terms[::2], terms[1::2])] + (terms[-1:] if len(terms) % 2 else [])
    return terms[0]


def extract_frames(selected, manifest):
    indices_by_video = {}
    frame_counts = {}
    for track in selected:
        frame_count = len(track["frames"])
        video = track["video"]
        if video not in frame_counts:
            with (SOURCE / f"{video}.jsonl").open(encoding="utf-8") as stream:
                frame_counts[video] = sum(1 for _ in stream)
        for frame in track["frames"]:
            # Keep the observed box frame and neighboring frames for occlusion / motion checks.
            indices_by_video.setdefault(track["video"], set()).update(
                range(max(0, int(frame) - 2), min(frame_counts[video], int(frame) + 3))
            )
    for video, indices_set in indices_by_video.items():
        indices = sorted(
            index for index in indices_set
            if not (SOURCE_FRAMES / f"{video}_f{index:04d}.jpg").exists()
        )
        if not indices:
            print(f"Reused {video}: all context frames already exist", flush=True)
            continue
        row = manifest[video]
        clip_path = (PROJECT.parent / row["source_path"]).resolve()
        if not clip_path.exists():
            raise FileNotFoundError(clip_path)
        filters = ["fps=10:round=up:start_time=0", f"select='{make_select_filter(indices)}'"]
        if row.get("hdr_flag", "").lower() == "true":
            filters.extend(["zscale=t=linear:npl=100", "tonemap=tonemap=hable", "zscale=t=bt709:p=bt709:m=bt709:r=tv"])
        with tempfile.TemporaryDirectory() as temp_dir:
            mask = str(Path(temp_dir) / "%05d.jpg")
            base_cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
            cmd = base_cmd + ["-hwaccel", "cuda", "-i", str(clip_path), "-vf", ",".join(filters), "-fps_mode", "passthrough", "-frames:v", str(len(indices)), mask]
            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError:
                cmd = base_cmd + ["-i", str(clip_path), "-vf", ",".join(filters), "-fps_mode", "passthrough", "-frames:v", str(len(indices)), mask]
                subprocess.run(cmd, check=True)
            extracted = sorted(Path(temp_dir).glob("*.jpg"))
            if len(extracted) != len(indices):
                raise RuntimeError(f"{video}: extracted {len(extracted)} / {len(indices)} requested frames")
            for frame, image_path in zip(indices, extracted):
                image = cv2.imread(str(image_path))
                if image is None:
                    raise RuntimeError(f"Unable to decode image: {image_path}")
                output = SOURCE_FRAMES / f"{video}_f{frame:04d}.jpg"
                if not cv2.imwrite(str(output), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                    raise RuntimeError(f"Unable to write image: {output}")
        print(f"Extracted {video}: {len(indices)} context frames", flush=True)
    return indices_by_video, frame_counts


def draw_box(image, box, color=(0, 255, 80)):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)


def crop_box(image, box):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    pad = max(70, int(max(x2 - x1, y2 - y1) * 1.15))
    xa, ya = max(0, int(x1) - pad), max(0, int(y1) - pad)
    xb, yb = min(width, int(x2) + pad), min(height, int(y2) + pad)
    crop = image[ya:yb, xa:xb].copy()
    draw_box(crop, [x1 - xa, y1 - ya, x2 - xa, y2 - ya])
    return crop


def tile(image, title, subtitle, tile_w=420, tile_h=280):
    h, w = image.shape[:2]
    scale = min((tile_w - 12) / max(w, 1), (tile_h - 56) / max(h, 1))
    resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    canvas = np.full((tile_h, tile_w, 3), 30, dtype=np.uint8)
    cv2.putText(canvas, title[:62], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, subtitle[:62], (6, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 220, 140), 1, cv2.LINE_AA)
    x = (tile_w - resized.shape[1]) // 2
    y = 48 + (tile_h - 48 - resized.shape[0]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


def render(selected, frame_counts):
    rendered_candidates = []
    contact_tiles = []
    for rank, track in enumerate(selected, 1):
        video = track["video"]
        track_id = int(track["track_id"])
        frames = [int(frame) for frame in track["frames"]]
        observations = []
        for frame, detection in zip(frames, track["detections"]):
            source_path = SOURCE_FRAMES / f"{video}_f{frame:04d}.jpg"
            source_image = cv2.imread(str(source_path))
            if source_image is None:
                raise RuntimeError(f"Missing source frame {source_path}")
            crop = crop_box(source_image, detection["xyxy"])
            observations.append(tile(
                crop,
                f"f{frame} | ID{track_id} {track['class']}",
                f"conf={detection['conf']:.2f} | n={len(frames)} | risk={track['risk_score']:.2f}",
                tile_w=360,
                tile_h=263,
            ))
        columns = min(3, max(1, len(observations)))
        rows = math.ceil(len(observations) / columns)
        sheet = np.full((rows * 263, columns * 360, 3), 24, dtype=np.uint8)
        for index, observation in enumerate(observations):
            y = (index // columns) * 263
            x = (index % columns) * 360
            sheet[y:y + 263, x:x + 360] = observation
        filename = f"track_{rank:02d}_{video}_id{track_id}.jpg"
        focus_path = FOCUS / filename
        cv2.imwrite(str(focus_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 93])

        sample_index = min(range(len(frames)), key=lambda i: float(track["detections"][i]["conf"]))
        sample_frame = frames[sample_index]
        sample_row = track["detections"][sample_index]
        sample_image = cv2.imread(str(SOURCE_FRAMES / f"{video}_f{sample_frame:04d}.jpg"))
        contact_tiles.append(tile(
            crop_box(sample_image, sample_row["xyxy"]),
            f"#{rank} {video} ID{track_id} {track['class']} n{len(frames)}",
            f"f{sample_frame} c={track['median_conf']:.2f} area={track['median_area_px2']:.0f} risk={track['risk_score']:.2f}",
        ))
        candidate = dict(track)
        candidate.update({
            "review_index": rank,
            "sample_frame": sample_frame,
            "sample_box": sample_row["xyxy"],
            "evidence_images": [f"focus_tracks/{filename}"],
            "context_frames": sorted({f for frame in frames for f in range(max(0, frame - 2), min(frame_counts[video], frame + 3))}),
            "verdict": "PENDING_VISUAL_REVIEW",
        })
        rendered_candidates.append(candidate)
    for page, start in enumerate(range(0, len(contact_tiles), 12), 1):
        chunk = contact_tiles[start:start + 12]
        rows = []
        for i in range(0, len(chunk), 3):
            row = chunk[i:i + 3]
            while len(row) < 3:
                row.append(np.full_like(contact_tiles[0], 24))
            rows.append(np.hstack(row))
        cv2.imwrite(str(OUT / f"contact_page_{page:02d}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 93])
    return rendered_candidates


def main():
    if OUT.exists() and (OUT / "review_candidates.json").exists():
        raise FileExistsError(f"Review batch already exists: {OUT}")
    integrity = json.loads((SOURCE / "integrity_audit.json").read_text(encoding="utf-8"))
    if integrity.get("status") != "passed" or integrity.get("version") != VERSION:
        raise AssertionError(f"V{VERSION} integrity audit must pass before rendering review images")
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    if int(audit.get("version", -1)) != VERSION:
        raise AssertionError("Short-track audit is not from V263")
    OUT.mkdir(exist_ok=True)
    SOURCE_FRAMES.mkdir(exist_ok=True)
    FOCUS.mkdir(exist_ok=True)
    reviewed = collect_previously_reviewed()
    ranked, selected = choose_tracks(audit, reviewed)
    manifest = load_manifest()
    indices, frame_counts = extract_frames(selected, manifest)
    rendered = render(selected, frame_counts)
    summary = {
        "version": VERSION,
        "source_version": VERSION,
        "review_candidates": len(rendered),
        "short_tracks_available_after_exclusions": len(ranked),
        "excluded_prior_video_track_ids": len(reviewed),
        "classes": dict(Counter(row["class"] for row in rendered)),
        "videos": dict(Counter(row["video"] for row in rendered)),
        "context_source_frames": sum(len(frames) for frames in indices.values()),
        "contact_pages": math.ceil(len(rendered) / 12),
        "focus_sheets": len(rendered),
        "source_integrity": "passed",
        "rule": "Risk ranks review priority only. Candidates are 1-5-box tracklets; no labels were changed. Check the full observed box sequence and neighboring source frames before proposing any removal.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "review_candidates.json").write_text(json.dumps(rendered, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Review batch: {OUT}")


if __name__ == "__main__":
    main()

