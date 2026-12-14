"""Render every remaining 1–5 box tracklet created by the nested-box repair."""

import csv
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[4]
ROOT = PROJECT / "review" / "tracker_all13"
OUTPUT = ROOT / "gap_redetection_review" / "short_track_residuals_v110_review"
TARGETS = {"neu_001": {63396}, "neu_002": {41094}, "neu_003": {60786}}
TILE_W, TILE_H = 1200, 900


def frame_expression(indexes):
    runs = []
    for index in indexes:
        if runs and runs[-1][1] == index - 1:
            runs[-1][1] = index
        else:
            runs.append([index, index])
    terms = [f"eq(n,{a})" if a == b else f"between(n,{a},{b})" for a, b in runs]
    while len(terms) > 1:
        terms = [f"max({a},{b})" for a, b in zip(terms[::2], terms[1::2])] + (
            terms[-1:] if len(terms) % 2 else []
        )
    return terms[0]


def render_video(video, clip, target_ids, audit, labels):
    data = audit[video]
    tracks = [row for row in data["short_tracks"] if row["track_id"] in target_ids]
    if {row["track_id"] for row in tracks} != target_ids:
        raise AssertionError(f"Missing targeted residual tracks for {video}")
    wanted = sorted({frame for row in tracks for frame in row["frames"]})
    numbers = {frame: index for index, frame in enumerate(wanted, 1)}
    target_by_frame = {frame: tid for row in tracks for frame, tid in zip(row["frames"], [row["track_id"]] * len(row["frames"]))}
    path = PROJECT.parent / clip["source_path"]
    filters = ["fps=10:round=up:start_time=0", f"select='{frame_expression(wanted)}'"]
    if clip["hdr_flag"].lower() == "true":
        filters.extend(["zscale=t=linear:npl=100", "tonemap=tonemap=hable",
                        "zscale=t=bt709:p=bt709:m=bt709:r=tv"])
    panels = []
    with tempfile.TemporaryDirectory(prefix=f"short_residual_{video}_") as tmp:
        cache = Path(tmp)
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-hwaccel", "cuda", "-i", str(path),
            "-vf", ",".join(filters), "-fps_mode", "passthrough", "-frames:v", str(len(wanted)),
            str(cache / "%04d.jpg"),
        ], check=True)
        for frame in wanted:
            image = cv2.imread(str(cache / f"{numbers[frame]:04d}.jpg"))
            if image is None:
                raise AssertionError(f"Missing extracted source frame {video}:{frame}")
            record_rows = labels[video][frame]
            target_id = target_by_frame[frame]
            target = next(row for row in record_rows if row.get("track_id") == target_id)
            x1, y1, x2, y2 = target["xyxy"]
            margin = max(120, int(max(x2 - x1, y2 - y1) * 2.5))
            left = max(0, int(x1) - margin)
            top = max(0, int(y1) - margin)
            right = min(image.shape[1], int(x2) + margin)
            bottom = min(image.shape[0], int(y2) + margin)
            crop = image[top:bottom, left:right].copy()
            for row in record_rows:
                if row.get("class") != "person" or row.get("track_id") is None:
                    continue
                color = (45, 240, 80) if row.get("track_id") == target_id else (255, 150, 40)
                a, b, c, d = [int(round(v)) for v in row["xyxy"]]
                cv2.rectangle(crop, (a - left, b - top), (c - left, d - top), color, 2)
                if row.get("track_id") != target_id:
                    label = str(row.get("track_id"))
                    cv2.putText(crop, label, (a - left, max(12, b - top - 3)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            canvas = np.zeros((TILE_H, TILE_W, 3), dtype=np.uint8)
            scale = min((TILE_W - 12) / max(1, crop.shape[1]), (TILE_H - 36) / max(1, crop.shape[0]))
            resized = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))),
                                 interpolation=cv2.INTER_CUBIC)
            ox, oy = (TILE_W - resized.shape[1]) // 2, 5 + (TILE_H - 36 - resized.shape[0]) // 2
            canvas[oy:oy + resized.shape[0], ox:ox + resized.shape[1]] = resized
            title = f"{video} · frame {frame} · residual ID {target_id}"
            cv2.putText(canvas, title, (5, TILE_H - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(canvas)
    while len(panels) % 3:
        panels.append(np.zeros_like(panels[0]))
    sheet = np.vstack([np.hstack(panels[i:i + 3]) for i in range(0, len(panels), 3)])
    path_out = OUTPUT / f"{video}_residuals.jpg"
    if not cv2.imwrite(str(path_out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise RuntimeError(f"Could not write {path_out}")
    print(video, "frames", wanted, "saved", path_out, flush=True)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with (PROJECT / "data" / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            manifest[row["video_id"]] = row
    audit_path = ROOT / "gap_redetection_review" / "short_track_audit_v110.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))["videos"]
    labels = {}
    for video, ids in TARGETS.items():
        labels[video] = []
        with (ROOT / "botsort_by_class_60_repaired_v110" / f"{video}.jsonl").open(encoding="utf-8") as stream:
            for frame_index, line in enumerate(stream):
                record = json.loads(line)
                if int(record["canonical_frame_index"]) != frame_index:
                    raise AssertionError(f"Noncanonical frame at {video}:{frame_index}")
                labels[video].append(record["detections"])
        render_video(video, manifest[video], ids, {video: audit[video]}, labels)


if __name__ == "__main__":
    main()
