"""Rank stationary person tracks by temporal texture consistency across clips.

This is a review-aid audit, not an automatic deletion rule. A real person can
stand still, so a static-patch score only prioritizes cases for visual review.
"""

import csv
import json
import subprocess
import tempfile
from pathlib import Path
from statistics import median

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review/tracker_all13"
STATIC_REVIEW = ROOT / "gap_redetection_review/static_object_review_v94.json"
OUTPUT = ROOT / "cross_video_person_alias_review_v95"


def box_iqr(rows):
    return {
        "x1_range": round(max(r[0] for r in rows) - min(r[0] for r in rows), 2),
        "y1_range": round(max(r[1] for r in rows) - min(r[1] for r in rows), 2),
        "x2_range": round(max(r[2] for r in rows) - min(r[2] for r in rows), 2),
        "y2_range": round(max(r[3] for r in rows) - min(r[3] for r in rows), 2),
    }


def mean_abs_difference(a, b):
    return float(cv2.absdiff(a, b).mean()) if a.size else 0.0


def patch_differences(images, reference_box):
    x1, y1, x2, y2 = map(lambda value: int(round(value)), reference_box)
    height, width = images[0].shape[:2]
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    pad_x, pad_y = max(12, x2 - x1), max(12, y2 - y1)
    rx1, rx2 = max(0, x1 - pad_x), min(width, x2 + pad_x)
    ry1, ry2 = max(0, y1 - pad_y), min(height, y2 + pad_y)
    roi_patches, ring_patches = [], []
    for image in images:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        roi = gray[y1:y2, x1:x2]
        ring = gray[ry1:ry2, rx1:rx2].copy()
        ring[y1 - ry1:y2 - ry1, x1 - rx1:x2 - rx1] = 0
        roi_patches.append(roi)
        ring_patches.append(ring)
    roi_diffs, ring_diffs = [], []
    for i in range(len(images)):
        for j in range(i + 1, len(images)):
            roi_diffs.append(mean_abs_difference(roi_patches[i], roi_patches[j]))
            ring_diffs.append(mean_abs_difference(ring_patches[i], ring_patches[j]))
    roi_median = median(roi_diffs) if roi_diffs else 0.0
    ring_median = median(ring_diffs) if ring_diffs else 0.0
    return roi_median, ring_median, roi_median / max(ring_median, 1e-6)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    review = json.loads(STATIC_REVIEW.read_text(encoding="utf-8"))
    with (PROJECT / "data/manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        manifest = {row["video_id"]: row for row in csv.DictReader(stream)}

    result = {}
    for video, candidates in review.items():
        people = [row for row in candidates if row["class"] == "person"]
        if not people:
            continue
        frame_ids = sorted({sample["frame"] for item in people for sample in item["samples"]})
        clip = manifest[video]
        width, height = int(clip["width"]), int(clip["height"])
        source = PROJECT.parent / clip["source_path"]
        filters = [
            "fps=10:round=up:start_time=0",
            "select='" + "+".join(f"eq(n,{frame})" for frame in frame_ids) + "'",
        ]
        if clip["hdr_flag"].lower() == "true":
            filters.extend([
                "zscale=t=linear:npl=100",
                "tonemap=tonemap=hable",
                "zscale=t=bt709:p=bt709:m=bt709:r=tv",
            ])
        with tempfile.TemporaryDirectory() as temporary:
            command = [
                "ffmpeg", "-y", "-loglevel", "error", "-hwaccel", "cuda", "-i", str(source),
                "-vf", ",".join(filters), "-fps_mode", "passthrough",
                "-frames:v", str(len(frame_ids)), str(Path(temporary) / "%04d.jpg"),
            ]
            subprocess.run(command, check=True)
            images = {
                frame: cv2.imread(str(Path(temporary) / f"{position + 1:04d}.jpg"))
                for position, frame in enumerate(frame_ids)
            }
            if any(image is None for image in images.values()):
                raise RuntimeError(f"Could not read extracted frames for {video}")

        records = []
        for item in people:
            samples = item["samples"]
            boxes = [sample["box"]["xyxy"] for sample in samples]
            reference = [median(box[axis] for box in boxes) for axis in range(4)]
            selected_images = [images[sample["frame"]] for sample in samples]
            inside_diff, ring_diff, static_ratio = patch_differences(selected_images, reference)
            area = max(0.0, reference[2] - reference[0]) * max(0.0, reference[3] - reference[1])
            records.append({
                "video": video,
                "track_id": item["track_id"],
                "frames": [sample["frame"] for sample in samples],
                "observations": item["observations"],
                "median_conf": item["median_conf"],
                "priority": item["priority"],
                "box_area_px": round(area, 1),
                "box_ranges_px": box_iqr(boxes),
                "patch_median_absdiff": round(inside_diff, 3),
                "local_ring_median_absdiff": round(ring_diff, 3),
                "patch_to_ring_diff_ratio": round(static_ratio, 4),
            })
        result[video] = sorted(records, key=lambda row: (row["patch_to_ring_diff_ratio"], -row["observations"]))
        print(video, len(records), "people; lowest patch/ring ratios:",
              [(r["track_id"], r["patch_to_ring_diff_ratio"], r["observations"]) for r in result[video][:4]],
              flush=True)

    output = OUTPUT / "static_person_texture_audit_v95.json"
    output.write_text(json.dumps({
        "method": "median pairwise grayscale patch difference divided by local-ring difference across four sampled frames",
        "warning": "ranking only; a still person can also have low temporal difference",
        "videos": result,
    }, indent=2), encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
