"""Render recurring stationary person tracks across videos for alias review."""

import csv
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review/tracker_all13"
OUTPUT = ROOT / "cross_video_person_alias_review_v95"
STATIC_REVIEW = ROOT / "gap_redetection_review/static_object_review_v94.json"

# Initial candidates found in the all-video stationary-track audit. Render the
# repeated person-on-sign/poster pattern and close look-alikes at full resolution.
TARGETS = {
    "hust_003": {53478},
    "neu_003": {70752, 71130},
    "huce_001": {516},
}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    static = json.loads(STATIC_REVIEW.read_text(encoding="utf-8"))
    with (PROJECT / "data/manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        manifest = {row["video_id"]: row for row in csv.DictReader(stream)}

    all_metrics = []
    for video, track_ids in TARGETS.items():
        candidates = {
            item["track_id"]: item
            for item in static[video]
            if item["class"] == "person" and item["track_id"] in track_ids
        }
        missing = track_ids - candidates.keys()
        if missing:
            raise RuntimeError(f"Missing static candidates for {video}: {sorted(missing)}")

        selected = []
        for track_id in sorted(track_ids):
            item = candidates[track_id]
            selected.extend({"track_id": track_id, "item": item, "sample": sample}
                            for sample in item["samples"])
        frame_ids = sorted({row["sample"]["frame"] for row in selected})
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

            panels = []
            for track_id in sorted(track_ids):
                item = candidates[track_id]
                reference = item["samples"][1]["box"]["xyxy"]
                x1, y1, x2, y2 = map(lambda value: int(round(value)), reference)
                pad_x = max(36, int((x2 - x1) * 0.8))
                pad_y = max(40, int((y2 - y1) * 0.6))
                sample_panels = []
                for sample in item["samples"]:
                    frame = sample["frame"]
                    row = sample["box"]
                    image = images[frame].copy()
                    left, top, right, bottom = map(lambda value: int(round(value)), row["xyxy"])
                    cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 3)
                    xa, ya = max(0, left - pad_x), max(0, top - pad_y)
                    xb, yb = min(width, right + pad_x), min(height, bottom + pad_y)
                    crop = image[ya:yb, xa:xb]
                    canvas = np.zeros((420, 560, 3), dtype=np.uint8)
                    scale = min(540 / crop.shape[1], 390 / crop.shape[0])
                    new_width = int(crop.shape[1] * scale)
                    new_height = int(crop.shape[0] * scale)
                    resized = cv2.resize(crop, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
                    offset_y = 10 + (390 - new_height) // 2
                    offset_x = 10 + (540 - new_width) // 2
                    canvas[offset_y:offset_y + new_height, offset_x:offset_x + new_width] = resized
                    title = (f"{video} ID {track_id} frame {frame} | "
                             f"{item['observations']} obs | conf {row['conf']:.2f}")
                    cv2.putText(canvas, title, (8, 412), cv2.FONT_HERSHEY_SIMPLEX,
                                0.48, (255, 255, 255), 1, cv2.LINE_AA)
                    sample_panels.append(canvas)

                panels.append(np.hstack(sample_panels))
                all_metrics.append({
                    "video": video,
                    "track_id": track_id,
                    "frames": [sample["frame"] for sample in item["samples"]],
                    "observations": item["observations"],
                    "median_conf": item["median_conf"],
                    "priority": item["priority"],
                    "xyxy_samples": [sample["box"]["xyxy"] for sample in item["samples"]],
                })

        output_image = OUTPUT / f"{video}_person_static_candidates.jpg"
        cv2.imwrite(str(output_image), np.vstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 94])
        print(output_image, flush=True)

    (OUTPUT / "audit.json").write_text(
        json.dumps({"source": "static_object_review_v94", "candidates": all_metrics}, indent=2),
        encoding="utf-8",
    )
    print(f"Rendered {len(all_metrics)} candidate tracks across {len(TARGETS)} videos", flush=True)


if __name__ == "__main__":
    main()
