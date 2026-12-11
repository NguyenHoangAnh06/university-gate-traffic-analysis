"""Render full-resolution samples from the V95 unlinked-rider audit."""

import csv
import json
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "review/tracker_all13"
AUDIT = ROOT / "gap_redetection_review/unlinked_rider_tracks_v95.json"
OUTPUT = ROOT / "gap_redetection_review/unlinked_rider_tracks_v95_review"
MAX_PER_PAGE = 12


def main():
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    with (PROJECT / "data/manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        manifest = {row["video_id"]: row for row in csv.DictReader(stream)}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    total = 0

    for video, tiers in audit["videos"].items():
        cases = tiers["strict"]
        if not cases:
            continue
        cases = sorted(cases, key=lambda row: (-row["observations"], row["start"]))
        frame_ids = sorted({row["sample_frame"] for row in cases})
        clip = manifest[video]
        width, height = int(clip["width"]), int(clip["height"])
        source = PROJECT.parent / clip["source_path"]
        filters = [
            "fps=10:round=up:start_time=0",
            "select='" + "+".join(f"eq(n,{frame})" for frame in frame_ids) + "'",
        ]
        if clip["hdr_flag"].lower() == "true":
            filters.extend([
                "zscale=t=linear:npl=100", "tonemap=tonemap=hable",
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
                frame: cv2.imread(str(Path(temporary) / f"{index + 1:04d}.jpg"))
                for index, frame in enumerate(frame_ids)
            }
            if any(image is None for image in images.values()):
                raise RuntimeError(f"Could not read extracted frames for {video}")

        for page_index in range(0, len(cases), MAX_PER_PAGE):
            page = cases[page_index:page_index + MAX_PER_PAGE]
            tiles = []
            for case in page:
                image = images[case["sample_frame"]].copy()
                person_box = case["sample_person_box"]
                bike_box = case["sample_bike_box"]
                px1, py1, px2, py2 = map(lambda value: int(round(value)), person_box)
                bx1, by1, bx2, by2 = map(lambda value: int(round(value)), bike_box)
                cv2.rectangle(image, (px1, py1), (px2, py2), (40, 255, 40), 4)
                cv2.rectangle(image, (bx1, by1), (bx2, by2), (0, 220, 255), 4)
                x1, y1 = max(0, min(px1, bx1) - 80), max(0, min(py1, by1) - 80)
                x2, y2 = min(width, max(px2, bx2) + 80), min(height, max(py2, by2) + 80)
                crop = image[y1:y2, x1:x2]
                canvas = np.zeros((270, 390, 3), dtype=np.uint8)
                scale = min(380 / crop.shape[1], 225 / crop.shape[0])
                new_w, new_h = int(crop.shape[1] * scale), int(crop.shape[0] * scale)
                resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                ox, oy = 5 + (380 - new_w) // 2, 5 + (225 - new_h) // 2
                canvas[oy:oy + new_h, ox:ox + new_w] = resized
                caption = (f"P{case['person_track_id']} M{case['motorcycle_track_id']} "
                           f"f{case['sample_frame']} n{case['observations']} "
                           f"conf {case['person_conf_median']:.2f}/{case['bike_conf_median']:.2f}")
                cv2.putText(canvas, caption, (4, 249), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(canvas, f"move {case['bike_displacement_px']:.0f}px",
                            (4, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 220, 255), 1, cv2.LINE_AA)
                tiles.append(canvas)

            while len(tiles) < MAX_PER_PAGE:
                tiles.append(np.zeros_like(tiles[0]))
            rows = [np.hstack(tiles[index:index + 3]) for index in range(0, MAX_PER_PAGE, 3)]
            path = OUTPUT / f"{video}_strict_{page_index // MAX_PER_PAGE + 1:02}.jpg"
            cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 93])
            total += len(page)
            print(path, len(page), flush=True)

    print("Rendered strict rider pairs:", total, flush=True)


if __name__ == "__main__":
    main()
