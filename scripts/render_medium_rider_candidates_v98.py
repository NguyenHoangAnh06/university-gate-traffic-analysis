"""Render representative lower-confidence rider associations from the V95 audit."""

import json
from pathlib import Path

import cv2
import numpy as np

from redetect_vehicle_observation_gaps import PROJECT, REVIEW, extract_frames, read_csv


AUDIT = REVIEW / "unlinked_rider_tracks_v95.json"
OUTPUT = REVIEW / "medium_rider_candidates_v98_review"
MIN_MEDIAN_PERSON = 0.45
MIN_MEDIAN_BIKE = 0.45
MAX_PER_VIDEO = 12


def main():
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    manifest = {row["video_id"]: row for row in read_csv(PROJECT / "data/manifest.csv")}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rendered = 0
    for video, tiers in audit["videos"].items():
        cases = [case for case in tiers["medium"]
                 if case["person_conf_median"] >= MIN_MEDIAN_PERSON
                 and case["bike_conf_median"] >= MIN_MEDIAN_BIKE]
        cases.sort(key=lambda c: (-c["observations"], -min(c["person_conf_median"], c["bike_conf_median"]), c["start"]))
        cases = cases[:MAX_PER_VIDEO]
        if not cases:
            continue
        clip = manifest[video]
        frames = sorted({case["sample_frame"] for case in cases})
        folder = OUTPUT / f"{video}_frames"
        folder.mkdir(exist_ok=True)
        extract_frames(clip, frames, folder)
        images = {frame: cv2.imread(str(folder / f"{i + 1:04d}.jpg"))
                  for i, frame in enumerate(frames)}
        if any(image is None for image in images.values()):
            raise RuntimeError(f"Could not read extracted frames for {video}")

        tiles = []
        for case in cases:
            image = images[case["sample_frame"]].copy()
            person = list(map(lambda x: int(round(x)), case["sample_person_box"]))
            bike = list(map(lambda x: int(round(x)), case["sample_bike_box"]))
            cv2.rectangle(image, person[:2], person[2:], (40, 255, 40), 3)
            cv2.rectangle(image, bike[:2], bike[2:], (0, 220, 255), 3)
            x0 = max(0, min(person[0], bike[0]) - 90)
            y0 = max(0, min(person[1], bike[1]) - 90)
            x1 = min(image.shape[1], max(person[2], bike[2]) + 90)
            y1 = min(image.shape[0], max(person[3], bike[3]) + 90)
            crop = image[y0:y1, x0:x1]
            canvas = np.zeros((270, 390, 3), dtype=np.uint8)
            scale = min(380 / crop.shape[1], 220 / crop.shape[0])
            resized = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)),
                                 interpolation=cv2.INTER_CUBIC)
            ox, oy = 5 + (380 - resized.shape[1]) // 2, 5 + (220 - resized.shape[0]) // 2
            canvas[oy:oy + resized.shape[0], ox:ox + resized.shape[1]] = resized
            label = (f"P{case['person_track_id']} M{case['motorcycle_track_id']} "
                     f"f{case['sample_frame']} n{case['observations']} "
                     f"c{case['person_conf_median']:.2f}/{case['bike_conf_median']:.2f}")
            cv2.putText(canvas, label, (4, 246), cv2.FONT_HERSHEY_SIMPLEX, .44,
                        (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"move {case['bike_displacement_px']:.0f}px", (4, 264),
                        cv2.FONT_HERSHEY_SIMPLEX, .4, (160, 220, 255), 1, cv2.LINE_AA)
            tiles.append(canvas)
        while len(tiles) < 12:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, 12, 3)])
        path = OUTPUT / f"{video}_top12.jpg"
        cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])
        rendered += len(cases)
        print(video, len(cases), path, flush=True)
    print("Rendered representative medium rider cases:", rendered, flush=True)


if __name__ == "__main__":
    main()
