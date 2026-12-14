"""Plot four exact sampled frames for each possible ID switch."""
import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from redetect_vehicle_observation_gaps import PROJECT, REVIEW, extract_frames, read_csv


def render(clip, cases, target, per_page):
    if not cases:
        return
    video = clip['video_id']
    frames = sorted({sample['frame'] for case in cases for sample in case['samples']})
    numbers = {i: n for n, i in enumerate(frames, 1)}
    with tempfile.TemporaryDirectory() as directory:
        cache = Path(directory)
        extract_frames(clip, frames, cache)
        for start in range(0, len(cases), per_page):
            panels = []
            for index, case in enumerate(cases[start:start + per_page], start + 1):
                crops = []
                boxes = np.array([s['box']['xyxy'] for s in case['samples']])
                center_x, center_y = boxes[:, :2].min(axis=0)
                end_x, end_y = boxes[:, 2:].max(axis=0)
                margin = max(20, int(max(end_x - center_x, end_y - center_y) * .16))
                x0, y0 = max(0, int(center_x) - margin), max(0, int(center_y) - margin)
                x1, y1 = int(end_x) + margin, int(end_y) + margin
                for side, sample in enumerate(case['samples']):
                    frame = sample['frame']
                    image = cv2.imread(str(cache / f'{numbers[frame]:04d}.jpg'))
                    assert image is not None
                    crop = image[y0:y1, x0:x1]
                    x, y, u, v = [round(c - o) for c, o in zip(sample['box']['xyxy'], (x0, y0, x0, y0))]
                    color = (75, 255, 75) if side < 2 else (0, 235, 255)
                    cv2.rectangle(crop, (x, y), (u, v), color, 2)
                    panel = cv2.resize(crop, (240, 146))
                    text = f"{index} / {case['track_id']} / {frame}"
                    cv2.putText(panel, text, (6, 16), 0, .47, (0, 0, 0), 3)
                    cv2.putText(panel, text, (6, 16), 0, .47, (255, 255, 255), 1)
                    crops.append(panel)
                panels.append(np.hstack(crops))
            path = target / f'{video}_{start // per_page + 1:02d}.jpg'
            assert cv2.imwrite(str(path), np.vstack(panels))
    print(video, len(cases), len(frames), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=44)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--static', action='store_true')
    args = parser.parse_args()
    prefix = 'static_object_review' if args.static else 'parked_moving_boundaries'
    report = json.loads((REVIEW / f'{prefix}_v{args.version}.json').read_text(
        encoding='utf-8'))
    folder = 'static_object_review' if args.static else 'parked_moving_review'
    target = REVIEW / f'{folder}_v{args.version}'
    target.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as executor:
        jobs = [
            executor.submit(render, clip, report[clip['video_id']][:args.limit], target, 6)
            for clip in read_csv(PROJECT / 'data/manifest.csv')
        ]
        for job in jobs:
            job.result()


if __name__ == '__main__':
    main()
