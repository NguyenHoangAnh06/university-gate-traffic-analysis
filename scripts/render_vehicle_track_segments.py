"""Render every tracked box in selected frame windows for identity review."""
import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from redetect_vehicle_observation_gaps import PROJECT, ROOT, extract_frames, read_csv


def render(clip, source, windows, output):
    video = clip['video_id']
    annotations = {track: {} for track in windows}
    with (source / f'{video}.jsonl').open(encoding='utf-8') as data:
        for i, line in enumerate(data):
            selected = {track for track, (first, _, last) in windows.items() if first <= i <= last}
            if not selected:
                continue
            frame = json.loads(line)
            assert int(frame['canonical_frame_index']) == i
            for row in frame['detections']:
                track = row.get('track_id')
                if track in selected:
                    annotations[track][i] = row['xyxy']
    times = sorted({i for boxes in annotations.values() for i in boxes})
    if not times:
        return
    numbers = {i: k for k, i in enumerate(times, 1)}
    with tempfile.TemporaryDirectory() as directory:
        cache = Path(directory)
        extract_frames(clip, times, cache)
        for track, boxes in annotations.items():
            frames = list(boxes)
            for start in range(0, len(frames), 25):
                panels = []
                for i in frames[start:start + 25]:
                    img = cv2.imread(str(cache / f'{numbers[i]:04d}.jpg'))
                    x, y, u, v = map(round, boxes[i])
                    color = (60, 255, 60) if i < windows[track][1] else (40, 240, 255)
                    cv2.rectangle(img, (x, y), (u, v), color, 1)
                    crop = img[max(0, y-57):v+58, max(0, x-78):u+79]
                    panel = cv2.resize(crop, (250, 150))
                    cv2.putText(panel, str(i), (4, 17), 0, .52, (0, 0, 0), 3)
                    cv2.putText(panel, str(i), (4, 17), 0, .52, (255, 255, 255), 1)
                    panels.append(panel)
                panels.extend([np.zeros_like(panels[0])] * (-len(panels) % 5))
                page = np.vstack([np.hstack(panels[j:j+5]) for j in range(0, len(panels), 5)])
                assert cv2.imwrite(str(output / f'{video}_{track}_{start//25+1}.jpg'), page)
            print(video, track, len(boxes), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, required=True)
    parser.add_argument('--windows', type=Path, required=True,
                        help='JSON mapping a video and track to [first, boundary, last] frame indexes')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = ROOT / f'botsort_by_class_60_repaired_v{args.version}'
    requests = json.loads(args.windows.read_text(encoding='utf-8'))
    clips = {c['video_id']: c for c in read_csv(PROJECT / 'data/manifest.csv')}
    assert requests.keys() <= clips.keys()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(render, clips[v], source, {int(t): frames for t, frames in rows.items()}, args.output)
                for v, rows in requests.items()]
        for job in jobs:
            job.result()


if __name__ == '__main__':
    main()
