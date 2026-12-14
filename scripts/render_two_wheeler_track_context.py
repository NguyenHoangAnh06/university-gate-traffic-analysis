"""Show overlapping two-wheeler boxes and clearer views from their tracks."""
import argparse
import json
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from audit_vehicle_observation_gaps import ROOT
from redetect_vehicle_observation_gaps import PROJECT, extract_frames, read_csv


REVIEW = ROOT / 'vehicle_label_conflicts'


def size_score(box):
    x, y, u, v = box['xyxy']
    w, h = u - x, v - y
    return min(w / 1.4, h)


def read_samples(source, cases):
    ids = {case[field] for case in cases for field in ('suspect_id', 'reference_id')}
    tracks = defaultdict(dict)
    with source.open(encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            frame = json.loads(line)
            assert int(frame['canonical_frame_index']) == i
            for box in frame['detections']:
                track = box.get('track_id')
                if track in ids:
                    assert i not in tracks[track]
                    tracks[track][i] = box
    rows = []
    for case in cases:
        modes = []
        first, *_, last = case['near_frames']
        middle = case['near_frames'][len(case['near_frames']) // 2]
        suspect = case['suspect_id']
        reference = case['reference_id']
        for track in (suspect, reference):
            pool = [(i, box) for i, box in tracks[track].items() if first - 45 <= i <= last + 45]
            chosen = max(pool, key=lambda item: size_score(item[1]))
            modes.append((chosen[0], [chosen[1]]))
        rows.append([modes[0], (first, [tracks[suspect][first], tracks[reference][first]]),
                     (middle, [tracks[suspect][middle], tracks[reference][middle]]),
                     (last, [tracks[suspect][last], tracks[reference][last]]), modes[1]])
    return rows


def render(clip, source, cases, output):
    if not cases:
        return
    sequences = read_samples(source, cases)
    frames = sorted({i for seq in sequences for i, _ in seq})
    numbers = {i: n for n, i in enumerate(frames, 1)}
    panels = []
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp)
        extract_frames(clip, frames, cache)
        for n, seq in enumerate(sequences, 1):
            cells = []
            for i, boxes in seq:
                image = cv2.imread(str(cache / f'{numbers[i]:04d}.jpg'))
                assert image is not None
                positions = np.array([b['xyxy'] for b in boxes])
                x, y = positions[:, :2].min(axis=0)
                u, v = positions[:, 2:].max(axis=0)
                margin = max(26, round(max(u-x, v-y) * .45))
                x0, y0 = max(0, int(x)-margin), max(0, int(y)-margin)
                crop = image[y0:int(v)+margin, x0:int(u)+margin]
                for j, row in enumerate(boxes):
                    left, top, right, bottom = [round(t-o) for t, o in zip(row['xyxy'], (x0, y0, x0, y0))]
                    color = (0, 235, 255) if not j else (60, 255, 60)
                    cv2.rectangle(crop, (left, top), (right, bottom), color, 1)
                panel = cv2.resize(crop, (200, 154))
                suffix = '/'.join(str(row['track_id']) for row in boxes)
                label = f'{n} | {i} | {suffix}'
                cv2.putText(panel, label, (5, 17), 0, .43, (0, 0, 0), 3)
                cv2.putText(panel, label, (5, 17), 0, .43, (255, 255, 255), 1)
                cells.append(panel)
            panels.append(np.hstack(cells))
    video = clip['video_id']
    for start in range(0, len(panels), 6):
        assert cv2.imwrite(str(output / f'{video}_{start//6+1}.jpg'), np.vstack(panels[start:start+6]))
    print(video, len(cases), len(frames), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=48)
    args = parser.parse_args()
    source = ROOT / f'botsort_by_class_60_repaired_v{args.version}'
    cases = json.loads((REVIEW / f'vehicle_fragments_two_wheelers_v{args.version}.json').read_text(
        encoding='utf-8'))
    output = REVIEW / f'two_wheeler_track_context_v{args.version}'
    output.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as executor:
        tasks = []
        for clip in read_csv(PROJECT / 'data/manifest.csv'):
            video = clip['video_id']
            if cases[video]:
                tasks.append(executor.submit(render, clip, source/f'{video}.jsonl', cases[video], output))
        for task in tasks:
            task.result()


if __name__ == '__main__':
    main()
