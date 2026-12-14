"""Render exact canonical frames for reviewing overlapping vehicle IDs."""
import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from audit_parked_vehicle_identity_switches import ROOT
from cvat_import_full_video_prelabels import read_csv


PROJECT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / 'vehicle_label_conflicts'


def render(clip, candidates, output):
    video = clip['video_id']
    frame_indexes = sorted({s['frame'] for r in candidates for s in r['samples']})
    numbers = {i: n for n, i in enumerate(frame_indexes, 1)}
    select = '+'.join(f'eq(n,{i})' for i in frame_indexes)
    filters = ['fps=10:round=up:start_time=0', f"select='{select}'"]
    if clip['hdr_flag'].lower() == 'true':
        filters.extend(['zscale=t=linear:npl=100', 'tonemap=tonemap=hable',
                        'zscale=t=bt709:p=bt709:m=bt709:r=tv'])

    with tempfile.TemporaryDirectory() as directory:
        cache = Path(directory)
        subprocess.run([
            'ffmpeg', '-y', '-loglevel', 'error', '-hwaccel', 'cuda',
            '-i', str(PROJECT.parent / clip['source_path']),
            '-vf', ','.join(filters), '-fps_mode', 'passthrough',
            '-frames:v', str(len(frame_indexes)), str(cache / '%04d.jpg'),
        ], check=True)
        panels = []
        for case in candidates:
            for sample in case['samples']:
                index = sample['frame']
                image = cv2.imread(str(cache / f'{numbers[index]:04d}.jpg'))
                assert image is not None, (video, index)
                a = sample['suspect']['xyxy']
                b = sample['reference']['xyxy']
                x, y = min(a[0], b[0]), min(a[1], b[1])
                u, v = max(a[2], b[2]), max(a[3], b[3])
                for box, color in [(a, (0, 230, 255)), (b, (50, 255, 50))]:
                    left, top, right, bottom = map(round, box)
                    cv2.rectangle(image, (left, top), (right, bottom), color, 1)
                margin = max(14, round(max(u - x, v - y) * .22))
                crop = image[max(0, round(y) - margin):round(v) + margin,
                             max(0, round(x) - margin):round(u) + margin]
                panel = cv2.resize(crop, (320, 205))
                suspect_id = case['suspect_id']
                title = (f"{index} | {case['suspect_class']} {suspect_id if suspect_id is not None else 'no ID'} / "
                         f"{case['reference_class']} {case['reference_id']}")
                cv2.putText(panel, title, (6, 20), 0, .46, (0, 0, 0), 3)
                cv2.putText(panel, title, (6, 20), 0, .46, (255, 255, 255), 1)
                panels.append(panel)
        per_page = 18
        for start in range(0, len(panels), per_page):
            page = panels[start:start + per_page]
            page.extend([np.zeros_like(page[0])] * (-len(page) % 3))
            sheet = np.vstack([np.hstack(page[j:j + 3]) for j in range(0, len(page), 3)])
            assert cv2.imwrite(str(output / f'{video}_{start // per_page + 1}.jpg'), sheet)
    print(f'{video}: {len(candidates)} candidates, {len(frame_indexes)} frames', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=30)
    parser.add_argument('--minimum-overlap-frames', type=int, default=3)
    parser.add_argument('--video', action='append')
    parser.add_argument('--limit', type=int)
    kind_options = parser.add_mutually_exclusive_group()
    kind_options.add_argument('--same-class', action='store_true')
    kind_options.add_argument('--untracked', action='store_true')
    kind_options.add_argument('--nested', action='store_true')
    parser.add_argument('--two-wheelers', action='store_true')
    args = parser.parse_args()
    kind = 'vehicle_fragments'
    if args.same_class:
        kind += '_same_class'
    elif args.untracked:
        kind = 'untracked_vehicle_duplicates'
    elif args.nested:
        kind = 'nested_parked_vehicle_boxes'
    if args.two_wheelers:
        kind += '_two_wheelers'
    report = json.loads((REVIEW / f'{kind}_v{args.version}.json').read_text())
    output = REVIEW / f'{kind}_v{args.version}_review_min{args.minimum_overlap_frames}'
    output.mkdir(exist_ok=True)
    jobs = []
    for clip in read_csv(PROJECT / 'data/manifest.csv'):
        video = clip['video_id']
        if args.video and video not in args.video:
            continue
        cases = report[video]
        if args.untracked:
            cases = [
                {'suspect_id': None, 'suspect_class': group['duplicate_class'],
                 'reference_id': group['track_id'], 'reference_class': group['reference_class'],
                 'near_frames': [row['frame'] for row in group['samples']],
                 'samples': [
                     {'frame': row['frame'], 'suspect': row['box'], 'reference': row['reference']}
                     for row in (group['samples'][0], group['samples'][len(group['samples']) // 2],
                                 group['samples'][-1])
                 ]}
                for group in cases
            ]
        candidates = [r for r in cases if len(r['near_frames']) >= args.minimum_overlap_frames]
        if candidates:
            ordered = sorted(candidates, key=lambda r: -len(r['near_frames']))
            jobs.append((clip, ordered[:args.limit]))
    with ThreadPoolExecutor(max_workers=3) as executor:
        tasks = [executor.submit(render, clip, cases, output) for clip, cases in jobs]
        for task in tasks:
            task.result()


if __name__ == '__main__':
    main()
