"""Find long-lived vehicle boxes that contain another same-class track."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit_vehicle_observation_gaps import ROOT


REVIEW = ROOT / 'vehicle_label_conflicts'
CLASSES = {'motorcycle', 'bicycle', 'car', 'bus', 'truck'}


def stable_track(rows):
    coords = np.array([r['xyxy'] for r in rows.values()])
    centers = (coords[:, :2] + coords[:, 2:])/2
    center = np.median(centers, axis=0)
    extent = np.median(coords[:, 2:]-coords[:, :2], axis=0)
    scale = math.hypot(*extent)
    distances = np.linalg.norm(centers-center, axis=1)
    if np.quantile(distances, .85) <= max(8, .22*scale):
        return center, scale
    return None


def geometry(a, b):
    area_a, area_b = [np.prod(boxes[:, 2:]-boxes[:, :2], axis=1) for boxes in (a, b)]
    common = np.prod(np.maximum(0, np.minimum(a[:, 2:], b[:, 2:]) -
                                np.maximum(a[:, :2], b[:, :2])), axis=1)
    area_ratio = np.maximum(area_a, area_b)/np.minimum(area_a, area_b)
    return common/np.minimum(area_a, area_b), area_ratio, area_a/area_b


def longest_run(frames):
    longest = run = 0
    previous = -2
    for frame in frames:
        run = run + 1 if frame == previous + 1 else 1
        longest = max(longest, run)
        previous = frame
    return longest


def inspect(path, *, include_brief=False):
    tracks = defaultdict(dict)
    labels = {}
    with path.open(encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            frame = json.loads(line)
            assert i == int(frame['canonical_frame_index'])
            for r in frame['detections']:
                t = r.get('track_id')
                if t is not None and r['class'] in CLASSES:
                    tracks[t][i] = r
                    assert labels.setdefault(t, r['class']) == r['class']
    by_class = defaultdict(list)
    for track, rows in tracks.items():
        if len(rows) >= 30 and (stats := stable_track(rows)):
            by_class[labels[track]].append((track, rows, *stats))
    result = []
    minimum_matches = 4 if include_brief else 14
    for label, entries in by_class.items():
        for j, (track, rows, point, scale) in enumerate(entries):
            for other, refs, center, ref_scale in entries[j+1:]:
                if np.linalg.norm(point-center) > max(scale, ref_scale)*.58:
                    continue
                frames = sorted(rows.keys() & refs.keys())
                if len(frames) < minimum_matches:
                    continue
                a = np.array([rows[i]['xyxy'] for i in frames])
                b = np.array([refs[i]['xyxy'] for i in frames])
                cover, ratio, direction = geometry(a,b)
                mask = (cover >= .91) & (ratio >= 1.26) & (ratio <= 4.5)
                matched = np.flatnonzero(mask)
                if len(matched) < minimum_matches:
                    continue
                matching_frames = [frames[k] for k in matched]
                share = len(matched) / len(frames)
                streak = longest_run(matching_frames)
                standard = len(matched) >= 14 and share >= .55
                if not standard and (not include_brief or streak < 4):
                    continue
                dominant = max(np.mean(direction[mask] >= 1), np.mean(direction[mask] <= 1))
                if dominant < .85:
                    continue
                sample_frames = [frames[matched[k]] for k in (0, len(matched)//2, len(matched)-1)]
                case = {
                    'suspect_id': track, 'reference_id': other, 'suspect_class': label,
                    'reference_class': label, 'near_frames': matching_frames,
                    'coverage': round(float(np.median(cover[mask])), 4),
                    'size_ratio': round(float(np.median(ratio[mask])), 4),
                    'samples': [{'frame': i, 'suspect': rows[i], 'reference': refs[i]}
                                for i in sample_frames],
                }
                if include_brief:
                    case.update(overlapping_frames=len(frames), match_share=round(share, 4),
                                longest_run=streak, standard_threshold=standard)
                result.append(case)
    return sorted(result, key=lambda r: -len(r['near_frames']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=51)
    parser.add_argument('--include-brief', action='store_true',
                        help='Also report four or more consecutive nested frames')
    args = parser.parse_args()
    base = ROOT / f'botsort_by_class_60_repaired_v{args.version}'
    paths = sorted(base.glob('*.jsonl'))
    assert len(paths) == 13
    result = {}
    for path in paths:
        cases = inspect(path, include_brief=args.include_brief)
        result[path.stem] = cases
        print(path.stem, len(cases), flush=True)
    suffix = '_including_brief' if args.include_brief else ''
    (REVIEW / f'nested_parked_vehicle_boxes_v{args.version}{suffix}.json').write_text(
        json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
