"""Rank track boundaries where a stopped box and a moving vehicle may share an ID."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from audit_reciprocal_vehicle_id_switches import center, size
from audit_vehicle_observation_gaps import ROOT, VEHICLES


def motion(rows):
    speeds = []
    for (a, left), (b, right) in zip(rows, rows[1:]):
        if 1 <= b - a <= 3:
            scale = (size(left) + size(right)) / 2
            speeds.append(math.dist(center(left), center(right)) / ((b - a) * scale))
    return median(speeds) if len(speeds) >= 3 else None


def width(row):
    x, _, u, _ = row['xyxy']
    return u - x


def inspect(path, minimum_gap=5, maximum_gap=40):
    tracks = defaultdict(list)
    with path.open(encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            frame = json.loads(line)
            assert int(frame['canonical_frame_index']) == i
            for row in frame['detections']:
                track = row.get('track_id')
                if track is not None and row['class'] in VEHICLES:
                    tracks[track].append((i, row))
    candidates = []
    for track, rows in tracks.items():
        for j, ((a, left), (b, right)) in enumerate(zip(rows, rows[1:])):
            if not (minimum_gap <= b - a <= maximum_gap and j >= 4 and len(rows) >= j + 6):
                continue
            if min(width(left), width(right)) < 17:
                continue
            before, after = rows[j - 4:j + 1], rows[j + 1:j + 6]
            before_speed, after_speed = motion(before), motion(after)
            if before_speed is None or after_speed is None:
                continue
            slow, fast = sorted((before_speed, after_speed))
            if slow > .073 or fast < .11 or fast < slow * 2.1:
                continue
            local_widths = [median(width(row) for _, row in part) for part in (before, after)]
            width_ratio = max(local_widths) / min(local_widths)
            displacement = math.dist(center(left), center(right)) / min(size(left), size(right))
            if width_ratio < 1.28 and displacement < .53:
                continue
            candidates.append({
                'track_id': track, 'class': left['class'], 'left': a, 'right': b,
                'before_speed': round(before_speed, 4), 'after_speed': round(after_speed, 4),
                'width_ratio': round(width_ratio, 4), 'displacement': round(displacement, 4),
                'priority': round((fast - slow) * max(width_ratio, displacement), 4),
                'samples': [{'frame': i, 'box': row} for i, row in (before[0], before[-1], after[0], after[-1])],
            })
    return sorted(candidates, key=lambda row: -row['priority'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=44)
    parser.add_argument('--minimum-gap', type=int, default=5)
    parser.add_argument('--maximum-gap', type=int, default=40)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not 2 <= args.minimum_gap <= args.maximum_gap:
        parser.error('require 2 <= minimum gap <= maximum gap')
    source = ROOT / f'botsort_by_class_60_repaired_v{args.version}'
    data = {}
    paths = sorted(source.glob('*.jsonl'))
    assert len(paths) == 13
    for path in paths:
        cases = inspect(path, args.minimum_gap, args.maximum_gap)
        data[path.stem] = cases
        print(path.stem, len(cases), flush=True)
    target = args.output or ROOT / 'gap_redetection_review' / f'parked_moving_boundaries_v{args.version}.json'
    target.write_text(json.dumps(data, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
