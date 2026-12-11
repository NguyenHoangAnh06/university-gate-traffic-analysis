"""Detect reciprocal vehicle ID switches using motion on both sides of a boundary."""
import argparse
import json
import math
from collections import defaultdict

from audit_vehicle_observation_gaps import ROOT, VEHICLES


def center(row):
    x, y, u, v = row['xyxy']
    return ((x + u) / 2, (y + v) / 2)


def size(row):
    x, y, u, v = row['xyxy']
    return math.hypot(u - x, v - y)


def extrapolate(origin, previous):
    return (2 * origin[0] - previous[0], 2 * origin[1] - previous[1])


def bounded_motion(a, b, c, scale):
    return math.dist(extrapolate(b, a), c) <= max(2.5, .14 * scale)


def link_error(left, right):
    size_left, point_left, projected_forward = left
    size_right, point_right, projected_backward = right
    scale = min(size_left, size_right)
    if not .63 <= size_left / size_right <= 1.59:
        return math.inf
    return max(math.dist(projected_forward, point_right),
               math.dist(projected_backward, point_left)) / scale


def suspect_links(track, track_id, events):
    for i, current in track.items():
        if not all(j in track for j in (i-2, i-1, i+1, i+2, i+3)):
            continue
        span = [track[j] for j in range(i - 2, i + 4)]
        if any(row['conf'] < .35 or row.get('class_review') for row in span):
            continue
        a, b, c, d, e, f = [center(row) for row in span]
        left_scale = size(current)
        right_scale = size(span[3])
        if min(left_scale, right_scale) < 15:
            continue
        if not bounded_motion(a, b, c, left_scale) or not bounded_motion(f, e, d, right_scale):
            continue
        left = (left_scale, c, extrapolate(c, b))
        right = (right_scale, d, extrapolate(d, e))
        error = link_error(left, right)
        if error >= .20:
            events[i, current['class']].append((track_id, left, right, error))


def audit(path):
    tracks = defaultdict(dict)
    with path.open(encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            frame = json.loads(line)
            assert int(frame['canonical_frame_index']) == i
            for row in frame['detections']:
                track = row.get('track_id')
                if track is not None and row['class'] in VEHICLES:
                    tracks[track][i] = row

    events = defaultdict(list)
    for track_id, track in tracks.items():
        if len(track) >= 8:
            suspect_links(track, track_id, events)

    pairs = []
    for (i, label), rows in events.items():
        for j, (ta, a_left, a_right, a_error) in enumerate(rows):
            for tb, b_left, b_right, b_error in rows[j + 1:]:
                if math.dist(a_left[1], b_left[1]) > max(a_left[0], b_left[0]) * 1.4:
                    continue
                a_swapped = link_error(a_left, b_right)
                b_swapped = link_error(b_left, a_right)
                if a_swapped > min(.16, a_error * .52) or b_swapped > min(.16, b_error * .52):
                    continue
                pairs.append({
                    'boundary_after_frame': i, 'track_ids': [ta, tb], 'class': label,
                    'original_errors': [round(a_error, 4), round(b_error, 4)],
                    'swapped_errors': [round(a_swapped, 4), round(b_swapped, 4)],
                    'samples': [{'frame': n, 'a': tracks[ta][n], 'b': tracks[tb][n]}
                                for n in range(i - 2, i + 4)],
                })
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=40)
    args = parser.parse_args()
    source = ROOT / f'botsort_by_class_60_repaired_v{args.version}'
    paths = sorted(source.glob('*.jsonl'))
    assert len(paths) == 13
    report = {}
    for path in paths:
        report[path.stem] = audit(path)
        print(path.stem, len(report[path.stem]), flush=True)
    target = ROOT / 'gap_redetection_review' / f'reciprocal_switches_v{args.version}.json'
    target.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
