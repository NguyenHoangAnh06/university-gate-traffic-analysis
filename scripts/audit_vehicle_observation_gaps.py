"""Find short vehicle gaps supported by motion before and after the gap."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from resolve_vutm_bus_identity_switches import iou


ROOT = Path(__file__).resolve().parents[1] / 'review/tracker_all13'
VEHICLES = {'motorcycle', 'car', 'truck', 'bus'}
LARGE = VEHICLES - {'motorcycle'}


def trajectory(track, left, right):
    times = (left - 1, left, right, right + 1)
    if any(i not in track for i in times):
        return {}
    anchors = [track[i] for i in times]
    if min(row['conf'] for row in anchors) < .40:
        return {}
    if any(row.get('class_review') for row in anchors):
        return {}
    a, b, c, d = [row['xyxy'] for row in anchors]
    scale = min(b[2] - b[0], b[3] - b[1], c[2] - c[0], c[3] - c[1])
    if scale < 9:
        return {}
    elapsed = right - left
    bridge = [(y - x) / elapsed for x, y in zip(b, c)]
    enter = [y - x for x, y in zip(a, b)]
    exit = [y - x for x, y in zip(c, d)]
    uncertainty = max(abs(a - b) for step in (enter, exit) for a, b in zip(step, bridge))
    if uncertainty > max(2.5, scale * .14) or max(map(abs, bridge)) > scale * .45:
        return {}
    if uncertainty * (elapsed - 1) > max(5, scale * .36):
        return {}
    return {i: [round(x + dx * (i - left), 2) for x, dx in zip(b, bridge)]
            for i in range(left + 1, right)}


def coverage(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]))


def matching_rows(box, label, rows):
    family = LARGE if label in LARGE else {label, 'bicycle'}
    candidates = sorted(
        ((iou(box, row['xyxy']), j, row) for j, row in rows if row['class'] in family),
        key=lambda item: -item[0],
    )
    for score, _, row in candidates:
        if row.get('track_id') is not None and score >= .38:
            return 'occupied', None
    if label == 'motorcycle' and any(
        row['class'] in LARGE and coverage(box, row['xyxy']) >= .30 for _, row in rows
    ):
        return 'occluded', None
    if not candidates or candidates[0][0] < .24:
        return 'no_detection', None
    score, index, row = candidates[0]
    competing = candidates[1][0] if len(candidates) >= 2 else 0
    if (row['class'] != label or row.get('track_id') is not None or row.get('class_review')
            or row['conf'] < .20 or score < .77 or score - competing < .20):
        return 'ambiguous_detection', None
    return 'unassigned', {'index': index, 'box': row, 'iou': round(score, 4)}


def audit(path):
    tracks = defaultdict(dict)
    frames = []
    with path.open(encoding='utf-8') as f:
        for i, line in enumerate(f):
            frame = json.loads(line)
            assert int(frame['canonical_frame_index']) == i
            rows = [(j, r) for j, r in enumerate(frame['detections'])
                    if r['class'] in VEHICLES or r['class'] == 'bicycle']
            frames.append(rows)
            for _, row in rows:
                track = row.get('track_id')
                if track is not None and row['class'] in VEHICLES:
                    assert i not in tracks[track]
                    tracks[track][i] = row

    counts = Counter()
    assignments = []
    image_candidates = []
    for track_id, track in tracks.items():
        if len(track) < 10:
            continue
        times = list(track)
        for left, right in zip(times, times[1:]):
            if not 2 <= right - left <= 6:
                continue
            label = track[left]['class']
            counts['short_gaps'] += 1
            centers = trajectory(track, left, right)
            if not centers:
                continue
            counts['smooth_gaps'] += 1
            observations = []
            for i, box in centers.items():
                state, match = matching_rows(box, label, frames[i])
                counts[state] += 1
                observations.append({'frame': i, 'predicted': box, 'state': state, 'match': match})
            case = {'track_id': track_id, 'class': label, 'left': left, 'right': right,
                    'anchors': [track[left], track[right]], 'observations': observations}
            if all(o['state'] == 'unassigned' for o in observations):
                assignments.append(case)
            elif len(observations) <= 3 and all(o['state'] == 'no_detection' for o in observations):
                image_candidates.append(case)
    claims = Counter((o['frame'], o['match']['index']) for c in assignments for o in c['observations'])
    assignments = [c for c in assignments if all(
        claims[o['frame'], o['match']['index']] == 1 for o in c['observations'])]
    return {'counts': dict(counts), 'assignments': assignments, 'image_candidates': image_candidates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=40)
    args = parser.parse_args()
    source = ROOT / f'botsort_by_class_60_repaired_v{args.version}'
    paths = sorted(source.glob('*.jsonl'))
    assert len(paths) == 13
    report = {}
    for path in paths:
        case = audit(path)
        report[path.stem] = case
        print(path.stem, len(case['assignments']), len(case['image_candidates']), case['counts'], flush=True)
    target = ROOT / 'gap_redetection_review' / f'observation_gaps_v{args.version}.json'
    target.write_text(json.dumps(report, separators=(',', ':')), encoding='utf-8')


if __name__ == '__main__':
    main()
