"""Look for a distinct ID following the vehicle present on the other side of a gap."""
import argparse
import json
from collections import defaultdict
from statistics import median

from audit_vehicle_observation_gaps import ROOT
from resolve_vutm_bus_identity_switches import iou


REVIEW = ROOT / 'gap_redetection_review'


def motion(points):
    steps = [[(b - a) / (right - left) for a, b in zip(old['xyxy'], new['xyxy'])]
             for (left, old), (right, new) in zip(points, points[1:]) if right-left <= 2]
    if len(steps) < 2:
        return
    return [median(step[k] for step in steps) for k in range(4)]


def estimate(box, step, delta):
    # Dampen extrapolation beyond the short observation window.
    dt = min(abs(delta), 7) * (1 if delta > 0 else -1)
    projected = [a + dt * b for a, b in zip(box, step)]
    if projected[0] >= projected[2] or projected[1] >= projected[3]:
        return box
    return projected


def inspect(source, candidates):
    if not candidates:
        return []
    target_frames = {i for case in candidates for side in ('left', 'right')
                     for i in range(max(0, case[side]-5), case[side]+6)}
    observations = {}
    with source.open(encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            if i not in target_frames:
                continue
            d = json.loads(line)
            assert int(d['canonical_frame_index']) == i
            observations[i] = {r['track_id']: r for r in d['detections']
                               if r.get('track_id') is not None}
    proposed = []
    for index, case in enumerate(candidates, 1):
        track = case['track_id']
        start, end = case['left'], case['right']
        for a, b, direction in ((start, end, 1), (end, start, -1)):
            anchor = observations[a][track]
            span = sorted(a - direction*k for k in range(6))
            points = [(i, observations[i][track]) for i in span if track in observations.get(i, {})]
            step = motion(points)
            if step is None:
                continue
            retention = []
            scores = defaultdict(list)
            for shift in (0, 1, 2):
                i = b + direction*shift
                nearby = observations.get(i, {})
                projected = estimate(anchor['xyxy'], step, i-a)
                current = nearby.get(track)
                if current:
                    retention.append(iou(projected, current['xyxy']))
                for alternative, box in nearby.items():
                    if alternative == track or box['class'] != case['class']:
                        continue
                    score = iou(projected, box['xyxy'])
                    if score >= .51:
                        scores[alternative].append({'frame': i, 'box': box, 'iou': round(score, 4)})
            retained = max(retention, default=1)
            matches = [(median(o['iou'] for o in rows), alternative, rows)
                       for alternative, rows in scores.items() if len(rows) >= 2]
            matches.sort(reverse=True)
            if matches:
                score, other, rows = matches[0]
                second = matches[1][0] if len(matches) > 1 else 0
                if score >= .60 and score-retained >= .26 and score-second >= .12:
                    proposed.append({'rank': index, 'track_id': track, 'left': start, 'right': end,
                                     'direction': direction, 'alternative_id': other,
                                     'score': round(score, 4), 'retained_score': round(retained, 4),
                                     'anchor': {'frame': a, 'box': anchor},
                                     'competing': {'frame': b, 'box': observations[b][track]},
                                     'alternative': rows})
    return sorted(proposed, key=lambda c: c['score']-c['retained_score'], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=45)
    args = parser.parse_args()
    source = ROOT / f'botsort_by_class_60_repaired_v{args.version}'
    candidates = json.loads((REVIEW / f'parked_moving_boundaries_v{args.version}.json').read_text(
        encoding='utf-8'))
    paths = sorted(source.glob('*.jsonl'))
    assert len(paths) == len(candidates) == 13
    results = {}
    for path in paths:
        cases = inspect(path, candidates[path.stem])
        results[path.stem] = cases
        print(path.stem, len(cases), flush=True)
    (REVIEW / f'parked_moving_alternative_v{args.version}.json').write_text(
        json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
