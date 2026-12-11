"""Find isolated vehicle boxes with a better-supported detection in the same frame."""
import argparse
import json
from collections import Counter, defaultdict

from audit_vehicle_observation_gaps import ROOT, VEHICLES, trajectory
from resolve_vutm_bus_identity_switches import iou


def audit(path):
    tracks = defaultdict(dict)
    frames = []
    with path.open(encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            frame = json.loads(line)
            assert int(frame['canonical_frame_index']) == i
            rows = [(j, row) for j, row in enumerate(frame['detections'])
                    if row['class'] in VEHICLES]
            frames.append(rows)
            for _, row in rows:
                if row.get('track_id') is not None:
                    tracks[row['track_id']][i] = row

    counts = Counter()
    possible = []
    outliers = []
    for track_id, track in tracks.items():
        if len(track) < 12:
            continue
        for i, actual in track.items():
            if not all(j in track for j in (i - 2, i - 1, i + 1, i + 2)):
                continue
            left, right = [track[j]['xyxy'] for j in (i - 1, i + 1)]
            expected = [(a + b) / 2 for a, b in zip(left, right)]
            old_iou = iou(expected, actual['xyxy'])
            if not .07 <= old_iou <= .45:
                continue
            prediction = trajectory(track, i - 1, i + 1)
            if not prediction:
                continue
            counts['isolated_outliers'] += 1
            label = actual['class']
            outliers.append({'frame': i, 'track_id': track_id, 'class': label,
                             'old_iou': round(old_iou, 4), 'old': actual,
                             'predicted': prediction[i], 'before': track[i - 1],
                             'after': track[i + 1]})
            others = sorted((
                (iou(expected, row['xyxy']), j, row) for j, row in frames[i]
                if row['class'] == label and row is not actual
            ), key=lambda item: -item[0])
            if not others:
                continue
            overlap, index, row = others[0]
            runner_up = others[1][0] if len(others) > 1 else 0
            if (row.get('track_id') is not None or row.get('class_review')
                    or overlap < .78 or overlap - runner_up < .22 or row['conf'] < .30):
                continue
            possible.append({'frame': i, 'track_id': track_id, 'class': label,
                             'old_iou': round(old_iou, 4), 'new_iou': round(overlap, 4),
                             'old': actual, 'replacement_index': index,
                             'replacement': row, 'before': track[i-1], 'after': track[i+1]})
    claims = Counter((item['frame'], item['replacement_index']) for item in possible)
    reviewed = [item for item in possible if claims[item['frame'], item['replacement_index']] == 1]
    return {'counts': dict(counts), 'candidates': reviewed, 'outliers': outliers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=40)
    args = parser.parse_args()
    source = ROOT / f'botsort_by_class_60_repaired_v{args.version}'
    paths = sorted(source.glob('*.jsonl'))
    assert len(paths) == 13
    report = {}
    for path in paths:
        data = audit(path)
        report[path.stem] = data
        print(path.stem, data['counts'], len(data['candidates']), flush=True)
    output = ROOT / 'gap_redetection_review' / f'isolated_jitter_v{args.version}.json'
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
