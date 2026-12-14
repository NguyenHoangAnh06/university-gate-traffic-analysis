"""Remove a compound vehicle box when both reviewed constituent IDs are present."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from audit_nested_parked_vehicle_boxes import REVIEW, ROOT
from audit_vehicle_observation_gaps import coverage
from resolve_vutm_bus_identity_switches import iou


def rewrite(path, selection, target):
    plans = defaultdict(dict)
    for spec in selection:
        for frame in spec['near_frames']:
            assert spec['drop'] not in plans[frame]
            plans[frame][spec['drop']] = spec
    edits = []
    counts = Counter()
    temporary = target / path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as source, temporary.open('w', encoding='utf-8') as output:
        for i, line in enumerate(source):
            frame = json.loads(line)
            assert i == int(frame['canonical_frame_index'])
            rows = frame['detections']
            counts.update(frames=1, boxes_before=len(rows))
            dropped = set()
            if i in plans:
                tracked = {r['track_id']: (j, r) for j, r in enumerate(rows)
                           if r.get('track_id') is not None}
                linked = {r.get(field) for r in rows
                          for field in ('rider_vehicle_track_id', 'bicycle_rider_track_id')}
                for t, spec in plans[i].items():
                    j, composite = tracked[t]
                    a, b = spec['keep']
                    assert a not in plans[i] and b not in plans[i] and a in tracked
                    recovery = spec.get('recovery')
                    if recovery:
                        k = recovery['attachment_index']
                        candidate = rows[k]
                        assert b not in tracked and candidate == recovery['attachment']
                        assert candidate.get('track_id') is None
                        assert composite == recovery['large'] and tracked[a][1] == recovery['retained']
                    if (b not in tracked and not recovery) or t in linked:
                        counts['protected_missing_constituent_or_rider'] += 1
                        continue
                    first = tracked[a][1]
                    second = candidate if recovery else tracked[b][1]
                    assert first['class'] == composite['class']
                    if second['class'] != first['class']:
                        counts['protected_class_mismatch'] += 1
                        continue
                    big, x, y = [box['xyxy'] for box in (composite, first, second)]
                    if coverage(x, big) < .91 or coverage(y, big) < .42 or iou(x, y) > .18:
                        counts['protected_geometry'] += 1
                        continue
                    dropped.add(j)
                    edit = {'frame': i, 'index': j, 'box': composite, 'retained': [a, b]}
                    if recovery:
                        rows[k] = {**candidate, 'track_id': b,
                                   'track_repair': 'reviewed_parked_constituent'}
                        tracked[b] = (k, rows[k])
                        edit['attachment'] = {'index': k, 'before': candidate, 'after': rows[k]}
                        counts['constituent_attached'] += 1
                    edits.append(edit)
            if dropped:
                frame['detections'] = [r for j, r in enumerate(rows) if j not in dropped]
                line = json.dumps(frame, separators=(',', ':')) + '\n'
            counts.update(boxes=len(rows)-len(dropped), compound_removed=len(dropped))
            output.write(line)
    assert counts['compound_removed'] + sum(n for k, n in counts.items() if k.startswith('protected_')) == sum(map(len, plans.values()))
    temporary.replace(target / path.name)
    return counts, {'counts': dict(counts), 'edits': edits, 'decisions': selection}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=51)
    parser.add_argument('--decisions', type=Path, required=True)
    parser.add_argument('--recovery-decisions', type=Path)
    args = parser.parse_args()
    data = json.loads((REVIEW / f'nested_parked_vehicle_boxes_v{args.version}.json').read_text(
        encoding='utf-8'))
    selection = json.loads(args.decisions.read_text(encoding='utf-8'))
    assert selection.keys() <= data.keys()
    plan = {}
    for video, cases in data.items():
        lookup = {frozenset((row['suspect_id'], row['reference_id'])): row for row in cases}
        plan[video] = []
        for drop, first, second, reason in selection.get(video, ()):
            assert len({drop, first, second}) == 3 and reason
            match = lookup[frozenset((drop, first))]
            plan[video].append({**match, 'drop': drop, 'keep': [first, second], 'reason': reason})
    if args.recovery_decisions:
        recoveries = json.loads((REVIEW / f'missing_compound_constituents_v{args.version}.json')
                                .read_text(encoding='utf-8'))
        choices = json.loads(args.recovery_decisions.read_text(encoding='utf-8'))
        assert choices.keys() <= recoveries.keys()
        for video, allowed in choices.items():
            assert len({tuple(key) for key in allowed}) == len(allowed)
            lookup = {(c['frame'], c['drop_id']): c for c in recoveries[video]}
            for i, drop in allowed:
                recovery = lookup[i, drop]
                plan[video].append({'near_frames': [i], 'drop': drop,
                                    'keep': [recovery['retained_id'], recovery['attachment_id']],
                                    'recovery': recovery})
    source = ROOT / f'botsort_by_class_60_repaired_v{args.version}'
    target = ROOT / f'botsort_by_class_60_repaired_v{args.version+1}'
    files = sorted(source.glob('*.jsonl'))
    assert len(files) == len(data) == 13
    target.mkdir(exist_ok=True)
    count = Counter()
    report = {}
    for path in files:
        totals, report[path.stem] = rewrite(path, plan[path.stem], target)
        count.update(totals)
    prior = json.loads((source / 'audit.json').read_text(encoding='utf-8'))['counts']
    assert count['frames'] == prior['frames'] and count['boxes_before'] == prior['boxes']
    assert count['boxes_before']-count['boxes'] == count['compound_removed'] > 0
    (target / 'audit.json').write_text(
        json.dumps({'counts': dict(count), 'videos': report}, indent=2), encoding='utf-8')
    print(dict(count), flush=True)


if __name__ == '__main__':
    main()
