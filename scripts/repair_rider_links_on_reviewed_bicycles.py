"""Remove confirmed motorcycle duplicates and retain a valid bicycle rider role."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from audit_vehicle_observation_gaps import ROOT


SOURCE = ROOT / 'botsort_by_class_60_repaired_v47'
TARGET = ROOT / 'botsort_by_class_60_repaired_v48'
REVIEW = ROOT / 'gap_redetection_review' / 'review_two_wheeler_riders_v47'


def rewrite(path, cases):
    plans = defaultdict(list)
    for case in cases:
        plans[case['frame']].append(case)
    edits = []
    counts = Counter()
    partial = TARGET / path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as src, partial.open('w', encoding='utf-8') as dst:
        for i, line in enumerate(src):
            frame = json.loads(line)
            assert i == int(frame['canonical_frame_index'])
            rows = frame['detections']
            counts.update(frames=1, boxes_before=len(rows))
            actions = {}
            if i in plans:
                ids = {r['track_id']: r for r in rows if r.get('track_id') is not None}
                for case in plans[i]:
                    drop, keep = case['drop'], case['keep']
                    old_id, bicycle = drop['track_id'], keep['track_id']
                    assert drop['class'] == 'motorcycle' and keep['class'] == 'bicycle'
                    assert ids[old_id] == drop and ids[bicycle] == keep
                    assert old_id not in actions
                    actions[old_id] = ('remove_duplicate', None)
                    linked = [r for r in rows if r.get('rider_vehicle_track_id') == old_id]
                    assert linked == case['riders']
                    for r in linked:
                        person = r['track_id']
                        assert r['class'] == 'person' and person not in actions
                        after = {**r, 'bicycle_rider_track_id': bicycle,
                                 'rider_vehicle_track_id': None,
                                 'rider_role_evidence': 'reviewed_bicycle_rider',
                                 'pedestrian_count_eligible': False}
                        actions[person] = ('review_bicycle_rider', after)
            updated = []
            for j, row in enumerate(rows):
                track = row.get('track_id')
                if track in actions:
                    action, replacement = actions[track]
                    edits.append({'frame': i, 'index': j, 'action': action,
                                  'before': row, 'after': replacement})
                    counts[action] += 1
                    if replacement is None:
                        continue
                    row = replacement
                updated.append(row)
            if actions:
                frame['detections'] = updated
                line = json.dumps(frame, separators=(',', ':')) + '\n'
            counts['boxes'] += len(updated)
            dst.write(line)
    assert counts['remove_duplicate'] == len(cases)
    partial.replace(TARGET / path.name)
    return counts, {'counts': dict(counts), 'edits': edits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--decisions', type=Path, required=True)
    args = parser.parse_args()
    decisions = json.loads(args.decisions.read_text(encoding='utf-8'))
    data = json.loads((REVIEW / 'candidates.json').read_text(encoding='utf-8'))
    selections = {}
    for video, candidates in data.items():
        eligible = {(r['frame'], r['drop']['track_id']): r for r in candidates}
        keys = {tuple(row) for row in decisions.get(video, ())}
        assert keys <= eligible.keys()
        selections[video] = [eligible[key] for key in sorted(keys)]
    assert decisions.keys() <= selections.keys()
    paths = sorted(SOURCE.glob('*.jsonl'))
    assert len(paths) == 13 and len(selections) == 13
    TARGET.mkdir(exist_ok=True)
    total = Counter()
    report = {}
    for path in paths:
        counts, report[path.stem] = rewrite(path, selections[path.stem])
        total.update(counts)
    prior = json.loads((SOURCE / 'audit.json').read_text(encoding='utf-8'))['counts']
    assert total['frames'] == prior['frames'] and total['boxes_before'] == prior['boxes']
    assert total['boxes'] == total['boxes_before'] - total['remove_duplicate']
    seen = sum(map(len, data.values()))
    (TARGET / 'audit.json').write_text(
        json.dumps({'counts': dict(total), 'reviewed_cases': seen,
                    'deferred': seen - total['remove_duplicate'], 'videos': report}, indent=2),
        encoding='utf-8')
    print(dict(total), flush=True)


if __name__ == '__main__':
    main()
