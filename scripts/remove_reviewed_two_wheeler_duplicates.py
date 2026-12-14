"""Remove overlapping motorcycle and bicycle boxes after visual class review."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from audit_vehicle_observation_gaps import ROOT
from resolve_vutm_bus_identity_switches import iou


REVIEW = ROOT / 'vehicle_label_conflicts'


def save_video(path, selections, target):
    plan = defaultdict(dict)
    for case in selections:
        drop, keep = case['drop_id'], case['keep_id']
        for i in case['near_frames']:
            assert drop not in plan[i]
            plan[i][drop] = keep
    changes = []
    counts = Counter()
    partial = target / path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as src, partial.open('w', encoding='utf-8') as dst:
        for i, line in enumerate(src):
            frame = json.loads(line)
            assert int(frame['canonical_frame_index']) == i
            rows = frame['detections']
            counts.update(frames=1, boxes_before=len(rows))
            approved = {}
            if i in plan:
                ids = {row['track_id']: row for row in rows if row.get('track_id') is not None}
                links = {row['rider_vehicle_track_id'] for row in rows
                         if row.get('rider_vehicle_track_id') is not None}
                for drop, keep in plan[i].items():
                    assert keep not in plan[i]
                    a, b = ids[drop], ids[keep]
                    assert {a['class'], b['class']} == {'motorcycle', 'bicycle'}
                    assert iou(a['xyxy'], b['xyxy']) >= .85
                    if drop in links:
                        counts['preserved_pending_rider_review'] += 1
                    else:
                        approved[drop] = keep
            if approved:
                retained = []
                for j, row in enumerate(rows):
                    drop = row.get('track_id')
                    if drop in approved:
                        changes.append({'frame': i, 'index': j, 'removed': row,
                                        'kept_id': approved[drop]})
                    else:
                        retained.append(row)
                frame['detections'] = retained
                line = json.dumps(frame, separators=(',', ':')) + '\n'
                counts['removed_duplicate'] += len(approved)
            counts['boxes'] += len(rows) - len(approved)
            dst.write(line)
    assert counts['removed_duplicate'] + counts['preserved_pending_rider_review'] == sum(map(len, plan.values()))
    partial.replace(target / path.name)
    return counts, {'counts': dict(counts), 'changes': changes, 'selections': selections}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=46)
    parser.add_argument('--decisions', type=Path, required=True)
    args = parser.parse_args()
    version = args.version
    source = ROOT / f'botsort_by_class_60_repaired_v{version}'
    target = ROOT / f'botsort_by_class_60_repaired_v{version + 1}'
    data = json.loads((REVIEW / f'vehicle_fragments_two_wheelers_v{version}.json').read_text(
        encoding='utf-8'))
    decisions = json.loads(args.decisions.read_text(encoding='utf-8'))
    assert decisions.keys() <= data.keys()
    paths = sorted(source.glob('*.jsonl'))
    assert len(paths) == len(data) == 13
    selections = {}
    for path in paths:
        lookup = {frozenset((case['suspect_id'], case['reference_id'])): case for case in data[path.stem]}
        cases = []
        for drop, keep, reason in decisions.get(path.stem, ()):
            assert reason
            cases.append({**lookup[frozenset((drop, keep))], 'drop_id': drop, 'keep_id': keep,
                          'evidence': reason})
        selections[path.stem] = cases
    target.mkdir(exist_ok=True)
    report = {}
    totals = Counter()
    for path in paths:
        counts, report[path.stem] = save_video(path, selections[path.stem], target)
        totals.update(counts)
    prior = json.loads((source / 'audit.json').read_text(encoding='utf-8'))['counts']
    assert totals['frames'] == prior['frames'] and totals['boxes_before'] == prior['boxes']
    assert totals['boxes'] == totals['boxes_before'] - totals['removed_duplicate']
    (target / 'audit.json').write_text(
        json.dumps({'counts': dict(totals), 'videos': report}, indent=2), encoding='utf-8')
    print(dict(totals), flush=True)


if __name__ == '__main__':
    main()
