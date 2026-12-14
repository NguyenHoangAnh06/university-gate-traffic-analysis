"""Remove overlapping unassigned boxes when the retained class has support."""
import argparse
import json
from collections import Counter, defaultdict

from audit_parked_vehicle_identity_switches import ROOT


REVIEWED_IN_FOLLOWUP = {
    'huce_002': {896},
    'hust_001': {9},
    'hust_002': {1958},
    'neu_001': {45, 56, 460},
    'neu_002': {2570},
    'neu_003': {9, 34},
    'ptit_001': {454},
    'ptit_002': {478},
    'vutm_001': {1568, 2354, 3644},
    'vutm_002': {14, 2318, 2606},
}
REVIEWED_WITH_LATER_FRAMES = {'vutm_001': {476, 484, 2606}}


def reviewed_ids():
    by_video = defaultdict(set, {'hust_003': {8, 106}})
    audit = ROOT / 'botsort_by_class_60_repaired_v30' / 'audit.json'
    for change in json.loads(audit.read_text(encoding='utf-8'))['changes']:
        by_video['vutm_001'].add(change['target_id'])
    for version in (31, 32, 33, 34):
        audit = ROOT / f'botsort_by_class_60_repaired_v{version}' / 'audit.json'
        for video, record in json.loads(audit.read_text(encoding='utf-8'))['videos'].items():
            by_video[video].update(change['target_id'] for change in record['changes'])
    return by_video


def rewrite(path, groups, approved, target):
    removals = defaultdict(dict)
    pending = []
    for group in groups:
        same_class = group['reference_class'] == group['duplicate_class']
        if same_class or group['track_id'] in approved:
            for sample in group['samples']:
                indexes = removals[sample['frame']]
                assert sample['index'] not in indexes
                indexes[sample['index']] = sample
        else:
            pending.append(group)
    counts = Counter()
    temp = target / path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as original, temp.open('w', encoding='utf-8') as output:
        for i, line in enumerate(original):
            frame = json.loads(line)
            assert int(frame['canonical_frame_index']) == i
            rows = frame['detections']
            edits = removals.get(i)
            updated_count = len(rows)
            if edits:
                for j, sample in edits.items():
                    assert rows[j] == sample['box'] and rows[j].get('track_id') is None
                    k = sample['reference_index']
                    assert k not in edits and rows[k] == sample['reference']
                    counts['drop_duplicate'] += 1
                    counts['same_class' if rows[j]['class'] == rows[k]['class'] else 'reviewed_class'] += 1
                frame['detections'] = [row for j, row in enumerate(rows) if j not in edits]
                updated_count -= len(edits)
                line = json.dumps(frame, separators=(',', ':')) + '\n'
            counts.update(frames=1, boxes_before=len(rows), boxes_after=updated_count)
            output.write(line)
    temp.replace(target / path.name)
    return counts, {'counts': dict(counts), 'removed': list(
        sample for edits in removals.values() for sample in edits.values()
    ), 'pending': pending}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    expected_boxes = {36: 2176992, 38: 2176474, 40: 2176279}
    parser.add_argument('--output-version', type=int, choices=expected_boxes, default=36)
    args = parser.parse_args()
    v = args.output_version
    source = ROOT / f'botsort_by_class_60_repaired_v{v - 1}'
    target = ROOT / f'botsort_by_class_60_repaired_v{v}'
    paths = sorted(source.glob('*.jsonl'))
    assert len(paths) == 13
    target.mkdir(exist_ok=True)
    candidate_file = ROOT / 'vehicle_label_conflicts' / f'untracked_vehicle_duplicates_v{v - 1}.json'
    candidates = json.loads(candidate_file.read_text(encoding='utf-8'))
    reviewed = reviewed_ids()
    if v >= 38:
        for video, ids in REVIEWED_IN_FOLLOWUP.items():
            reviewed[video].update(ids)
    if v == 40:
        for video, ids in REVIEWED_WITH_LATER_FRAMES.items():
            reviewed[video].update(ids)
    totals = Counter()
    audit = {}
    for path in paths:
        counts, report = rewrite(path, candidates[path.stem], reviewed[path.stem], target)
        totals.update(counts)
        audit[path.stem] = report
        pending = sum(len(group['samples']) for group in report['pending'])
        print(path.stem, counts['drop_duplicate'], pending, flush=True)
    assert totals['frames'] == 26667 and totals['boxes_before'] == expected_boxes[v]
    assert totals['boxes_before'] - totals['drop_duplicate'] == totals['boxes_after']
    (target / 'audit.json').write_text(
        json.dumps({'counts': dict(totals), 'videos': audit}, indent=2), encoding='utf-8'
    )
    print(dict(totals), flush=True)


if __name__ == '__main__':
    main()
