"""Split vehicle IDs at reviewed boundaries and update same-frame rider links."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from audit_vehicle_observation_gaps import ROOT


REVIEW = ROOT / 'gap_redetection_review'


def rewrite(path, cases, target):
    active = {}
    assigned = {}
    labels = {}
    changes = []
    counts = Counter()
    pending = defaultdict(list)
    ends = defaultdict(list)
    expectations = defaultdict(dict)
    for case in cases:
        track = case['track_id']
        pending[case['right']].append(case)
        if 'end_exclusive' in case:
            assert case['end_exclusive'] > case['right']
            ends[case['end_exclusive']].append(track)
        for sample in case['samples']:
            expectations[sample['frame']][track] = sample['box']
    available = 0
    if cases:
        with path.open(encoding='utf-8') as source:
            available = 1 + max(row['track_id'] for line in source
                                for row in json.loads(line)['detections']
                                if row.get('track_id') is not None)

    partial = target / path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as source, partial.open('w', encoding='utf-8') as output:
        for i, line in enumerate(source):
            frame = json.loads(line)
            assert i == int(frame['canonical_frame_index'])
            rows = frame['detections']
            ids = {row['track_id']: row for row in rows if row.get('track_id') is not None}
            for track, box in expectations.get(i, {}).items():
                assert ids[track] == box, (path.stem, i, track)
            for track in ends.get(i, ()):
                assert track in ids and track in active
                del active[track]
            for case in sorted(pending.get(i, ()), key=lambda item: item['track_id']):
                track = case['track_id']
                assert track in ids
                if 'destination_track' in case or 'resume_from' in case:
                    if 'resume_from' in case:
                        assert 'destination_track' not in case
                        destination = assigned[track, case['resume_from']]
                    else:
                        destination = case['destination_track']
                    assert destination != track and labels.get(destination) == ids[track]['class']
                    active[track] = destination
                    counts['reconnected_segments'] += 1
                else:
                    active[track] = available
                    available += 1
                    counts['splits'] += 1
                assigned[track, i] = active[track]
            changed = False
            seen = set()
            for j, row in enumerate(rows):
                track = row.get('track_id')
                vehicle = row.get('rider_vehicle_track_id')
                updated = {}
                if track in active:
                    updated.update(track_id=active[track], track_repair='reviewed_identity_boundary')
                    counts['remapped_boxes'] += 1
                if vehicle in active:
                    assert ids[vehicle]['class'] == 'motorcycle'
                    updated['rider_vehicle_track_id'] = active[vehicle]
                    counts['rider_references_updated'] += 1
                if updated:
                    rows[j] = {**row, **updated}
                    changes.append({'frame': i, 'index': j, 'before': row, 'updates': updated})
                    changed = True
                    track = rows[j].get('track_id')
                if track is not None:
                    assert track not in seen and labels.setdefault(track, row['class']) == row['class']
                    seen.add(track)
            counts.update(frames=1, boxes=len(rows))
            if changed:
                line = json.dumps(frame, separators=(',', ':')) + '\n'
            output.write(line)
    assert counts['splits'] + counts['reconnected_segments'] == len(cases)
    assert not any(i >= counts['frames'] for i in ends)
    partial.replace(target / path.name)
    return counts, {'counts': dict(counts), 'decisions': cases, 'changes': changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=44)
    decisions_group = parser.add_mutually_exclusive_group(required=True)
    decisions_group.add_argument('--decisions', type=Path)
    decisions_group.add_argument('--ranges', type=Path)
    args = parser.parse_args()
    version = args.version
    source = ROOT / f'botsort_by_class_60_repaired_v{version}'
    target = ROOT / f'botsort_by_class_60_repaired_v{version + 1}'
    paths = sorted(source.glob('*.jsonl'))
    assert len(paths) == 13
    selected_by_video = {}
    if args.ranges:
        selected_by_video = json.loads(args.ranges.read_text(encoding='utf-8'))
        assert selected_by_video.keys() <= {p.stem for p in paths}
    else:
        cases = json.loads((REVIEW / f'parked_moving_boundaries_v{version}.json').read_text(encoding='utf-8'))
        decisions = json.loads(args.decisions.read_text(encoding='utf-8'))
        assert decisions.keys() <= cases.keys() and len(cases) == len(paths)
        for video, choices in decisions.items():
            selected_by_video[video] = []
            for rank, reason in choices:
                assert 1 <= rank <= len(cases[video]) and reason
                selected_by_video[video].append({**cases[video][rank - 1], 'rank': rank, 'evidence': reason})
    target.mkdir(exist_ok=True)
    totals = Counter()
    records = {}
    for path in paths:
        selected = selected_by_video.get(path.stem, [])
        assert len({(c['track_id'], c['right']) for c in selected}) == len(selected)
        assert all(c['evidence'] and c['samples'] for c in selected)
        counts, records[path.stem] = rewrite(path, selected, target)
        totals.update(counts)
    expected = json.loads((source / 'audit.json').read_text(encoding='utf-8'))['counts']
    assert all(totals[k] == expected[k] for k in ('frames', 'boxes'))
    assert totals['splits'] + totals['reconnected_segments'] > 0
    (target / 'audit.json').write_text(
        json.dumps({'counts': dict(totals), 'videos': records}, indent=2), encoding='utf-8')
    print(dict(totals), flush=True)


if __name__ == '__main__':
    main()
