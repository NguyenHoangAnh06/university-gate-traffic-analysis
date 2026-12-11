"""Remove reviewed stationary false positives from a versioned proposal set."""
import argparse
import json
from collections import Counter
from pathlib import Path

from audit_recurrent_static_objects import OUTPUT, ROOT


def rewrite(path, candidates, output):
    lookup = {row['track_id']: row for row in candidates}
    expected = {track: {s['frame']: s['box'] for s in item['samples']}
                for track, item in lookup.items()}
    counts = Counter()
    edits = []
    temp = output / path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as src, temp.open('w', encoding='utf-8') as dst:
        for i, line in enumerate(src):
            current = json.loads(line)
            assert i == int(current['canonical_frame_index'])
            rows = current['detections']
            rewritten = []
            changed = False
            for j, row in enumerate(rows):
                track = row.get('track_id')
                assert row.get('rider_vehicle_track_id') not in lookup
                assert row.get('bicycle_rider_track_id') not in lookup
                if track in lookup:
                    item = lookup[track]
                    assert item['first'] <= i <= item['last'] and row['class'] == item['class']
                    if i in expected[track]:
                        assert row == expected[track].pop(i)
                    counts[track] += 1
                    edits.append({'frame': i, 'index': j, 'box': row, 'evidence': item['evidence']})
                    changed = True
                else:
                    rewritten.append(row)
            counts.update(frames=1, boxes_before=len(rows), boxes=len(rewritten))
            if changed:
                current['detections'] = rewritten
                line = json.dumps(current, separators=(',', ':')) + '\n'
            dst.write(line)
    assert all(not samples for samples in expected.values())
    for track, item in lookup.items():
        assert counts[track] == item['observations']
    box_counts = {key: counts[key] for key in ('frames', 'boxes_before', 'boxes')}
    temp.replace(output / path.name)
    return box_counts, {'counts': box_counts, 'edits': edits, 'tracks': candidates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=50)
    parser.add_argument('--decisions', type=Path, required=True)
    args = parser.parse_args()
    prior = ROOT / f'botsort_by_class_60_repaired_v{args.version}'
    output = ROOT / f'botsort_by_class_60_repaired_v{args.version + 1}'
    report = json.loads((OUTPUT / f'static_object_review_v{args.version}.json').read_text(encoding='utf-8'))
    decisions = json.loads(args.decisions.read_text(encoding='utf-8'))
    selected = {}
    assert decisions.keys() <= report.keys()
    for video, cases in report.items():
        source = {item['track_id']: item for item in cases}
        selected[video] = [{**source[track], 'evidence': note} for track, note in decisions.get(video, ())]
        assert len({row['track_id'] for row in selected[video]}) == len(selected[video])
    paths = sorted(prior.glob('*.jsonl'))
    assert len(paths) == len(report) == 13
    count = Counter()
    records = {}
    output.mkdir(exist_ok=True)
    for path in paths:
        totals, records[path.stem] = rewrite(path, selected[path.stem], output)
        count.update(totals)
    expected = json.loads((prior / 'audit.json').read_text(encoding='utf-8'))['counts']
    count['false_vehicle_or_person_removed'] = sum(len(r['edits']) for r in records.values())
    assert count['frames'] == expected['frames'] and count['boxes_before'] == expected['boxes']
    assert count['boxes_before']-count['boxes'] == count['false_vehicle_or_person_removed']
    assert count['false_vehicle_or_person_removed'] > 0
    (output / 'audit.json').write_text(
        json.dumps({'counts': dict(count), 'videos': records}, indent=2), encoding='utf-8')
    print(dict(count), flush=True)


if __name__ == '__main__':
    main()
