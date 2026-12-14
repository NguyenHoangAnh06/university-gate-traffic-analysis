"""Remove reviewed observations of the HUCE_001 rooftop plant."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from audit_rooftop_false_vehicle_aliases import REVIEW, ROOT, SOURCE, VIDEO


def rewrite(path, target, selections):
    changes = []
    counts = Counter()
    temp = target / path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as original, temp.open('w', encoding='utf-8') as output:
        for i, line in enumerate(original):
            frame = json.loads(line)
            assert i == int(frame['canonical_frame_index'])
            rows = frame['detections']
            requested = selections.get(i, {})
            counts.update(frames=1, boxes_before=len(rows))
            deleted = set()
            if requested:
                rider_links = {r['rider_vehicle_track_id'] for r in rows
                               if r.get('rider_vehicle_track_id') is not None}
                for j, item in requested.items():
                    box = rows[j]
                    assert box == item['box'] and box['class'] in {'motorcycle', 'bicycle'}
                    if box.get('track_id') in rider_links:
                        counts['pending_rider'] += 1
                    else:
                        deleted.add(j)
                        changes.append(item)
            if deleted:
                frame['detections'] = [r for j,r in enumerate(rows) if j not in deleted]
                line = json.dumps(frame, separators=(',', ':')) + '\n'
            counts.update(boxes=len(rows)-len(deleted), false_vehicle_removed=len(deleted))
            output.write(line)
    temp.replace(target / path.name)
    return counts, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--decisions', type=Path, required=True)
    args = parser.parse_args()
    decisions = json.loads(args.decisions.read_text(encoding='utf-8'))
    audit = json.loads((REVIEW / 'rooftop_alias_review_v49' / 'audit.json').read_text(encoding='utf-8'))
    selections = defaultdict(dict)
    for track, reason in decisions.items():
        assert reason
        for row in audit[track]['matches']:
            x, y, u, v = row['box']['xyxy']
            # The tight roof detections are distinct from wide boxes that include traffic.
            if u - x > 72 or v - y > 54:
                continue
            i, j = row['frame'], row['index']
            assert j not in selections[i]
            selections[i][j] = {**row, 'evidence': reason}
    source = SOURCE.parent
    target = ROOT / 'botsort_by_class_60_repaired_v50'
    paths = sorted(source.glob('*.jsonl'))
    assert len(paths) == 13
    target.mkdir(exist_ok=True)
    counts = Counter()
    report = {}
    for path in paths:
        count, changes = rewrite(path, target, selections if path.stem == VIDEO else {})
        counts.update(count)
        report[path.stem] = {'counts': dict(count), 'changes': changes}
    prior = json.loads((source / 'audit.json').read_text(encoding='utf-8'))['counts']
    assert counts['frames'] == prior['frames'] and counts['boxes_before'] == prior['boxes']
    assert counts['boxes_before']-counts['boxes'] == counts['false_vehicle_removed']
    assert counts['false_vehicle_removed'] + counts['pending_rider'] == sum(map(len, selections.values()))
    (target / 'audit.json').write_text(
        json.dumps({'counts': dict(counts), 'videos': report, 'decisions': decisions}, indent=2),
        encoding='utf-8')
    print(dict(counts), flush=True)


if __name__ == '__main__':
    main()
