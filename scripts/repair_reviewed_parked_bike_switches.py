"""Partition IDs that switch between a parked motorcycle and passing traffic."""
import json
from collections import Counter

from audit_vehicle_observation_gaps import ROOT


SOURCE = ROOT / 'botsort_by_class_60_repaired_v43'
TARGET = ROOT / 'botsort_by_class_60_repaired_v44'

# A common destination key gives confirmed segments of the same physical bike one ID.
SWITCHES = {
    'huce_002': [
        {'old_id': 22591, 'first': 1179, 'last': 1259, 'destination': 'parked_blue'},
        {'old_id': 23395, 'first': 1203, 'last': 1221, 'destination': 'passing_after_1200'},
        {'old_id': 23395, 'first': 1223, 'last': 1236, 'destination': 'passing_after_1222'},
        {'old_id': 23395, 'first': 1260, 'last': 1436, 'destination': 'parked_blue'},
        {'old_id': 23395, 'first': 1446, 'last': 1522, 'destination': 'parked_dark'},
        {'old_id': 23395, 'first': 1531, 'last': 1549, 'destination': 'passing_after_1530'},
    ],
}


def next_track_id(path):
    with path.open(encoding='utf-8') as stream:
        return 1 + max(row['track_id'] for line in stream
                       for row in json.loads(line)['detections'] if row.get('track_id') is not None)


def rewrite(path):
    segments = SWITCHES.get(path.stem, [])
    destinations = {}
    if segments:
        available = next_track_id(path)
        for segment in segments:
            destination = segment['destination']
            if destination not in destinations:
                destinations[destination] = available + len(destinations)
    plan = {}
    for segment in segments:
        for i in range(segment['first'], segment['last'] + 1):
            key = (i, segment['old_id'])
            assert key not in plan
            plan[key] = destinations[segment['destination']]
    labels = {}
    changes = []
    counts = Counter()
    temp = TARGET / path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as source, temp.open('w', encoding='utf-8') as target:
        for i, line in enumerate(source):
            frame = json.loads(line)
            assert i == int(frame['canonical_frame_index'])
            detections = frame['detections']
            changed = False
            seen = set()
            for j, row in enumerate(detections):
                old_id = row.get('track_id')
                new_id = plan.get((i, old_id), old_id)
                rider_vehicle = row.get('rider_vehicle_track_id')
                assert plan.get((i, rider_vehicle), rider_vehicle) == rider_vehicle
                if new_id != old_id:
                    assert row['class'] == 'motorcycle'
                    detections[j] = {**row, 'track_id': new_id, 'track_repair': 'reviewed_parked_id_switch'}
                    changes.append({'frame': i, 'index': j, 'before': row, 'new_id': new_id})
                    changed = True
                if new_id is not None:
                    assert new_id not in seen and labels.setdefault(new_id, row['class']) == row['class']
                    seen.add(new_id)
            counts.update(frames=1, boxes=len(detections))
            if changed:
                line = json.dumps(frame, separators=(',', ':')) + '\n'
            target.write(line)
    temp.replace(TARGET / path.name)
    counts['switched_id_repaired'] = len(changes)
    return counts, {'counts': dict(counts), 'segments': segments,
                    'destinations': destinations, 'changes': changes}


def main():
    paths = sorted(SOURCE.glob('*.jsonl'))
    assert len(paths) == 13
    TARGET.mkdir(exist_ok=True)
    total = Counter()
    report = {}
    for path in paths:
        counts, report[path.stem] = rewrite(path)
        total.update(counts)
    assert total['frames'] == 26667 and total['boxes'] == 2176268
    assert total['switched_id_repaired'] > 300
    (TARGET / 'audit.json').write_text(
        json.dumps({'counts': dict(total), 'videos': report}, indent=2), encoding='utf-8')
    print(dict(total), flush=True)


if __name__ == '__main__':
    main()
