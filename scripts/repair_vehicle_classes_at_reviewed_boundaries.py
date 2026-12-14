"""Repair visually confirmed label errors exposed by track-boundary review."""
import json
from collections import Counter

from audit_vehicle_observation_gaps import ROOT
from resolve_vutm_bus_identity_switches import iou


SOURCE = ROOT / 'botsort_by_class_60_repaired_v45'
TARGET = ROOT / 'botsort_by_class_60_repaired_v46'
# Wrong motorcycle ID, existing bicycle ID, inclusive frame range.
BICYCLES = {'huce_003': (13447, 347, range(1088, 1107)),
            'neu_003': (113933, 905, range(1289, 1303))}
BUS_PARTS = {830: {1390, 1391}, 998: set(range(1414, 1423))}


def bicycle_plan(rows, original, keeper):
    wrong = rows[original]
    existing = [(j, row) for j, row in enumerate(rows) if row.get('track_id') == keeper]
    if existing:
        [(j, correct)] = existing
        assert correct['class'] == 'bicycle' and iou(wrong['xyxy'], correct['xyxy']) >= .65
        return {original: ('duplicate_bicycle', None)}
    nearby = [(j, row) for j, row in enumerate(rows) if row['class'] == 'bicycle'
              and row.get('track_id') is None and iou(wrong['xyxy'], row['xyxy']) >= .83]
    if nearby:
        [(j, correct)] = nearby
        return {original: ('duplicate_bicycle', None),
                j: ('attach_existing_bicycle', {**correct, 'track_id': keeper,
                    'track_repair': 'reviewed_bicycle_boundary'})}
    return {original: ('restore_bicycle_class', {
        **wrong, 'class': 'bicycle', 'track_id': keeper, 'annotation_scope': 'out_of_scope_candidate',
        'track_repair': 'reviewed_bicycle_boundary',
    })}


def rewrite(path):
    counts = Counter()
    changes = []
    labels = {}
    temp = TARGET / path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as src, temp.open('w', encoding='utf-8') as dst:
        for i, line in enumerate(src):
            frame = json.loads(line)
            assert i == int(frame['canonical_frame_index'])
            rows = frame['detections']
            edits = {}
            if path.stem in BICYCLES:
                old_id, keeper_id, frames = BICYCLES[path.stem]
                if i in frames:
                    for j, row in enumerate(rows):
                        if row.get('track_id') == old_id:
                            assert row['class'] == 'motorcycle'
                            edits.update(bicycle_plan(rows, j, keeper_id))
            if path.stem == 'huce_001':
                for j, row in enumerate(rows):
                    if i in BUS_PARTS.get(row.get('track_id'), ()):
                        assert row['class'] == 'car'
                        edits[j] = ('false_car_on_bus', None)
            removed_ids = {rows[j]['track_id'] for j in edits if rows[j].get('track_id') is not None}
            updated = []
            seen = set()
            for j, row in enumerate(rows):
                assert row.get('rider_vehicle_track_id') not in removed_ids
                if j in edits:
                    action, replacement = edits[j]
                    counts[action] += 1
                    changes.append({'frame': i, 'index': j, 'before': row,
                                    'after': replacement, 'action': action})
                    if replacement is None:
                        continue
                    row = replacement
                track = row.get('track_id')
                if track is not None:
                    assert track not in seen and labels.setdefault(track, row['class']) == row['class']
                    seen.add(track)
                updated.append(row)
            counts.update(frames=1, boxes_before=len(rows), boxes=len(updated))
            if edits:
                frame['detections'] = updated
                line = json.dumps(frame, separators=(',', ':')) + '\n'
            dst.write(line)
    temp.replace(TARGET / path.name)
    return counts, {'counts': dict(counts), 'changes': changes}


def main():
    paths = sorted(SOURCE.glob('*.jsonl'))
    assert len(paths) == 13
    TARGET.mkdir(exist_ok=True)
    total = Counter()
    audit = {}
    for path in paths:
        counts, audit[path.stem] = rewrite(path)
        total.update(counts)
    assert total == {'frames': 26667, 'boxes_before': 2176268, 'boxes': 2176237,
                     'false_car_on_bus': 11, 'duplicate_bicycle': 20,
                     'restore_bicycle_class': 4, 'attach_existing_bicycle': 2}
    (TARGET / 'audit.json').write_text(
        json.dumps({'counts': dict(total), 'videos': audit}, indent=2), encoding='utf-8')
    print(dict(total), flush=True)


if __name__ == '__main__':
    main()
