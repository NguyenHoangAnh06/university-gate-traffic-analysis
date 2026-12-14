"""Resolve two visually confirmed bus tracks in VUTM_001."""
import json
from collections import Counter

from audit_parked_vehicle_identity_switches import ROOT


SOURCE = ROOT / 'botsort_by_class_60_repaired_v29'
TARGET = ROOT / 'botsort_by_class_60_repaired_v30'
EARLY_DUPLICATES = {2925, 2926, 2927, 2928, 2929, 2942}


def iou(a, b):
    x, y, u, v = a
    xx, yy, uu, vv = b
    shared = max(0, min(u, uu) - max(x, xx)) * max(0, min(v, vv) - max(y, yy))
    return shared / ((u - x) * (v - y) + (uu - xx) * (vv - yy) - shared)


def repair(i, rows):
    tracked = {r['track_id']: r for r in rows if r.get('track_id') is not None}
    changes = []
    updated = []
    early = []
    if 2919 <= i <= 2923:
        early = [
            r for r in rows if r['class'] in {'car', 'truck'}
            and r.get('track_id') in {None, 4718}
            and iou(r['xyxy'], (1462, 34, 1494, 67)) >= .80
        ]
        assert len(early) == (2 if i in {2921, 2923} else 1)
    early_keeper = max(early, key=lambda r: r['conf'], default=None)

    for row in rows:
        track = row.get('track_id')
        action = None
        keeper = None
        new_id = None
        if any(row is candidate for candidate in early):
            if row is early_keeper:
                action, new_id = 'recover_bus_start', 99
            else:
                action, keeper = 'drop_duplicate', early_keeper
        elif track == 4718 and i in EARLY_DUPLICATES:
            action, keeper = 'drop_duplicate', tracked[832]
        elif track == 832:
            if 99 in tracked:
                action, keeper = 'drop_duplicate', tracked[99]
            else:
                action, new_id = 'merge_bus_fragment', 99
        elif track == 826:
            if 69 in tracked:
                action, keeper = 'drop_duplicate', tracked[69]
            else:
                assert i == 2904
                action, new_id = 'restore_bus_gap', 69
        elif i == 2903 and row['class'] == 'truck' and track is None:
            if iou(row['xyxy'], tracked[69]['xyxy']) >= .90:
                action, keeper = 'drop_duplicate', tracked[69]

        if action:
            target_id = new_id if keeper is None else keeper.get('track_id')
            if keeper is not None and keeper is early_keeper:
                target_id = 99
            changes.append({'frame': i, 'action': action, 'before': row, 'target_id': target_id})
        if keeper is not None:
            assert iou(row['xyxy'], keeper['xyxy']) >= .85
            continue
        if new_id is not None:
            row = {**row, 'class': 'bus', 'track_id': new_id, 'track_repair': action}
        updated.append(row)
    return updated, changes


def main():
    paths = sorted(SOURCE.glob('*.jsonl'))
    assert len(paths) == 13
    TARGET.mkdir(exist_ok=True)
    counts = Counter()
    changes = []
    for path in paths:
        labels = {}
        tmp = TARGET / path.with_suffix('.partial').name
        with path.open(encoding='utf-8') as original, tmp.open('w', encoding='utf-8') as target:
            for i, line in enumerate(original):
                frame = json.loads(line)
                assert int(frame['canonical_frame_index']) == i
                rows = frame['detections']
                updated, edits = repair(i, rows) if path.stem == 'vutm_001' else (rows, [])
                seen = set()
                for row in updated:
                    track = row.get('track_id')
                    if track is not None:
                        assert track not in seen and labels.setdefault(track, row['class']) == row['class']
                        seen.add(track)
                counts.update(frames=1, boxes_before=len(rows), boxes_after=len(updated))
                if edits:
                    frame['detections'] = updated
                    line = json.dumps(frame, separators=(',', ':')) + '\n'
                    changes.extend(edits)
                target.write(line)
        tmp.replace(TARGET / path.name)
    counts.update(edit['action'] for edit in changes)
    assert counts['frames'] == 26667 and counts['boxes_before'] == 2178418
    assert counts['boxes_after'] == counts['boxes_before'] - counts['drop_duplicate']
    assert counts['recover_bus_start'] == 5 and counts['restore_bus_gap'] == 1
    assert counts['merge_bus_fragment'] + sum(
        e['action'] == 'drop_duplicate' and e['before'].get('track_id') == 832 for e in changes
    ) == 61
    (TARGET / 'audit.json').write_text(
        json.dumps({'video': 'vutm_001', 'counts': dict(counts), 'changes': changes}, indent=2),
        encoding='utf-8',
    )
    print(dict(counts), flush=True)


if __name__ == '__main__':
    main()
