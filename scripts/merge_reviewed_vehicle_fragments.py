"""Merge visually reviewed vehicle tracks using overlap and local motion."""
import json
from bisect import bisect_left
from collections import Counter, defaultdict

from audit_parked_vehicle_identity_switches import ROOT
from resolve_vutm_bus_identity_switches import iou


SOURCE = ROOT / 'botsort_by_class_60_repaired_v30'
TARGET = ROOT / 'botsort_by_class_60_repaired_v31'
# Each group specifies the retained ID, visually determined class and alternate IDs.
GROUPS = {
    'huce_001': [(22, 'car', (590,)), (45, 'bus', (34,))],
    'huce_002': [(20, 'car', (16,)), (70, 'car', (248,))],
    'hust_003': [(8, 'car', (10,)), (106, 'truck', (1712,)), (262, 'car', (99, 2744))],
    'neu_001': [(790, 'car', (207, 2870)), (183, 'bus', (1000,)), (1058, 'car', (460,)),
                (69, 'bus', (304,)), (2912, 'car', (976,))],
    'neu_002': [(2402, 'car', (118,)), (2420, 'car', (208,))],
    'neu_003': [(1616, 'car', (238,)), (124, 'car', (830,)), (596, 'car', (88,)),
                (368, 'car', (52,)), (770, 'car', (112,)), (992, 'car', (160,))],
    'ptit_001': [(99, 'bus', (280,)), (15, 'bus', (130,)), (57, 'bus', (166,)),
                 (51, 'bus', (142,)), (87, 'bus', (196,))],
    'ptit_002': [(4826, 'car', (436,)), (21, 'bus', (112,)), (27, 'bus', (184,))],
}


def supported(box, i, points, indexes):
    pos = bisect_left(indexes, i)
    if pos == 0 or pos == len(indexes):
        return False
    left, right = indexes[pos - 1], indexes[pos]
    if max(i - left, right - i) > 12:
        return False
    ratio = (i - left) / (right - left)
    predicted = [a + (b - a) * ratio for a, b in zip(points[left], points[right])]
    return iou(box, predicted) >= .73


def collect_reference(path, ids):
    tracks = defaultdict(dict)
    with path.open(encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            for row in json.loads(line)['detections']:
                track = row.get('track_id')
                if track in ids:
                    assert i not in tracks[track]
                    tracks[track][i] = row['xyxy']
    assert set(tracks) == ids
    return tracks


def plan_repairs(path, groups):
    if not groups:
        return {}, []
    ids = [track for ref, _, aliases in groups for track in (ref, *aliases)]
    assert len(set(ids)) == len(ids)
    tracks = collect_reference(path, set(ids))
    edits = defaultdict(dict)
    unresolved = []
    for ref, label, aliases in groups:
        reference = tracks[ref]
        indexes = sorted(reference)
        for i in indexes:
            edits[i][ref] = ('correct_class', ref, label)
        for alt in aliases:
            matched = 0
            for i, box in tracks[alt].items():
                if i in reference and iou(box, reference[i]) >= .85:
                    edits[i][alt] = ('drop_duplicate', ref, label)
                    matched += 1
                elif i not in reference and supported(box, i, reference, indexes):
                    edits[i][alt] = ('complete_track', ref, label)
                else:
                    unresolved.append({'frame': i, 'source_id': alt, 'target_id': ref,
                                       'reason': 'insufficient_reference_overlap'})
            assert matched >= 3, (path.stem, alt, ref, matched)

    for i, by_id in edits.items():
        by_reference = defaultdict(list)
        for track, (action, ref, _) in by_id.items():
            if action == 'complete_track':
                by_reference[ref].append(track)
        for ref, tracks in by_reference.items():
            if len(tracks) > 1:
                for track in tracks:
                    del by_id[track]
                    unresolved.append({'frame': i, 'source_id': track, 'target_id': ref,
                                       'reason': 'multiple_gap_candidates'})
    return edits, unresolved


def write_video(path, groups, target, plans=None):
    edits, unresolved = plan_repairs(path, groups)
    if plans is not None:
        chain_edits, chain_unresolved = plans
        for i, rows in chain_edits.items():
            frame_edits = edits.setdefault(i, {})
            assert not (frame_edits.keys() & rows.keys())
            frame_edits.update(rows)
        unresolved.extend(chain_unresolved)
    changes = []
    counts = Counter()
    labels = {}
    temp = target / path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as original, temp.open('w', encoding='utf-8') as output:
        for i, line in enumerate(original):
            frame = json.loads(line)
            assert int(frame['canonical_frame_index']) == i
            rows = frame['detections']
            updated = []
            seen = set()
            plans = edits.get(i, {})
            changed = False
            for index, row in enumerate(rows):
                track = row.get('track_id')
                key = track if track is not None else (None, index)
                if key in plans:
                    action, ref, label = plans[key]
                    if action != 'correct_class' or row['class'] != label:
                        changes.append({'frame': i, 'action': action, 'before': row,
                                        'target_id': ref, 'target_class': label})
                        counts[action] += 1
                        changed = True
                        if action in {'drop_duplicate', 'drop_background'}:
                            continue
                        if action == 'flag_class_review':
                            row = {**row, 'class_review': 'conflicting_vehicle_classes'}
                        else:
                            row = {**row, 'class': label, 'track_id': ref, 'track_repair': action}
                            row.pop('class_review', None)
                        track = ref
                if track is not None:
                    assert track not in seen and labels.setdefault(track, row['class']) == row['class']
                    seen.add(track)
                updated.append(row)
            counts.update(frames=1, boxes_before=len(rows), boxes_after=len(updated))
            if changed:
                frame['detections'] = updated
                line = json.dumps(frame, separators=(',', ':')) + '\n'
            output.write(line)
    temp.replace(target / path.name)
    print(path.stem, dict(counts), 'unresolved:', len(unresolved), flush=True)
    return counts, {'counts': dict(counts), 'changes': changes, 'unresolved': unresolved}


def main():
    paths = sorted(SOURCE.glob('*.jsonl'))
    assert len(paths) == 13
    TARGET.mkdir(exist_ok=True)
    report = {}
    totals = Counter()
    for path in paths:
        counts, report[path.stem] = write_video(path, GROUPS.get(path.stem, ()), TARGET)
        totals.update(counts)
    assert totals['frames'] == 26667 and totals['boxes_before'] == 2178402
    assert totals['boxes_after'] == totals['boxes_before'] - totals['drop_duplicate']
    (TARGET / 'audit.json').write_text(
        json.dumps({'counts': dict(totals), 'videos': report}, indent=2), encoding='utf-8'
    )
    print(dict(totals), flush=True)


if __name__ == '__main__':
    main()
