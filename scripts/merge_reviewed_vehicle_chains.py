"""Consolidate visually confirmed IDs across vehicle tracks and interruptions."""
import argparse
import json
from collections import Counter, defaultdict

from merge_reviewed_vehicle_fragments import ROOT, collect_reference, iou, write_video


CHAINS = {
    'hust_001': [(9, 'car', (10, 14, 890, 1166, 154, 2306, 105, 129))],
    'hust_002': [(152, 'car', (45, 154, 950, 70, 9))],
    'vutm_002': [(2450, 'car', (2222, 406, 2336, 436))],
}
FRAGMENTS = {
    'hust_002': [(214, 'car', (87, 1802, 1568))],
    'vutm_001': [(44, 'car', (40,)), (82, 'car', (386, 530)), (484, 'truck', (2786,))],
    'vutm_002': [(328, 'bus', (81,)), (39, 'bus', (226,)), (51, 'bus', (322, 370)),
                 (1022, 'car', (154,))],
}
FOLLOWUP = {
    'hust_003': [(232, 'car', (51, 69))],
    'neu_001': [(183, 'bus', (1084,))],
    'neu_003': [(608, 'car', (226,)), (1538, 'car', (232,)), (124, 'car', (962,))],
    'ptit_001': [(6674, 'truck', (400,)), (5090, 'car', (256,)), (6650, 'car', (376,))],
    'ptit_002': [(2132, 'car', (298,))],
    'vutm_001': [(2282, 'truck', (400,)), (608, 'truck', (148,)), (27, 'bus', (586,)),
                 (742, 'bus', (4466, 4562, 4592)), (3944, 'car', (724,))],
    'vutm_002': [(45, 'bus', (268, 274)), (1514, 'truck', (214,))],
}
FINAL_CHAINS = {
    'neu_002': [(2546, 'truck', (142,))],
    'ptit_002': [(244, 'truck', (51, 63, 1598))],
    'vutm_002': [(400, 'car', (2192,))],
}
FINAL_FRAGMENTS = {
    'vutm_001': [(130, 'car', (950,))],
    'vutm_002': [(956, 'car', (88, 100)), (1196, 'truck', (142, 148)),
                 (2600, 'truck', (544,)), (1124, 'car', (118,))],
}
BATCHES = {
    32: (2177863, CHAINS, FRAGMENTS),
    33: (2177333, {}, FOLLOWUP),
    34: (2177176, FINAL_CHAINS, FINAL_FRAGMENTS),
    35: (2177012, {}, {}),
    37: (2176634, {
        'hust_001': [(9, 'car', (16, 1856))],
        'neu_001': [(460, 'truck', (1058,))],
    }, {}),
    39: (2176329, {
        'vutm_001': [(484, 'truck', (2600,)), (2606, 'truck', ())],
    }, {}),
}
AMBIGUOUS_PAIRS = {
    'hust_002': {(478, 4304)},
    'ptit_002': {(9, 16), (268, 1682)},
}


def chain_plans(path, chains, last_frames=None, min_overlap=.85):
    edits = defaultdict(dict)
    unresolved = []
    if not chains:
        return edits, unresolved
    tracks = collect_reference(path, {
        track for ref, _, aliases in chains for track in (ref, *aliases)
    })
    for ref, label, aliases in chains:
        by_frame = defaultdict(dict)
        for track in (ref, *aliases):
            for i, box in tracks[track].items():
                if last_frames and track in last_frames and i > last_frames[track]:
                    continue
                by_frame[i][track] = box
        for i, rows in by_frame.items():
            # The retained ID is preferred at frames where it has an observation.
            # Otherwise take the box supported by the most overlapping observations.
            best = ref if ref in rows else max(rows, key=lambda t: (
                sum(iou(rows[t], box) >= min_overlap for box in rows.values()),
                len(tracks[t]),
            ))
            edits[i][best] = ('correct_class' if best == ref else 'complete_track', ref, label)
            for t, box in rows.items():
                if t == best:
                    continue
                if iou(box, rows[best]) >= min_overlap:
                    edits[i][t] = ('drop_duplicate', ref, label)
                else:
                    unresolved.append({'frame': i, 'source_id': t, 'target_id': ref,
                                       'reason': 'competing_box_with_different_extent'})
    return edits, unresolved


def ambiguous_plans(path, candidates):
    approved = AMBIGUOUS_PAIRS.get(path.stem, set())
    pairs = {(case['suspect_id'], case['reference_id']): case for case in candidates}
    assert set(pairs) == approved
    edits = defaultdict(dict)
    unresolved = []
    if not pairs:
        return edits, unresolved
    tracks = collect_reference(path, {track for ids in pairs for track in ids})
    for (alt, ref), case in pairs.items():
        matched = set(case['near_frames'])
        original_class = case['reference_class']
        for i in matched:
            assert iou(tracks[alt][i], tracks[ref][i]) >= .85
            edits[i][alt] = ('drop_duplicate', ref, original_class)
            edits[i][ref] = ('flag_class_review', ref, original_class)
        for i in sorted(tracks[alt].keys() - matched):
            unresolved.append({'frame': i, 'source_id': alt, 'target_id': ref,
                               'reason': 'unconfirmed_class_or_identity_outside_overlap'})
    return edits, unresolved


def background_plans(path):
    tracks = collect_reference(path, {658})
    assert len(tracks[658]) == 46
    edits = {i: {658: ('drop_background', None, None)} for i in tracks[658]}
    candidates = ROOT / 'vehicle_label_conflicts/untracked_vehicle_duplicates_v38.json'
    [group] = json.loads(candidates.read_text(encoding='utf-8'))['neu_001']
    assert group['track_id'] == 658 and len(group['samples']) == 3
    for sample in group['samples']:
        assert sample['iou'] >= .96 and sample['box'].get('track_id') is None
        edits[sample['frame']][(None, sample['index'])] = ('drop_background', None, None)
    return edits, []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    version = parser.add_mutually_exclusive_group()
    version.add_argument('--output-version', type=int, choices=BATCHES, default=32)
    version.add_argument('--followup', action='store_true', help='Alias for --output-version 33')
    args = parser.parse_args()
    output_version = 33 if args.followup else args.output_version
    source = ROOT / f'botsort_by_class_60_repaired_v{output_version - 1}'
    target = ROOT / f'botsort_by_class_60_repaired_v{output_version}'
    source_boxes, chains, fragments = BATCHES[output_version]
    paths = sorted(source.glob('*.jsonl'))
    assert len(paths) == 13
    target.mkdir(exist_ok=True)
    report = {}
    totals = Counter()
    candidates = None
    if output_version == 35:
        candidates = json.loads((ROOT / 'vehicle_label_conflicts/vehicle_fragments_v34.json')
                                .read_text(encoding='utf-8'))
    for path in paths:
        parked_night = output_version == 37 and path.stem == 'hust_001'
        plans = (ambiguous_plans(path, candidates[path.stem]) if candidates is not None
                 else chain_plans(path, chains.get(path.stem, ()),
                                  last_frames={1856: 580} if parked_night else None,
                                  min_overlap=.70 if parked_night else .85))
        if output_version == 39 and path.stem == 'neu_001':
            plans = background_plans(path)
        counts, report[path.stem] = write_video(
            path, fragments.get(path.stem, ()), target, plans,
        )
        totals.update(counts)
    assert totals['frames'] == 26667 and totals['boxes_before'] == source_boxes
    assert totals['boxes_after'] == totals['boxes_before'] - totals['drop_duplicate'] - totals['drop_background']
    (target / 'audit.json').write_text(
        json.dumps({'counts': dict(totals), 'videos': report}, indent=2), encoding='utf-8'
    )
    print(dict(totals), flush=True)


if __name__ == '__main__':
    main()
