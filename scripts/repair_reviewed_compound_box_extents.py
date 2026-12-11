"""Use separate detector proposals to correct reviewed parked-scooter extents."""
import argparse
import json
from collections import Counter

from audit_nested_parked_vehicle_boxes import ROOT, REVIEW
from audit_vehicle_observation_gaps import coverage
from resolve_vutm_bus_identity_switches import iou


PAIRS = {'vutm_001': (89635, 88927), 'vutm_002': (34879, 41533)}


def collect(path, pairs):
    if path.stem not in PAIRS:
        return []
    large, separate = PAIRS[path.stem]
    pair = next(c for c in pairs if {c['suspect_id'], c['reference_id']} == {large, separate})
    frames = set(pair['near_frames'])
    matches = []
    with path.open(encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            if i not in frames:
                continue
            frame = json.loads(line)
            assert i == int(frame['canonical_frame_index'])
            rows = frame['detections']
            row = next(r for r in rows if r.get('track_id') == large)
            keeper = next(r for r in rows if r.get('track_id') == separate)
            if any(r.get(key) == large for r in rows
                   for key in ('rider_vehicle_track_id', 'bicycle_rider_track_id')):
                continue
            original, other = row['xyxy'], keeper['xyxy']
            x, y, u, v = original
            w, h = u - x, v - y
            options = []
            for j, r in enumerate(rows):
                if r['class'] != 'motorcycle' or r.get('track_id') is not None:
                    continue
                box = r['xyxy']
                a, b, c, d = [(value-origin)/scale for value, origin, scale in
                              zip(box, (x,y,x,y), (w,h,w,h))]
                if (.14 <= a <= .43 and -.14 <= b <= .18 and .74 <= c <= 1.10 and .42 <= d <= .81
                        and coverage(box, original) >= .82 and iou(box, other) <= .26):
                    options.append((j,r))
            if len(options) == 1:
                [(j, proposal)] = options
                matches.append({'frame': i, 'proposal_index': j, 'proposal': proposal,
                                'composite': row, 'separate': keeper})
    return matches


def rewrite(path, choices, target):
    by_frame = {item['frame']: item for item in choices}
    assert len(by_frame) == len(choices)
    counts = Counter()
    changes = []
    temp = target / path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as source, temp.open('w', encoding='utf-8') as output:
        for i, line in enumerate(source):
            frame = json.loads(line)
            assert i == int(frame['canonical_frame_index'])
            rows = frame['detections']
            original_count = len(rows)
            if i in by_frame:
                item = by_frame.pop(i)
                j = item['proposal_index']
                assert rows[j] == item['proposal'] and rows[j].get('track_id') is None
                [old] = [k for k, row in enumerate(rows) if row == item['composite']]
                assert item['separate'] in rows and len({j,old}) == 2
                new = {**rows[j], 'track_id': rows[old]['track_id'],
                       'track_repair': 'reviewed_parked_extent'}
                if item.get('occluded'):
                    new['occluded_candidate'] = True
                if item.get('truncated'):
                    new['truncated_candidate'] = True
                assert new['class'] == rows[old]['class'] == item['separate']['class'] == 'motorcycle'
                assert sum(r.get('track_id') == new['track_id'] for r in rows) == 1
                rows[old] = new
                del rows[j]
                changes.append({**item,'composite_index': old,'replacement': new})
                line = json.dumps(frame, separators=(',', ':')) + '\n'
            counts.update(frames=1, boxes_before=original_count, boxes=len(rows))
            output.write(line)
    assert not by_frame
    counts['extents_corrected'] = len(changes)
    temp.replace(target/path.name)
    return counts, {'counts': dict(counts), 'changes': changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=53)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    source = ROOT / f'botsort_by_class_60_repaired_v{args.version}'
    paths = sorted(source.glob('*.jsonl'))
    assert len(paths) == 13
    candidate_path = REVIEW / f'reviewed_compound_extents_v{args.version}.json'
    if not args.apply:
        pairs = json.loads((REVIEW / f'nested_parked_vehicle_boxes_v{args.version}.json')
                           .read_text(encoding='utf-8'))
        candidates = {p.stem: collect(p, pairs[p.stem]) for p in paths}
        candidate_path.write_text(json.dumps(candidates, indent=2), encoding='utf-8')
        print({k:len(v) for k,v in candidates.items() if v}, flush=True)
        return
    candidates = json.loads(candidate_path.read_text(encoding='utf-8'))
    target = ROOT / f'botsort_by_class_60_repaired_v{args.version + 1}'
    target.mkdir(exist_ok=True)
    totals = Counter()
    videos = {}
    for path in paths:
        counts, videos[path.stem] = rewrite(path, candidates[path.stem], target)
        totals.update(counts)
    previous = json.loads((source/'audit.json').read_text(encoding='utf-8'))['counts']
    assert totals['frames'] == previous['frames'] and totals['boxes_before'] == previous['boxes']
    assert totals['boxes_before']-totals['boxes'] == totals['extents_corrected'] > 0
    (target/'audit.json').write_text(
        json.dumps({'counts':dict(totals),'videos': videos}, indent=2), encoding='utf-8')
    print(dict(totals), flush=True)


if __name__ == '__main__':
    main()
