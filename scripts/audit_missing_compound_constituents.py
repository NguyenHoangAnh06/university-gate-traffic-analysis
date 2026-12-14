"""Find existing unassigned constituent boxes at protected compound detections."""
import argparse
import json
from collections import Counter

from audit_vehicle_observation_gaps import coverage
from audit_nested_parked_vehicle_boxes import ROOT, REVIEW
from resolve_vutm_bus_identity_switches import iou


def inspect(path, decisions):
    if not decisions:
        return []
    with path.open(encoding='utf-8') as stream:
        rows = [json.loads(line)['detections'] for line in stream]
    tracked = [{r['track_id']: r for r in frame if r.get('track_id') is not None} for frame in rows]
    candidates = []
    for case in decisions:
        composite = case['drop']
        first, missing = case['keep']
        for i in case['near_frames']:
            ids = tracked[i]
            if composite not in ids or first not in ids or missing in ids:
                continue
            if any(r.get(k) == composite for r in rows[i]
                   for k in ('rider_vehicle_track_id', 'bicycle_rider_track_id')):
                continue
            anchors = [(j, tracked[j][missing]) for j in range(max(0, i-5), min(len(rows), i+6))
                       if missing in tracked[j]]
            if not anchors:
                continue
            anchor_frame, anchor = min(anchors, key=lambda point: abs(point[0]-i))
            scored = sorted(((iou(anchor['xyxy'], r['xyxy']), j, r) for j, r in enumerate(rows[i])
                            if r['class'] == anchor['class'] and r.get('track_id') not in {composite, first}),
                            key=lambda row: -row[0])
            if not scored:
                continue
            score, j, match = scored[0]
            alternative = scored[1][0] if len(scored) > 1 else 0
            if score <= .80 or score - alternative <= .15 or match.get('track_id') is not None:
                continue
            big, box1, box2 = [r['xyxy'] for r in (ids[composite], ids[first], match)]
            if coverage(box1,big) < .91 or coverage(box2,big) < .42 or iou(box1,box2) > .18:
                continue
            candidates.append({'frame': i, 'drop_id': composite, 'retained_id': first,
                               'attachment_id': missing, 'attachment_index': j, 'attachment': match,
                               'anchor_frame': anchor_frame, 'anchor': anchor, 'large': ids[composite],
                               'retained': ids[first], 'anchor_iou': round(score, 4)})
    claims = Counter((c['frame'], c['attachment_index']) for c in candidates)
    return [c for c in candidates if claims[c['frame'], c['attachment_index']] == 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=52)
    args = parser.parse_args()
    source = ROOT / f'botsort_by_class_60_repaired_v{args.version}'
    reports = json.loads((source/'audit.json').read_text(encoding='utf-8'))['videos']
    result = {}
    for path in sorted(source.glob('*.jsonl')):
        candidates = inspect(path, reports[path.stem]['decisions'])
        result[path.stem] = candidates
        print(path.stem, len(candidates), flush=True)
    assert len(result) == 13
    (REVIEW / f'missing_compound_constituents_v{args.version}.json').write_text(
        json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
