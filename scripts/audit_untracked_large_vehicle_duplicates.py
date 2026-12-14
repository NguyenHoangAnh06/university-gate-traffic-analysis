"""Find unassigned vehicle boxes that repeatedly duplicate a continuous track."""
import argparse
import json
from collections import defaultdict

from audit_parked_vehicle_identity_switches import ROOT
from resolve_vutm_bus_identity_switches import iou


VEHICLES = {'car', 'truck', 'bus'}


def review(path):
    frames = []
    track_frames = defaultdict(set)
    with path.open(encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            frame = json.loads(line)
            assert i == int(frame['canonical_frame_index'])
            rows = [(j, row) for j, row in enumerate(frame['detections']) if row['class'] in VEHICLES]
            frames.append(rows)
            for _, row in rows:
                track = row.get('track_id')
                if track is not None:
                    track_frames[track].add(i)
    groups = defaultdict(list)
    for i, rows in enumerate(frames):
        tracked = [(j, row) for j, row in rows if row.get('track_id') is not None]
        for j, row in rows:
            if row.get('track_id') is not None or row.get('class_review'):
                continue
            overlaps = [(iou(row['xyxy'], ref['xyxy']), k, ref) for k, ref in tracked]
            neighbors = [(score, k, ref) for score, k, ref in overlaps if score >= .55]
            if len(neighbors) != 1:
                continue
            score, k, ref = neighbors[0]
            reference_frames = track_frames[ref['track_id']]
            threshold = .92 if row['class'] == ref['class'] else .96
            if (score < threshold or len(reference_frames) < 20 or ref.get('class_review')
                    or not all(i + d in reference_frames for d in (-2, -1, 1, 2))):
                continue
            groups[(ref['track_id'], row['class'])].append({
                'frame': i, 'index': j, 'reference_index': k,
                'iou': round(score, 4), 'box': row, 'reference': ref,
            })
    report = []
    for (track, cls), rows in groups.items():
        if len({row['frame'] for row in rows}) >= 3:
            report.append({'track_id': track, 'duplicate_class': cls,
                           'reference_class': rows[0]['reference']['class'], 'samples': rows})
    return sorted(report, key=lambda group: -len(group['samples']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=35)
    args = parser.parse_args()
    source = ROOT / f'botsort_by_class_60_repaired_v{args.version}'
    paths = sorted(source.glob('*.jsonl'))
    assert len(paths) == 13
    report = {}
    for path in paths:
        groups = review(path)
        report[path.stem] = groups
        print(path.stem, len(groups), sum(len(g['samples']) for g in groups), flush=True)
    out = ROOT / 'vehicle_label_conflicts' / f'untracked_vehicle_duplicates_v{args.version}.json'
    out.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
