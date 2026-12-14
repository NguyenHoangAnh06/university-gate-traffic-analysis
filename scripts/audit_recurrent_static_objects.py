"""Rank stationary proposals for source-video review across the full test set."""
import argparse
import json
import math
from collections import defaultdict
from statistics import median

from audit_vehicle_observation_gaps import ROOT


OUTPUT = ROOT / 'gap_redetection_review'
CATEGORIES = {'person', 'motorcycle', 'bicycle', 'car', 'truck', 'bus'}


def inspect(path):
    tracks = defaultdict(list)
    links = set()
    with path.open(encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            frame = json.loads(line)
            assert int(frame['canonical_frame_index']) == i
            for row in frame['detections']:
                track = row.get('track_id')
                if row.get('rider_vehicle_track_id') is not None:
                    links.add(row['rider_vehicle_track_id'])
                if row.get('bicycle_rider_track_id') is not None:
                    links.add(row['bicycle_rider_track_id'])
                if track is not None and row['class'] in CATEGORIES:
                    tracks[track].append((i, row))
    candidates = []
    for track, rows in tracks.items():
        if len(rows) < 30 or track in links:
            continue
        confidence = median(r['conf'] for _, r in rows)
        if confidence > .58:
            continue
        shapes = [r['xyxy'] for _, r in rows]
        centers = [((x+u)/2, (y+v)/2) for x,y,u,v in shapes]
        cx, cy = [median(p[j] for p in centers) for j in (0, 1)]
        scale = median(math.hypot(u-x, v-y) for x,y,u,v in shapes)
        if scale < 11:
            continue
        drift = sorted(math.dist((cx,cy), p) for p in centers)
        if drift[int(.90*len(rows))] > max(6, .14*scale):
            continue
        if drift[-1] > max(14, .56*scale):
            continue
        sample_indexes = [0, len(rows)//3, len(rows)*2//3, len(rows)-1]
        samples = [{'frame': rows[j][0], 'box': rows[j][1]} for j in sample_indexes]
        priority = len(rows)*(1-confidence)/(1+drift[len(rows)//2]/max(4,.045*scale))
        candidates.append({
            'track_id': track, 'class': rows[0][1]['class'], 'observations': len(rows),
            'first': rows[0][0], 'last': rows[-1][0], 'priority': round(priority, 3),
            'median_conf': round(confidence, 4), 'samples': samples,
        })
    return sorted(candidates, key=lambda row: -row['priority'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', type=int, default=50)
    args = parser.parse_args()
    base = ROOT / f'botsort_by_class_60_repaired_v{args.version}'
    paths = sorted(base.glob('*.jsonl'))
    assert len(paths) == 13
    result = {}
    for path in paths:
        result[path.stem] = inspect(path)
        print(path.stem, len(result[path.stem]), flush=True)
    (OUTPUT / f'static_object_review_v{args.version}.json').write_text(
        json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
