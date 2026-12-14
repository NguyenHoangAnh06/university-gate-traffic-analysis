"""Audit tracking and suppress near-identical untracked proposals."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1] / 'review/tracker_all13/botsort_by_class_60'
output = root / 'dedup_review'
output.mkdir(exist_ok=True)
report = {}
for source in sorted(root.glob('*.jsonl')):
    counts = Counter()
    tracks = defaultdict(list)
    examples = []
    with source.open(encoding='utf-8') as stream, (output / source.name).open('w', encoding='utf-8') as target:
        for index, line in enumerate(stream):
            frame = json.loads(line)
            rows = frame['detections']
            ids = [r.get('track_id') for r in rows if r.get('track_id') is not None]
            counts['duplicate_ids'] += len(ids) - len(set(ids))
            counts['frames'] += 1
            counts['boxes'] += len(rows)
            counts['assigned'] += len(ids)
            grouped = defaultdict(list)
            for r in rows:
                grouped[r['class']].append(r)
                if r.get('track_id') is not None:
                    tracks[r['track_id']].append((index,r['class'],r['xyxy']))
            removed = set()
            for group in grouped.values():
                tracked = [r for r in group if r.get('track_id') is not None]
                if not tracked:
                    continue
                boxes = np.array([r['xyxy'] for r in tracked])
                areas = np.prod(np.maximum(0,boxes[:,2:]-boxes[:,:2]),axis=1)
                for r in group:
                    if r.get('track_id') is not None:
                        continue
                    box = np.array(r['xyxy'])
                    intersection = np.prod(np.maximum(0,np.minimum(boxes[:,2:],box[2:])-np.maximum(boxes[:,:2],box[:2])),axis=1)
                    union = areas + np.prod(np.maximum(0,box[2:]-box[:2])) - intersection
                    overlap = intersection / np.maximum(union,1e-9)
                    if (overlap >= .90).sum() == 1:
                        removed.add(id(r))
                        if len(examples)<5:
                            examples.append({'frame':index,'class':r['class'],'iou':round(float(overlap.max()),3),'box':r['xyxy']})
            counts['removed_untracked_overlap'] += len(removed)
            frame['detections'] = [r for r in rows if id(r) not in removed]
            target.write(json.dumps(frame,separators=(',',':'))+'\n')
    counts['tracks'] = len(tracks)
    counts['single_frame_tracks'] = sum(len(t)==1 for t in tracks.values())
    counts['mixed_class_tracks'] = sum(len({r[1] for r in t})>1 for t in tracks.values())
    for points in tracks.values():
        for (a,_,box),(b,_,other) in zip(points,points[1:]):
            if b-a >= 10:
                counts['relinks_after_at_least_1s'] += 1
            if b-a != 1:
                continue
            dx = (other[0]+other[2]-box[0]-box[2])/2
            dy = (other[1]+other[3]-box[1]-box[3])/2
            if dx*dx+dy*dy > 150**2:
                counts['adjacent_center_jumps_over_150px'] += 1
    report[source.stem] = {'counts':dict(counts),'examples':examples}
    print(source.stem,dict(counts),flush=True)
total = Counter()
for row in report.values():
    total.update(row['counts'])
(output/'audit.json').write_text(json.dumps({'total':dict(total),'videos':report},indent=2),encoding='utf-8')
print(dict(total),flush=True)
