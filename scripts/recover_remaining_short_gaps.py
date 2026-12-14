"""Recover missed assignments between nearby observations of the same track."""
import json
from collections import Counter, defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[1] / 'review/tracker_all13/botsort_by_class_60_repaired_v6'
out = root.parent / 'botsort_by_class_60_repaired_v7'
out.mkdir(exist_ok=True)

def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda x: (x[2]-x[0])*(x[3]-x[1])
    return w*h / max(area(a)+area(b)-w*h, 1e-9)

report = {}
for source in sorted(root.glob('*.jsonl')):
    with source.open(encoding='utf-8') as stream:
        frames = [json.loads(line) for line in stream]
    tracks = defaultdict(list)
    for i, frame in enumerate(frames):
        for box in frame['detections']:
            if box.get('track_id') is not None:
                tracks[box['track_id']].append((i, box))
    proposals = defaultdict(list)
    for track, points in tracks.items():
        for (a,left),(b,right) in zip(points,points[1:]):
            if not 2 <= b-a <= 6 or min(left['conf'],right['conf']) < .30 or iou(left['xyxy'],right['xyxy']) < .25:
                continue
            for i in range(a+1,b):
                t = (i-a)/(b-a)
                expected = [(1-t)*x+t*y for x,y in zip(left['xyxy'],right['xyxy'])]
                options = sorted(((iou(expected,box['xyxy']), j, box.get('track_id'))
                                  for j,box in enumerate(frames[i]['detections'])
                                  if box['class']==left['class'] and box['conf']>=.20), reverse=True)
                if options and options[0][0]>=.75 and options[0][2] is None and (len(options)==1 or options[0][0]-options[1][0]>=.15):
                    proposals[i,options[0][1]].append(track)
    counts = Counter()
    controls = Counter()
    for points in tracks.values():
        for (a,left),(i,middle),(b,right) in zip(points,points[1:],points[2:]):
            if b-a not in (5,6) or min(left['conf'],right['conf']) < .30 or iou(left['xyxy'],right['xyxy']) < .25:
                continue
            t = (i-a)/(b-a)
            expected = [(1-t)*x+t*y for x,y in zip(left['xyxy'],right['xyxy'])]
            ranked = sorted(((iou(expected,q['xyxy']),q is middle) for q in frames[i]['detections'] if q['class']==middle['class'] and q['conf']>=.20),reverse=True)
            if ranked and ranked[0][0]>=.75 and (len(ranked)==1 or ranked[0][0]-ranked[1][0]>=.15):
                controls['same_existing_id' if ranked[0][1] else 'different_box'] += 1
    path = out / source.name
    tmp = path.with_suffix('.partial')
    with tmp.open('w',encoding='utf-8') as stream:
        for i, frame in enumerate(frames):
            seen = set()
            for j, box in enumerate(frame['detections']):
                candidates = proposals.get((i,j), [])
                if len(candidates)==1:
                    box['track_id'] = candidates[0]
                    box['track_repair'] = 'short_gap_v7'
                    counts[box['class']] += 1
                track = box.get('track_id')
                if track is not None:
                    if track in seen or tracks[track][0][1]['class'] != box['class']:
                        raise ValueError(f'{source.stem}: invalid track {track} at frame {i}')
                    seen.add(track)
            stream.write(json.dumps(frame,separators=(',',':'))+'\n')
    tmp.replace(path)
    report[source.stem] = {'frames':len(frames),'recovered':sum(counts.values()),'by_class':dict(counts),'masked_existing_box_controls':dict(controls)}
    print(source.stem,report[source.stem],flush=True)
(out/'summary.json').write_text(json.dumps({'videos':report,'recovered':sum(r['recovered'] for r in report.values())},indent=2),encoding='utf-8')

