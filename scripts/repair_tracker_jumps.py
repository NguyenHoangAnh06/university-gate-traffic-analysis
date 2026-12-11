"""Split extreme adjacent-frame identity jumps in the repaired tracker output."""
import json
import math
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[1] / 'review/tracker_all13'
source = root / 'botsort_by_class_60_repaired'
out = root / 'botsort_by_class_60_repaired_v2'
out.mkdir(exist_ok=True)
report = {}
for path in sorted(source.glob('*.jsonl')):
    with path.open(encoding='utf-8') as stream:
        frames = [json.loads(line) for line in stream]
    next_id = 1 + max(box['track_id'] for f in frames for box in f['detections'] if box.get('track_id') is not None)
    last, remap, labels = {}, {}, {}
    splits, queue = [], []
    counts = Counter()
    tmp = out / (path.stem + '.partial')
    with tmp.open('w', encoding='utf-8') as stream:
        for i, frame in enumerate(frames):
            seen = set()
            for box in frame['detections']:
                track = box.get('track_id')
                if track is None:
                    counts['unassigned'] += 1
                    continue
                x,y,u,v = box['xyxy']
                cx,cy,scale = (x+u)/2,(y+v)/2,math.hypot(u-x,v-y)
                if track in last:
                    j,px,py,previous_scale = last[track]
                    jump = math.hypot(cx-px,cy-py)
                    ratio = jump / max(scale,previous_scale,1)
                    gap = i-j
                    if (gap == 1 and jump >= 180 and ratio >= 2.5) or (gap >= 20 and jump >= 500 and ratio >= 5):
                        remap[track] = next_id
                        next_id += 1
                        splits.append(dict(frame=i,old_id=track,new_id=remap[track],category=box['class'],previous_frame=j,jump_px=round(jump),box=box['xyxy']))
                    elif (gap == 1 and jump > 150) or (gap >= 10 and ratio >= 2):
                        queue.append(dict(frame=i,previous_frame=j,track_id=remap.get(track,track),category=box['class'],jump_px=round(jump),relative_jump=round(ratio,2)))
                last[track] = i,cx,cy,scale
                repaired = remap.get(track,track)
                if repaired in seen or labels.setdefault(repaired,box['class']) != box['class']:
                    raise RuntimeError(f'Invalid track {repaired} in {path.name}:{i}')
                seen.add(repaired)
                box['track_id'] = repaired
                counts['assigned'] += 1
            stream.write(json.dumps(frame,separators=(',',':'))+'\n')
    tmp.replace(out/path.name)
    report[path.stem] = dict(frames=len(frames),counts=dict(counts),splits=splits,review=queue)
    print(path.stem,len(splits),len(queue),flush=True)
(out/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('TOTAL',sum(r['frames'] for r in report.values()),sum(len(r['splits']) for r in report.values()),sum(len(r['review']) for r in report.values()),flush=True)

