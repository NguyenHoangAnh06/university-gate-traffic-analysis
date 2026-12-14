"""Fill isolated one-frame box gaps with conservative linear interpolation."""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
source=root/'botsort_by_class_60_repaired_v7'
out=root/'botsort_by_class_60_repaired_v8'
out.mkdir(exist_ok=True)

def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda x:(x[2]-x[0])*(x[3]-x[1])
    return inter/max(area(a)+area(b)-inter,1e-9)

def assess(points):
    if min(p['conf'] for p in points)<.50:
        return None
    a,b,c,d=(p['xyxy'] for p in points)
    scale=min(b[2]-b[0],b[3]-b[1],c[2]-c[0],c[3]-c[1])
    if scale<22 or iou(b,c)<.45:
        return None
    steps=np.array([np.subtract(b,a),np.subtract(c,b)/2,np.subtract(d,c)])
    if np.max(np.abs(steps-steps[1]))>max(2,scale*.10):
        return None
    if any(abs(y-x)>scale*.18 for x,y in zip(b,c)):
        return None
    return [(x+y)/2 for x,y in zip(b,c)]

def clear(box, rows, category):
    # A nearby box of the same class indicates a missed assignment or duplicate.
    # A large overlapping vehicle can also make the interpolated target invisible.
    for r in rows:
        other=r['xyxy']
        if r['class']==category and iou(box,other)>.15:
            return False
        if r['class'] in ('car','truck','bus') and r['class']!=category:
            inside=max(0,min(box[2],other[2])-max(box[0],other[0]))*max(0,min(box[3],other[3])-max(box[1],other[1]))
            if inside>.35*(box[2]-box[0])*(box[3]-box[1]):
                return False
    return True

report={}
for path in sorted(source.glob('*.jsonl')):
    with path.open(encoding='utf-8') as stream:
        frames=[json.loads(line) for line in stream]
    tracks=defaultdict(dict)
    for i,f in enumerate(frames):
        for r in f['detections']:
            t=r.get('track_id')
            if t is not None:
                tracks[t][i]=r
    controls=Counter()
    additions=defaultdict(list)
    examples=[]
    for t,points in tracks.items():
        for i in points:
            if any(i+j not in points for j in (-2,-1,1,2)):
                continue
            anchors=[points[i+j] for j in (-2,-1,1,2)]
            coords=assess(anchors)
            if coords is None:
                continue
            label=anchors[0]['class']
            existing=points.get(i)
            rows=frames[i]['detections']
            if not clear(coords,(r for r in rows if r is not existing),label):
                continue
            if existing is not None:
                overlap=iou(coords,existing['xyxy'])
                controls['total']+=1
                controls['iou_at_least_75']+=overlap>=.75
                controls['iou_below_50']+=overlap<.50
    # Missing observations need a separate iteration because i is absent from points.
    for t,points in tracks.items():
        for before in points:
            i=before+1
            if i in points or any(i+j not in points for j in (-2,-1,1,2)):
                continue
            anchors=[points[i+j] for j in (-2,-1,1,2)]
            coords=assess(anchors)
            label=anchors[0]['class']
            if coords is None or not clear(coords,frames[i]['detections'],label):
                continue
            additions[i].append(dict({'class':label},raw_label=anchors[0]['raw_label'],
                 conf=None,xyxy=[round(x,1) for x in coords],track_id=t,track_repair='interpolated_one_frame'))
    counts=Counter()
    tmp=out/path.with_suffix('.partial').name
    with tmp.open('w',encoding='utf-8') as stream:
        for i,f in enumerate(frames):
            rows=f['detections']
            for row in additions[i]:
                if any(other is not row and other['class']==row['class'] and iou(other['xyxy'],row['xyxy'])>.15 for other in additions[i]):
                    continue
                rows.append(row)
                counts[row['class']]+=1
                examples.append({'frame':i,**row})
            ids=[r['track_id'] for r in rows if r.get('track_id') is not None]
            assert len(ids)==len(set(ids))
            stream.write(json.dumps(f,separators=(',',':'))+'\n')
    tmp.replace(out/path.name)
    report[path.stem]={'frames':len(frames),'added':dict(counts),'controls':dict(controls),'additions':examples}
    print(path.stem,sum(counts.values()),dict(controls),flush=True)
total,controls=Counter(),Counter()
for row in report.values():
    total.update(row['added'])
    controls.update(row['controls'])
(out/'audit.json').write_text(json.dumps({'added':dict(total),'controls':dict(controls),'videos':report},indent=2))
print(dict(total),dict(controls),flush=True)
