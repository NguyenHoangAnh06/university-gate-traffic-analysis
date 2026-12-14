"""Reconnect short track fragments using bidirectional motion and unique matches."""
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[1] / 'review/tracker_all13'
source = root / 'botsort_by_class_60_repaired_v4'
review = os.environ.get('TRACK_LINK_REVIEW')
allowed = None if not review else {tuple(row) for row in json.loads(Path(review).read_text(encoding='utf-8'))}
out = root / ('botsort_by_class_60_repaired_v6' if review else 'botsort_by_class_60_repaired_v5')
out.mkdir(exist_ok=True)

def iou(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]))
    h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    return w*h/max((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h,1e-9)

def velocity(segment):
    if len(segment)!=4 or segment[-1][0]-segment[0][0]!=3:
        return None
    moves=[((b[1]['xyxy'][0]+b[1]['xyxy'][2]-a[1]['xyxy'][0]-a[1]['xyxy'][2])/2,
            (b[1]['xyxy'][1]+b[1]['xyxy'][3]-a[1]['xyxy'][1]-a[1]['xyxy'][3])/2)
           for a,b in zip(segment,segment[1:])]
    vx,vy=(median(d[k] for d in moves) for k in range(2))
    if max(math.hypot(x-vx,y-vy) for x,y in moves)>max(3,math.hypot(vx,vy)*.45):
        return None
    return vx,vy

def shift(box, speed, dt):
    return [x+speed[k%2]*dt for k,x in enumerate(box)]

def candidate(a,b,va,vb,gap):
    size=lambda q:math.hypot(q[2]-q[0],q[3]-q[1])
    scale=max(1,min(size(a),size(b)))
    if math.hypot(va[0]-vb[0],va[1]-vb[1])>max(3,scale*.10):
        return 0
    if min(math.hypot(*va),math.hypot(*vb))<1.5:
        return 0
    return min(iou(shift(a,va,gap),b),iou(shift(b,vb,-gap),a))

summary={}
for path in sorted(source.glob('*.jsonl')):
    with path.open(encoding='utf-8') as stream:
        frames=[json.loads(line) for line in stream]
    tracks=defaultdict(list)
    for i,f in enumerate(frames):
        for box in f['detections']:
            if box.get('track_id') is not None:
                tracks[box['track_id']].append((i,box))
    starts=defaultdict(list)
    for track,points in tracks.items():
        speed=velocity(points[:4])
        if speed:
            i,box=points[0]
            starts[i,box['class']].append((track,box,speed))
    outgoing,incoming=defaultdict(list),defaultdict(list)
    for track,points in tracks.items():
        speed=velocity(points[-4:])
        if not speed:
            continue
        i,box=points[-1]
        for gap in range(1,6):
            for dest,next_box,next_speed in starts[i+gap,box['class']]:
                score=candidate(box['xyxy'],next_box['xyxy'],speed,next_speed,gap)
                if score>=.45:
                    outgoing[track].append((score,dest))
                    incoming[dest].append((score,track))
    links={}
    changes=[]
    for track,options in outgoing.items():
        options.sort(reverse=True)
        score,dest=options[0]
        reverse=sorted(incoming[dest],reverse=True)
        if score<.72 or reverse[0][1]!=track:
            continue
        if any(len(xs)>1 and xs[0][0]-xs[1][0]<.18 for xs in (options,reverse)):
            continue
        a,old=tracks[track][-1]
        b,new=tracks[dest][0]
        # A competing same-class track near an endpoint makes a merge ambiguous.
        if any(r.get('track_id') not in (None,track,dest) and r['class']==old['class']
               and iou(q['xyxy'],r['xyxy'])>.35
               for i,q in ((a,old),(b,new)) for r in frames[i]['detections']):
            continue
        if allowed is not None and (path.stem,track,dest) not in allowed:
            continue
        links[dest]=track
        changes.append({'from_id':track,'to_id':dest,'last_frame':a,'first_frame':b,
                        'class':old['class'],'score':round(score,3),'boxes_updated':len(tracks[dest])})
    for dest in sorted(links,key=lambda t:tracks[t][0][0]):
        parent=links[dest]
        links[dest]=links.get(parent,parent)
    assigned=Counter()
    labels={}
    tmp=out/path.with_suffix('.partial').name
    with tmp.open('w',encoding='utf-8') as stream:
        for f in frames:
            seen=set()
            for r in f['detections']:
                track=r.get('track_id')
                if track is None:
                    continue
                track=links.get(track,track)
                r['track_id']=track
                if track in seen or labels.setdefault(track,r['class'])!=r['class']:
                    raise ValueError(f'{path.stem}: invalid merged track {track}')
                seen.add(track)
                assigned[r['class']]+=1
            stream.write(json.dumps(f,separators=(',',':'))+'\n')
    tmp.replace(out/path.name)
    summary[path.stem]={'frames':len(frames),'assigned':sum(assigned.values()),'links':changes}
    print(path.stem,len(changes),flush=True)
report={'frames':sum(r['frames'] for r in summary.values()),'assigned':sum(r['assigned'] for r in summary.values()),
        'joins':sum(len(r['links']) for r in summary.values()),'videos':summary}
assert report['frames']==26667 and report['assigned']==1469136
(out/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print({k:v for k,v in report.items() if k!='videos'},flush=True)

