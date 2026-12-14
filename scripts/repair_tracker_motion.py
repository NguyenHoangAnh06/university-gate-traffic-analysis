"""Audit trajectory links and split strong motion contradictions."""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[1] / 'review/tracker_all13'
source = root / 'botsort_by_class_60_repaired_v2'
out = root / 'botsort_by_class_60_repaired_v3'
out.mkdir(exist_ok=True)

def center(row):
    x,y,u,v = row['xyxy']
    return (x+u)/2,(y+v)/2,math.hypot(u-x,v-y)

def direction(points):
    steps = [(b[1]-a[1],b[2]-a[2]) for a,b in zip(points,points[1:]) if b[0]-a[0]==1]
    if len(steps)<3:
        return None
    vx,vy = (median(step[k] for step in steps) for k in range(2))
    if math.hypot(vx,vy)<3 or sum(x*vx+y*vy>0 for x,y in steps)!=len(steps):
        return None
    return vx,vy

report = {}
for path in sorted(source.glob('*.jsonl')):
    with path.open(encoding='utf-8') as stream:
        frames = [json.loads(line) for line in stream]
    tracks = defaultdict(list)
    for i,frame in enumerate(frames):
        for row in frame['detections']:
            if row.get('track_id') is not None:
                tracks[row['track_id']].append((i,*center(row),row))
    next_id = max(tracks, default=0)+1
    changes = []
    for track, points in tracks.items():
        cuts = {}
        for k,(a,b) in enumerate(zip(points,points[1:]),1):
            gap = b[0]-a[0]
            dx,dy = b[1]-a[1],b[2]-a[2]
            jump = math.hypot(dx,dy)
            scale = max(a[3],b[3],1)
            if not (gap >= 10 and jump>=250 and jump/scale>=3):
                continue
            before = direction(points[max(0,k-5):k])
            after = direction(points[k:k+5])
            if before and after and all(
                (dx*vx+dy*vy)/(jump*math.hypot(vx,vy)) < -.75 for vx,vy in (before,after)
            ):
                cuts[k] = 'opposes_motion_on_both_sides'
        for k,(a,b) in enumerate(zip(points,points[1:]),1):
            if not (1 <= b[0]-a[0] <= 3):
                continue
            jump = math.hypot(b[1]-a[1],b[2]-a[2])
            if jump < 150 or jump < 2*max(a[3],b[3],1):
                continue
            left = points[max(0,k-4):k]
            right = points[k:k+4]
            if len(left)<4 or len(right)<4:
                continue
            def stable(segment, anchor):
                return all(math.hypot(p[1]-anchor[1],p[2]-anchor[2]) < .25*jump for p in segment) and segment[-1][0]-segment[0][0]==3
            if stable(left,a) and stable(right,b) and not any(abs(k-q)<4 for q in cuts):
                cuts[k] = 'abrupt_jump_between_stable_positions'
        assigned = track
        for k,point in enumerate(points):
            if k in cuts:
                assigned = next_id
                next_id += 1
                changes.append({'old_id':track,'new_id':assigned,'frame':point[0],'previous_frame':points[k-1][0],
                                'class':point[-1]['class'],'reason':cuts[k]})
            point[-1]['track_id'] = assigned
    labels = {}
    pending = 0
    assigned_count = 0
    tmp = out / (path.stem+'.partial')
    with tmp.open('w',encoding='utf-8') as stream:
        for frame in frames:
            seen = set()
            for box in frame['detections']:
                track = box.get('track_id')
                if track is None:
                    pending += 1
                    continue
                if track in seen or labels.setdefault(track,box['class']) != box['class']:
                    raise ValueError(f'Invalid ID in {path.stem}: {track}')
                seen.add(track)
                assigned_count += 1
            stream.write(json.dumps(frame,separators=(',',':'))+'\n')
    tmp.replace(out/path.name)
    report[path.stem] = {'frames':len(frames),'unassigned':pending,'assigned':assigned_count,'cuts':changes}
    print(path.stem,dict(Counter(change['reason'] for change in changes)),flush=True)
summary = {'frames':sum(r['frames'] for r in report.values()),'unassigned':sum(r['unassigned'] for r in report.values()),
           'cuts_by_rule':dict(Counter(c['reason'] for r in report.values() for c in r['cuts'])),'videos':report}
(out/'audit.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print({k:v for k,v in summary.items() if k!='videos'},flush=True)
