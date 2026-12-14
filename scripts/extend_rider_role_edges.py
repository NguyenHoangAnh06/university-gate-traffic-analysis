"""Extend stable rider-role intervals by up to four observed frames."""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
source=root/'botsort_by_class_60_repaired_v13'
out=root/'botsort_by_class_60_repaired_v14'
out.mkdir(exist_ok=True)

def geometry(person,bike):
    x,y,u,v=person['xyxy']
    a,b,c,d=bike['xyxy']
    if min(c-a,d-b,v-y)<18:
        return None
    return (((x+u)-(a+c))/(2*(c-a)),(v-b)/(d-b),(v-y)/(d-b),
            ((x+u)/2,(y+v)/2),((a+c)/2,(b+d)/2))

report={}
totals=Counter()
for path in sorted(source.glob('*.jsonl')):
    with path.open(encoding='utf-8') as stream:
        frames=[json.loads(line) for line in stream]
    indexed=[]
    seeded=defaultdict(list)
    for i,f in enumerate(frames):
        ids={r['track_id']:r for r in f['detections'] if r.get('track_id') is not None}
        assert len(ids)==sum(r.get('track_id') is not None for r in f['detections'])
        indexed.append(ids)
        for person,r in ids.items():
            if r.get('role_review')=='rider_candidate':
                seeded[person,r['rider_vehicle_track_id']].append(i)
    proposals=defaultdict(set)
    for (person,bike),times in seeded.items():
        for step,order in [(-1,times),(1,times[::-1])]:
            stable=set(times)
            for i in order:
                if i+step in stable or any(i-step*j not in stable for j in range(4)):
                    continue
                anchors=[geometry(indexed[i-step*j][person],indexed[i-step*j][bike]) for j in range(4)]
                if any(a is None for a in anchors):
                    continue
                anchor=anchors[0]
                ref=[median(a[k] for a in anchors) for k in range(3)]
                tolerance=(.095,.13,.25)
                if any(abs(a[k]-ref[k])>tolerance[k] for a in anchors for k in range(3)):
                    continue
                for j in range(1,5):
                    pos=i+step*j
                    if not 0<=pos<len(frames):
                        break
                    r,q=indexed[pos].get(person),indexed[pos].get(bike)
                    if not r or not q or r['class']!='person' or q['class']!='motorcycle':
                        break
                    if r.get('role_review')!='pedestrian_or_rider' or min(r['conf'],q['conf'])<.48:
                        break
                    g=geometry(r,q)
                    if not g or abs(g[0])>.27 or not .25<=g[1]<=.95 or any(abs(g[k]-ref[k])>tolerance[k] for k in range(3)):
                        break
                    dp=[g[3][k]-anchor[3][k] for k in range(2)]
                    db=[g[4][k]-anchor[4][k] for k in range(2)]
                    if math.hypot(*db)<2*j or math.hypot(dp[0]-db[0],dp[1]-db[1])>7:
                        break
                    proposals[pos,person].add(bike)
    changes=defaultdict(dict)
    for (i,person),bikes in proposals.items():
        if len(bikes)==1:
            changes[i][person]=next(iter(bikes))
    counts=Counter()
    examples=[]
    tmp=out/path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as orig,tmp.open('w',encoding='utf-8') as dst:
        for i,line in enumerate(orig):
            f=frames[i]
            assert int(f['canonical_frame_index'])==i
            rows=f['detections']
            for person,bike in changes.get(i,{}).items():
                r=indexed[i][person]
                assert r['role_review']=='pedestrian_or_rider'
                r.update(role_review='rider_candidate',rider_vehicle_track_id=bike,
                         pedestrian_count_eligible=False,rider_role_evidence='stable_moving_pair_edge')
                if len(examples)<4:
                    examples.append(dict(frame=i,person_box=r['xyxy'],bike_box=indexed[i][bike]['xyxy']))
            counts.update(frames=1,boxes=len(rows),rider_boxes_added=len(changes.get(i,{})))
            dst.write(json.dumps(f,separators=(',',':'))+'\n' if i in changes else line)
    tmp.replace(out/path.name)
    totals.update(counts)
    report[path.stem]={'counts':dict(counts),'examples':examples}
    print(path.stem,counts['rider_boxes_added'],flush=True)
assert len(report)==13 and (totals['frames'],totals['boxes'])==(26667,2180881)
(out/'audit.json').write_text(json.dumps({'total':dict(totals),'videos':report},indent=2))
print(dict(totals),flush=True)
