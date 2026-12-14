"""Recover jointly missing bike IDs and rider roles across short gaps."""
import json
from collections import Counter,defaultdict
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
source=root/'botsort_by_class_60_repaired_v14'
out=root/'botsort_by_class_60_repaired_v15'
out.mkdir(exist_ok=True)

def overlap(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda x:(x[2]-x[0])*(x[3]-x[1])
    return inter/max(area(a)+area(b)-inter,1e-9)

def relative(person,bike):
    x,y,u,v=person
    a,b,c,d=bike
    return ((x+u-a-c)/max(1,2*(c-a)),(v-b)/max(1,d-b))

def blend(a,b,t):
    return [(1-t)*x+t*y for x,y in zip(a,b)]

report={}
total=Counter()
for path in sorted(source.glob('*.jsonl')):
    with path.open() as stream:
        frames=[json.loads(line) for line in stream]
    index=[]
    pairs=defaultdict(list)
    for i,f in enumerate(frames):
        ids={r['track_id']:r for r in f['detections'] if r.get('track_id') is not None}
        assert len(ids)==sum(r.get('track_id') is not None for r in f['detections'])
        index.append(ids)
        for t,r in ids.items():
            if r.get('role_review')=='rider_candidate':
                pairs[t,r['rider_vehicle_track_id']].append(i)
    proposals=defaultdict(dict)
    for (person,bike),times in pairs.items():
        for a,b in zip(times,times[1:]):
            if not 2<=b-a<=4 or bike not in index[a] or bike not in index[b]:
                continue
            left,right=(index[i][bike] for i in (a,b))
            if min(left['conf'],right['conf'])<.55 or overlap(left['xyxy'],right['xyxy'])<.4:
                continue
            before,after=(relative(index[i][person]['xyxy'],index[i][bike]['xyxy']) for i in (a,b))
            if abs(before[0]-after[0])>.12 or abs(before[1]-after[1])>.16:
                continue
            matches=[]
            for i in range(a+1,b):
                r=index[i].get(person)
                if r is None or r.get('role_review')!='pedestrian_or_rider' or r['conf']<.5 or bike in index[i]:
                    break
                t=(i-a)/(b-a)
                predicted=blend(left['xyxy'],right['xyxy'],t)
                rows=frames[i]['detections']
                scored=sorted(((overlap(predicted,q['xyxy']),j) for j,q in enumerate(rows) if q['class']=='motorcycle'),reverse=True)
                if not scored or scored[0][0]<.78 or (len(scored)>1 and scored[0][0]-scored[1][0]<.18):
                    break
                score,j=scored[0]
                q=rows[j]
                if q.get('track_id') is not None or q['conf']<.25:
                    break
                dx,dy=relative(r['xyxy'],q['xyxy'])
                rx,ry=blend(before,after,t)
                if abs(dx)>.30 or not .22<=dy<=.96 or abs(dx-rx)>.10 or abs(dy-ry)>.13:
                    break
                matches.append((i,j,score))
            else:
                for i,j,score in matches:
                    proposals[i,j].setdefault(bike,{})[person]=score
    used=Counter((i,bike) for (i,j),alternatives in proposals.items() for bike in alternatives)
    edits=defaultdict(list)
    for (i,j),alternatives in proposals.items():
        if len(alternatives)!=1:
            continue
        bike,people=next(iter(alternatives.items()))
        if used[i,bike]==1:
            edits[i].append((j,bike,people))
    totals_by_video=Counter()
    examples=[]
    labels={}
    tmp=out/path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as orig,tmp.open('w',encoding='utf-8') as dst:
        for i,line in enumerate(orig):
            f=frames[i]
            assert int(f['canonical_frame_index'])==i
            changed=set()
            for j,bike,people in edits[i]:
                for person in people:
                    assert person not in changed
                    changed.add(person)
                    index[i][person].update(role_review='rider_candidate',rider_vehicle_track_id=bike,
                                           pedestrian_count_eligible=False,rider_role_evidence='bike_id_gap_recovery')
                q=f['detections'][j]
                q.update(track_id=bike,track_repair='rider_pair_gap')
                totals_by_video.update(bike_ids=1,rider_boxes=len(people))
                if len(examples)<4:
                    examples.append(dict(frame=i,bike_id=bike,person_ids=list(people),bike_box=q['xyxy'],
                                         person_box=index[i][next(iter(people))]['xyxy']))
            seen=set()
            for r in f['detections']:
                t=r.get('track_id')
                if t is not None:
                    assert t not in seen and labels.setdefault(t,r['class'])==r['class']
                    seen.add(t)
            totals_by_video.update(frames=1,boxes=len(f['detections']))
            dst.write(json.dumps(f,separators=(',',':'))+'\n' if edits[i] else line)
    tmp.replace(out/path.name)
    report[path.stem]={'counts':dict(totals_by_video),'examples':examples}
    total.update(totals_by_video)
    print(path.stem,totals_by_video['bike_ids'],totals_by_video['rider_boxes'],flush=True)
assert len(report)==13 and (total['frames'],total['boxes'])==(26667,2180881)
(out/'audit.json').write_text(json.dumps({'total':dict(total),'videos':report},indent=2))
print(dict(total),flush=True)
