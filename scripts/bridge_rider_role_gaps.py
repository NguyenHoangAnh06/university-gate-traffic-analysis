"""Bridge short rider-role gaps supported by the same person and vehicle."""
import json
from collections import Counter, defaultdict
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
source=root/'botsort_by_class_60_repaired_v12'
out=root/'botsort_by_class_60_repaired_v13'
out.mkdir(exist_ok=True)

def geometry(person,bike):
    x,y,u,v=person['xyxy']
    a,b,c,d=bike['xyxy']
    if min(c-a,d-b,v-y)<12:
        return None
    return (((x+u)-(a+c))/(2*(c-a)), (v-b)/(d-b), (v-y)/(d-b))

audit={}
totals=Counter()
for path in sorted(source.glob('*.jsonl')):
    with path.open(encoding='utf-8') as stream:
        frames=[json.loads(line) for line in stream]
    indexed=[]
    riders=defaultdict(list)
    for i,f in enumerate(frames):
        index={r['track_id']:r for r in f['detections'] if r.get('track_id') is not None}
        assert len(index)==sum(r.get('track_id') is not None for r in f['detections'])
        indexed.append(index)
        for person,r in index.items():
            if r.get('role_review')=='rider_candidate':
                riders[person].append((i,r['rider_vehicle_track_id']))
    edits=[]
    changed_frames=set()
    for person,observations in riders.items():
        for (a,vehicle),(b,next_vehicle) in zip(observations,observations[1:]):
            if vehicle!=next_vehicle or not 2<=b-a<=16:
                continue
            before,after=(geometry(indexed[i][person],indexed[i][vehicle]) for i in (a,b))
            if before is None or after is None:
                continue
            tolerances=(.16,.22,.42)
            if any(abs(x-y)>t for x,y,t in zip(before,after,tolerances)):
                continue
            for i in range(a+1,b):
                pp,bb=indexed[i].get(person),indexed[i].get(vehicle)
                if not pp or not bb or pp['class']!='person' or bb['class']!='motorcycle':
                    break
                shape=geometry(pp,bb)
                if shape is None or not .22<=shape[1]<=.97 or abs(shape[0])>.34:
                    break
                alpha=(i-a)/(b-a)
                expected=[(1-alpha)*x+alpha*y for x,y in zip(before,after)]
                if any(abs(x-y)>t for x,y,t in zip(shape,expected,tolerances)):
                    break
            else:
                for i in range(a+1,b):
                    pp=indexed[i][person]
                    pp.update(role_review='rider_candidate',rider_vehicle_track_id=vehicle,
                              pedestrian_count_eligible=False,rider_role_evidence='same_pair_gap_bridge')
                    changed_frames.add(i)
                edits.append({'person':person,'motorcycle':vehicle,'before':a,'after':b,'boxes':b-a-1})
    tmp=out/path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as before,tmp.open('w',encoding='utf-8') as after:
        for i,(line,frame) in enumerate(zip(before,frames)):
            after.write(json.dumps(frame,separators=(',',':'))+'\n' if i in changed_frames else line)
    tmp.replace(out/path.name)
    info={'frames':len(frames),'boxes':sum(len(f['detections']) for f in frames),'bridged_boxes':sum(e['boxes'] for e in edits)}
    totals.update(info)
    audit[path.stem]={**info,'edits':edits}
    print(path.stem,len(edits),info['bridged_boxes'],flush=True)
assert len(audit)==13 and (totals['frames'],totals['boxes'])==(26667,2180881)
(out/'audit.json').write_text(json.dumps({'total':dict(totals),'videos':audit},indent=2))
print(dict(totals),flush=True)
