"""Consolidate visually confirmed SUV fragments and duplicate vehicle boxes."""
import json
from collections import Counter
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
source=root/'botsort_by_class_60_repaired_v27'
out=root/'botsort_by_class_60_repaired_v28'
out.mkdir(exist_ok=True)
spec=json.loads((root/'vehicle_label_conflicts/suv_confirmed_ids.json').read_text())
def overlap(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda q:(q[2]-q[0])*(q[3]-q[1])
    return inter/max(area(a)+area(b)-inter,1e-9)
totals=Counter()
report={}
for path in sorted(source.glob('*.jsonl')):
    data=spec.get(path.stem,{})
    joined=set(data.get('car_ids',[]))
    duplicates=set(data.get('truck_ids',[]))
    primary=min(joined) if joined else None
    tmp=out/path.with_suffix('.partial').name
    counts=Counter()
    labels={}
    unresolved=[]
    with path.open(encoding='utf-8') as src,tmp.open('w',encoding='utf-8') as dst:
        for i,line in enumerate(src):
            f=json.loads(line)
            assert int(f['canonical_frame_index'])==i
            before=f['detections']
            car=[r for r in before if r.get('track_id') in joined]
            assert len(car)<=1
            keep=car[0] if car else None
            after=[]
            changed=False
            for r in before:
                track=r.get('track_id')
                if track in duplicates:
                    assert r['class']=='truck'
                    if keep and overlap(r['xyxy'],keep['xyxy'])>=.80:
                        counts['truck_duplicates_removed']+=1
                        changed=True
                        continue
                    unresolved.append({'frame':i,'track_id':track,'xyxy':r['xyxy']})
                if track in joined and track!=primary:
                    assert r['class']=='car'
                    r['track_id']=primary
                    r['track_repair']='visually_confirmed_parked_suv'
                    counts['car_ids_consolidated']+=1
                    changed=True
                after.append(r)
            seen=set()
            for r in after:
                track=r.get('track_id')
                if track is not None:
                    assert track not in seen and labels.setdefault(track,r['class'])==r['class']
                    seen.add(track)
            counts.update(frames=1,boxes_before=len(before),boxes_after=len(after))
            if changed:
                f['detections']=after
                line=json.dumps(f,separators=(',',':'))+'\n'
            dst.write(line)
    tmp.replace(out/path.name)
    totals.update(counts)
    report[path.stem]={'counts':dict(counts),'spec':data,'unresolved':unresolved}
assert (totals['frames'],totals['boxes_before'])==(26667,2178847)
assert totals['boxes_before']-totals['boxes_after']==totals['truck_duplicates_removed']
(out/'audit.json').write_text(json.dumps({'totals':dict(totals),'videos':report},indent=2))
print(dict(totals),flush=True)
