"""Remove stationary false-positive tracks confirmed in source imagery."""
import json
from collections import Counter
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
review=root/'stationary_false_positive_review'
source=root/'botsort_by_class_60_repaired_v20'
out=root/'botsort_by_class_60_repaired_v21'
out.mkdir(exist_ok=True)
audit=json.loads((review/'audit.json').read_text())
approved={(v,t):reason for v,t,reason in json.loads((review/'accepted.json').read_text())}
total=Counter()
changes=[]
for path in sorted(source.glob('*.jsonl')):
    chosen={r['track']:r for r in audit[path.stem] if (path.stem,r['track']) in approved}
    counts=Counter()
    temp=out/path.with_suffix('.partial').name
    classes={}
    with path.open(encoding='utf-8') as src,temp.open('w',encoding='utf-8') as dst:
        for i,line in enumerate(src):
            frame=json.loads(line)
            assert int(frame['canonical_frame_index'])==i
            rows=frame['detections']
            updated=[]
            seen=set()
            for r in rows:
                t=r.get('track_id')
                assert r.get('rider_vehicle_track_id') not in chosen
                if t in chosen:
                    assert r['class']==chosen[t]['class']
                    counts[t]+=1
                    continue
                if t is not None:
                    assert t not in seen and classes.setdefault(t,r['class'])==r['class']
                    seen.add(t)
                updated.append(r)
            total.update(frames=1,before=len(rows),after=len(updated))
            if len(updated)!=len(rows):
                frame['detections']=updated
                line=json.dumps(frame,separators=(',',':'))+'\n'
            dst.write(line)
    for t,r in chosen.items():
        assert counts[t]==r['frames']
        changes.append({'video':path.stem,'track_id':t,'class':r['class'],'removed_boxes':counts[t],
                        'reason':approved.pop((path.stem,t))})
    temp.replace(out/path.name)
assert not approved and (total['frames'],total['before'])==(26667,2180744)
assert total['before']-total['after']==sum(r['removed_boxes'] for r in changes)
(out/'audit.json').write_text(json.dumps({'totals':dict(total),'changes':changes},indent=2))
print(dict(total),changes,flush=True)
