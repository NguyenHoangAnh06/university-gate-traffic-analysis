"""Apply reviewed outcomes from the unassigned vehicle chain audit."""
import json
from collections import Counter
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
source=root/'botsort_by_class_60_repaired_v18'
out=root/'botsort_by_class_60_repaired_v19'
out.mkdir(exist_ok=True)
audit=json.loads((root/'unassigned_vehicle_tracks/audit.json').read_text())
decisions={('neu_003',428):'remove_printed_sign',('vutm_002',1082):'recover_vehicle_id'}
total=Counter()
changes=[]
for path in sorted(source.glob('*.jsonl')):
    video=path.stem
    chosen={}
    for entry in audit[video]:
        action=decisions.get((video,entry['frame']))
        if action:
            for obs in entry['observations']:
                chosen[obs['frame'],obs['index']]=action,obs['box']
    new_id=None
    if any(action=='recover_vehicle_id' for action,_ in chosen.values()):
        with path.open(encoding='utf-8') as s:
            new_id=1+max(r['track_id'] for line in s for r in json.loads(line)['detections'] if r.get('track_id') is not None)
    counts=Counter()
    labels={}
    temp=out/path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as src,temp.open('w',encoding='utf-8') as dst:
        for i,line in enumerate(src):
            frame=json.loads(line)
            assert int(frame['canonical_frame_index'])==i
            old=frame['detections']
            rows=[]
            changed=False
            used=set()
            for j,r in enumerate(old):
                change=chosen.pop((i,j),None)
                if change:
                    action,expected=change
                    assert r==expected and r.get('track_id') is None and r['class']=='motorcycle'
                    counts[action]+=1
                    changed=True
                    if action=='remove_printed_sign':
                        continue
                    assert new_id is not None
                    r.update(track_id=new_id,track_repair='visual_unassigned_motion_chain')
                t=r.get('track_id')
                if t is not None:
                    assert t not in used and labels.setdefault(t,r['class'])==r['class']
                    used.add(t)
                rows.append(r)
            if changed:
                frame['detections']=rows
                line=json.dumps(frame,separators=(',',':'))+'\n'
            counts.update(frames=1,boxes_before=len(old),boxes_after=len(rows))
            dst.write(line)
    assert not chosen
    temp.replace(out/path.name)
    total.update(counts)
    if counts['remove_printed_sign'] or counts['recover_vehicle_id']:
        changes.append({'video':video,'new_id':new_id,**counts})
assert total['frames']==26667 and total['boxes_before']==2180848
assert total['remove_printed_sign']==11 and total['recover_vehicle_id']==15
(out/'audit.json').write_text(json.dumps({'total':dict(total),'changes':changes},indent=2))
print(dict(total),changes,flush=True)
