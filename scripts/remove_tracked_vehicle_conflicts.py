"""Remove redundant vehicle tracks confirmed in source frames."""
import json
from collections import Counter
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
review=root/'tracked_vehicle_conflicts'
old=root/'botsort_by_class_60_repaired_v9'
new=root/'botsort_by_class_60_repaired_v10'
new.mkdir(exist_ok=True)
audit=json.loads((review/'audit.json').read_text())
approved={tuple(row) for row in json.loads((review/'accepted.json').read_text())}
removed={}
totals=Counter()
for path in sorted(old.glob('*.jsonl')):
    selected={r['weak_id']:r for r in audit[path.stem] if (path.stem,r['weak_id']) in approved}
    expected={(e['frame'],key):e for key,group in selected.items() for e in group['evidence']}
    counts=Counter()
    labels={}
    tmp=new/path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as src,tmp.open('w',encoding='utf-8') as dst:
        for i,line in enumerate(src):
            frame=json.loads(line)
            assert int(frame['canonical_frame_index'])==i
            rows=frame['detections']
            original={r['track_id']:r for r in rows if r.get('track_id') is not None}
            assert len(original)==sum(r.get('track_id') is not None for r in rows)
            updated=[]
            for r in rows:
                track=r.get('track_id')
                if track in selected:
                    e=expected.pop((i,track))
                    assert r==e['box'] and original[e['keeper']['track_id']]==e['keeper']
                    assert e['keeper']['track_id'] not in selected
                    counts[track]+=1
                    continue
                if track is not None:
                    assert labels.setdefault(track,r['class'])==r['class']
                updated.append(r)
            if len(rows)!=len(updated):
                frame['detections']=updated
                line=json.dumps(frame,separators=(',',':'))+'\n'
            totals.update(frames=1,boxes_before=len(rows),boxes_after=len(updated))
            dst.write(line)
    assert not expected
    tmp.replace(new/path.name)
    removed[path.stem]=[{'weak_id':i,'keeper_id':selected[i]['keeper_id'],'boxes':n} for i,n in counts.items()]
    approved.difference_update((path.stem,i) for i in counts)
assert not approved and (totals['frames'],totals['boxes_before'])==(26667,2180893)
(new/'audit.json').write_text(json.dumps({'counts':dict(totals),'removed':removed},indent=2))
print(dict(totals),removed,flush=True)
