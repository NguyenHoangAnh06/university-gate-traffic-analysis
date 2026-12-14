"""Remove visually confirmed conflicting proposals without changing tracked boxes."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
review=root/'near_identical_vehicle_conflicts'
old=root/'botsort_by_class_60_repaired_v16'
new=root/'botsort_by_class_60_repaired_v17'
new.mkdir(exist_ok=True)
audit=json.loads((review/'audit.json').read_text())
approved={tuple(x) for x in json.loads((review/'accepted.json').read_text())}
removed={}
frames=boxes=assigned=0
for path in sorted(old.glob('*.jsonl')):
    by_frame={}
    for row in audit[path.stem]['conflicts']:
        key=path.stem,row['frame'],row['index']
        if key in approved:
            by_frame.setdefault(row['frame'],{})[row['index']]=row
    temp=new/path.with_suffix('.partial').name
    labels={}
    with path.open(encoding='utf-8') as src,temp.open('w',encoding='utf-8') as dst:
        for i,line in enumerate(src):
            frame=json.loads(line)
            assert int(frame['canonical_frame_index'])==i
            rows=frame['detections']
            frames+=1
            boxes+=len(rows)
            deletions=by_frame.get(i,{})
            for j,row in deletions.items():
                assert rows[j]==row['box'] and rows[j].get('track_id') is None
                assert rows[row['keeper_index']]==row['keeper']
                approved.remove((path.stem,i,j))
                removed.setdefault(path.stem,[]).append(row)
            seen=set()
            for r in rows:
                t=r.get('track_id')
                if t is not None:
                    assert t not in seen and labels.setdefault(t,r['class'])==r['class']
                    seen.add(t)
            assigned+=len(seen)
            if deletions:
                frame['detections']=[r for j,r in enumerate(rows) if j not in deletions]
                line=json.dumps(frame,separators=(',',':'))+'\n'
            dst.write(line)
    temp.replace(new/path.name)
assert not approved and (frames,boxes,assigned)==(26667,2180879,1469549)
n=sum(map(len,removed.values()))
result={'frames':frames,'boxes_before':boxes,'boxes_after':boxes-n,'assigned':assigned,'removed':removed}
(new/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print({k:v for k,v in result.items() if k!='removed'},'removed',n)

