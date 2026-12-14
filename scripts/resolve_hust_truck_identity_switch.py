"""Correct the reviewed HUST_003 SUV/truck identity switch."""
import json
from collections import Counter
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
src=root/'botsort_by_class_60_repaired_v28'
out=root/'botsort_by_class_60_repaired_v29'
out.mkdir(exist_ok=True)
review=json.loads((root/'vehicle_label_conflicts/hust_003_truck_switch_candidates.json').read_text())
counts=Counter()
changes=[]
for path in sorted(src.glob('*.jsonl')):
    labels={}
    tmp=out/path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as original,tmp.open('w',encoding='utf-8') as target:
        for i,line in enumerate(original):
            frame=json.loads(line)
            assert int(frame['canonical_frame_index'])==i
            source=frame['detections']
            updated=[]
            seen=set()
            edits={}
            if path.stem=='hust_003':
                for j,row in review.get(str(i),[]):
                    track=row['track_id']
                    if track==106 and i<1180 or (i,track)==(1525,196):
                        edits[j]=('remove_suv_duplicate',row)
                    elif (i,track) in {(530,40),(1660,196)}:
                        edits[j]=('restore_suv_observation',row)
            for j,row in enumerate(source):
                if j in edits:
                    action,evidence=edits[j]
                    assert row==evidence and row['class']=='truck'
                    changes.append({'frame':i,'original_id':row['track_id'],'action':action})
                    counts[action]+=1
                    existing=any(r.get('track_id')==8 for r in source)
                    if action=='remove_suv_duplicate':
                        assert existing
                        continue
                    assert not existing
                    row.update(track_id=8,**{'class':'car'},track_repair='reviewed_suv_occlusion')
                track=row.get('track_id')
                if track is not None:
                    assert track not in seen and labels.setdefault(track,row['class'])==row['class']
                    seen.add(track)
                updated.append(row)
            counts.update(frames=1,boxes_before=len(source),boxes_after=len(updated))
            if edits:
                frame['detections']=updated
                line=json.dumps(frame,separators=(',',':'))+'\n'
            target.write(line)
    tmp.replace(out/path.name)
assert (counts['frames'],counts['boxes_before'],counts['remove_suv_duplicate'],counts['restore_suv_observation'])==(26667,2178431,13,2)
assert counts['boxes_after']==counts['boxes_before']-13
(out/'audit.json').write_text(json.dumps({'counts':dict(counts),'changes':changes,'truck_retained_range':[1180,1217]},indent=2))
print(dict(counts),flush=True)
