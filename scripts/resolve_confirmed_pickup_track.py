"""Resolve the visually confirmed VUTM_002 pickup track and duplicate."""
import json
from collections import Counter
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
source=root/'botsort_by_class_60_repaired_v15'
out=root/'botsort_by_class_60_repaired_v16'
out.mkdir(exist_ok=True)
totals=Counter()
reclass_frames=[]
removed_frames=[]
for path in sorted(source.glob('*.jsonl')):
    tmp=out/path.with_suffix('.partial').name
    labels={}
    with path.open(encoding='utf-8') as src,tmp.open('w',encoding='utf-8') as dst:
        for i,line in enumerate(src):
            frame=json.loads(line)
            assert int(frame['canonical_frame_index'])==i
            old=frame['detections']
            seen=set()
            updated=[]
            changed=False
            current={row['track_id']:row for row in old if row.get('track_id') is not None}
            if path.stem=='vutm_002' and 514 in current:
                assert i in (2309,2310) and current[514]['class']=='truck' and current[2504]['class']=='car'
            for row in old:
                t=row.get('track_id')
                if path.stem=='vutm_002' and t==514:
                    removed_frames.append(i)
                    changed=True
                    continue
                if path.stem=='vutm_002' and t==2504:
                    assert row['class']=='car'
                    row['class']='truck'
                    row['class_repair']='pickup_cargo_bed_visual'
                    row.pop('class_review',None)
                    reclass_frames.append(i)
                    changed=True
                if t is not None:
                    assert t not in seen and labels.setdefault(t,row['class'])==row['class']
                    seen.add(t)
                updated.append(row)
            totals.update(frames=1,boxes_before=len(old),boxes_after=len(updated))
            if changed:
                frame['detections']=updated
                line=json.dumps(frame,separators=(',',':'))+'\n'
            dst.write(line)
    tmp.replace(out/path.name)
assert reclass_frames==list(range(2167,2317)) and removed_frames==[2309,2310]
assert dict(totals)=={'frames':26667,'boxes_before':2180881,'boxes_after':2180879}
result={'totals':dict(totals),'video':'vutm_002','kept_track':2504,'removed_track':514,
        'class_before':'car','class_after':'truck','relabeled_boxes':len(reclass_frames),
        'relabeled_frame_range':[reclass_frames[0],reclass_frames[-1]],'removed_frames':removed_frames}
(out/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(result,flush=True)
