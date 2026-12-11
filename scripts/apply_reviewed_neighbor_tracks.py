"""Remove the continued sign false positive and attach a reviewed vehicle fragment."""
from collections import Counter
from pathlib import Path
import json

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
src=root/'botsort_by_class_60_repaired_v19'
out=root/'botsort_by_class_60_repaired_v20'
out.mkdir(exist_ok=True)
audit=json.loads((root/'unassigned_vehicle_tracks/audit.json').read_text())
fragment=next(row for row in audit['vutm_002'] if row['frame']==931)['observations']
attach={row['frame']:row for row in fragment}
totals=Counter()
for p in sorted(src.glob('*.jsonl')):
    temp=out/p.with_suffix('.partial').name
    labels={}
    with p.open(encoding='utf-8') as old,temp.open('w',encoding='utf-8') as new:
        for i,line in enumerate(old):
            f=json.loads(line)
            assert int(f['canonical_frame_index'])==i
            rows=f['detections']
            before=len(rows)
            changed=False
            if p.stem=='neu_003' and 437<=i<=529:
                matches=[r for r in rows if r.get('track_id')==17779]
                assert len(matches)==1 and matches[0]['class']=='motorcycle'
                assert not any(r.get('rider_vehicle_track_id')==17779 for r in rows)
                rows.remove(matches[0])
                totals['removed_false_positive']+=1
                changed=True
            if p.stem=='vutm_002' and i in attach:
                e=attach[i]
                row=rows[e['index']]
                assert row==e['box'] and row.get('track_id') is None
                row.update(track_id=29215,track_repair='visual_fragment_to_existing_id')
                totals['assigned_existing_id']+=1
                changed=True
            seen=set()
            for row in rows:
                track=row.get('track_id')
                if track is not None:
                    assert track not in seen and labels.setdefault(track,row['class'])==row['class']
                    seen.add(track)
            totals.update(frames=1,boxes_before=before,boxes_after=len(rows))
            new.write(json.dumps(f,separators=(',',':'))+'\n' if changed else line)
    temp.replace(out/p.name)
assert (totals['frames'],totals['boxes_before'],totals['removed_false_positive'],totals['assigned_existing_id'])==(26667,2180837,93,14)
(out/'audit.json').write_text(json.dumps({'total':dict(totals),'changes':[
    {'video':'neu_003','remove_id':17779,'range':[437,529]},
    {'video':'vutm_002','extend_id':29215,'range':[924,937]}]},indent=2))
print(dict(totals),flush=True)
