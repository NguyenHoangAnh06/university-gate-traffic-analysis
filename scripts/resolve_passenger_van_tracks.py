"""Apply project vehicle classes after reviewing body shape across a track."""
import json
from collections import Counter
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
source=root/'botsort_by_class_60_repaired_v17'
review=root/'near_identical_vehicle_conflicts'
out=root/'botsort_by_class_60_repaired_v18'
out.mkdir(exist_ok=True)
approved={(video,track):(old,new,count) for video,track,old,new,count in json.loads((review/'resolved_vans.json').read_text())}
conflicts=json.loads((review/'audit.json').read_text())
report={}
totals=Counter()
for path in sorted(source.glob('*.jsonl')):
    video=path.stem
    records={track:Counter() for v,track in approved if v==video}
    duplicate_specs={}
    for row in conflicts[video]['conflicts']:
        track=row['keeper']['track_id']
        if track in records:
            duplicate_specs.setdefault(row['frame'],[]).append((track,row['box']))
    tmp=out/path.with_suffix('.partial').name
    labels={}
    with path.open(encoding='utf-8') as src,tmp.open('w',encoding='utf-8') as dst:
        for i,line in enumerate(src):
            frame=json.loads(line)
            assert int(frame['canonical_frame_index'])==i
            rows=frame['detections']
            old_count=len(rows)
            changed=False
            for track,duplicate in duplicate_specs.get(i,[]):
                assert duplicate.get('track_id') is None and rows.count(duplicate)==1
                rows.remove(duplicate)
                records[track]['removed']+=1
                changed=True
            seen=set()
            for row in rows:
                track=row.get('track_id')
                if track in records:
                    old,new,_=approved[video,track]
                    assert row['class']==old
                    row['class']=new
                    row['class_repair']='passenger_van_body_visual'
                    row.pop('class_review',None)
                    records[track]['relabeled']+=1
                    changed=True
                if track is not None:
                    assert track not in seen and labels.setdefault(track,row['class'])==row['class']
                    seen.add(track)
            totals.update(frames=1,boxes_before=old_count,boxes_after=len(rows))
            dst.write(json.dumps(frame,separators=(',',':'))+'\n' if changed else line)
    for track,counts in records.items():
        assert counts['relabeled']==approved[video,track][2]
    tmp.replace(out/path.name)
    report[video]={str(t):dict(counts) for t,counts in records.items()}
assert totals['frames']==26667 and totals['boxes_before']==2180854
(out/'audit.json').write_text(json.dumps({'totals':dict(totals),'changes':report},indent=2))
print(dict(totals),report,flush=True)
