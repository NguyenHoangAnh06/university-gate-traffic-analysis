"""Apply visually reviewed identity splits and validate the full output."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
base=root/'botsort_by_class_60_repaired_v3'
review=root/'review_20_batches'
out=root/'botsort_by_class_60_repaired_v4'
out.mkdir(exist_ok=True)
cases=json.loads((review/'visual_cases.json').read_text())
confirmed={3:'Light jacket and striped helmet to dark jacket and white helmet',
           9:'Red-clad rider to rider in light clothing',
           10:'Red jacket and black backpack to dark blue clothing',
           12:'Passenger in light clothing on red scooter to rider in blue on dark scooter'}
records=[]
totals={'frames':0,'boxes':0,'assigned':0}
for path in sorted(base.glob('*.jsonl')):
    original=base/'appearance_confirmed'/path.name
    if not original.is_file():
        original=path
    with original.open(encoding='utf-8') as stream:
        frames=[json.loads(line) for line in stream]
    next_id=1+max((r['track_id'] for f in frames for r in f['detections'] if r.get('track_id') is not None),default=0)
    for number,case in enumerate(cases,1):
        if case['video']!=path.stem or number not in confirmed:
            continue
        old=case['track_id']
        first=case['frame']
        assert all(any(r.get('track_id')==old for r in frames[i]['detections']) for i in (case['previous_frame'],first))
        count=0
        for frame in frames[first:]:
            for row in frame['detections']:
                if row.get('track_id')==old:
                    row['track_id']=next_id
                    count+=1
        records.append({'case':number,**case,'new_id':next_id,'boxes_updated':count,'reason':confirmed[number]})
        next_id+=1
    classes={}
    temp=out/path.with_suffix('.partial').name
    with temp.open('w',encoding='utf-8') as stream:
        for i,frame in enumerate(frames):
            assert int(frame['canonical_frame_index'])==i
            ids=set()
            for row in frame['detections']:
                track=row.get('track_id')
                if track is not None:
                    assert track not in ids and classes.setdefault(track,row['class'])==row['class']
                    ids.add(track)
            totals['frames']+=1
            totals['boxes']+=len(frame['detections'])
            totals['assigned']+=len(ids)
            stream.write(json.dumps(frame,separators=(',',':'))+'\n')
    temp.replace(out/path.name)
    print(path.stem,len(frames),flush=True)
assert len(records)==len(confirmed)
assert totals=={'frames':26667,'boxes':2180901,'assigned':1469136}, totals
(out/'audit.json').write_text(json.dumps({**totals,'cases_visually_reviewed':len(cases),'new_splits':records,
    'cases_unresolved':[{'case':i,**r} for i,r in enumerate(cases,1) if i not in confirmed]},indent=2),encoding='utf-8')
print(totals,[(r['case'],r['boxes_updated']) for r in records],flush=True)
