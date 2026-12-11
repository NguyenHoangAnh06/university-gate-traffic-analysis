"""Remove appearance-validated aliases of known background objects."""
import json
from collections import Counter
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
review=root/'background_alias_review'
src=root/'botsort_by_class_60_repaired_v24'
out=root/'botsort_by_class_60_repaired_v25'
out.mkdir(exist_ok=True)
manual=json.loads((review/'audit.json').read_text())
approved_frames=set(json.loads((review/'neu_partial_tracks_approved.json').read_text()))
summary={}
totals=Counter()
for path in sorted(src.glob('*.jsonl')):
    records=[]
    if path.stem=='neu_001':
        for group in manual[path.stem]:
            if group['id']!='None' and group['hits']!=group['track_length']:
                records.extend({**r,'visual_reviewed_track':True} for r in group['rows'] if r['frame'] in approved_frames)
    expected=Counter((r['frame'],json.dumps(r['box'],sort_keys=True)) for r in records)
    affected_tracks={r['box']['track_id'] for r in records if r['box'].get('track_id') is not None}
    counts=Counter()
    labels={}
    tmp=out/path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as old,tmp.open('w',encoding='utf-8') as new:
        for i,line in enumerate(old):
            frame=json.loads(line)
            assert int(frame['canonical_frame_index'])==i
            updated=[]
            seen=set()
            for j,r in enumerate(frame['detections']):
                track=r.get('track_id')
                assert r.get('rider_vehicle_track_id') not in affected_tracks
                key=(i,json.dumps(r,sort_keys=True)) if path.stem=='neu_001' and i in approved_frames and r.get('track_id') in affected_tracks else None
                evidence=key is not None and expected[key]>0
                if evidence:
                    expected[key]-=1
                    if not expected[key]: del expected[key]
                    counts['removed']+=1
                    continue
                if track is not None:

                    assert track not in seen and labels.setdefault(track,r['class'])==r['class']
                    seen.add(track)
                updated.append(r)
            before=len(frame['detections'])
            counts.update(frames=1,boxes_before=before,boxes_after=len(updated))
            if len(updated)!=before:
                frame['detections']=updated
                line=json.dumps(frame,separators=(',',':'))+'\n'
            new.write(line)
    assert not expected
    tmp.replace(out/path.name)
    totals.update(counts)
    summary[path.stem]={**counts,'affected_track_ids':sorted(affected_tracks)}
assert (totals['frames'],totals['boxes_before'])==(26667,2179557)
assert totals['boxes_before']-totals['boxes_after']==totals['removed']
(out/'audit.json').write_text(json.dumps({'totals':dict(totals),'videos':summary},indent=2))
print(dict(totals),flush=True)




