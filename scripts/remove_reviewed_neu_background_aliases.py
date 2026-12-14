"""Remove appearance-validated aliases of known background objects."""
import json
from collections import Counter
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
review=root/'background_alias_review'
src=root/'botsort_by_class_60_repaired_v22'
out=root/'botsort_by_class_60_repaired_v23'
out.mkdir(exist_ok=True)
groups=json.loads((review/'appearance_audit.json').read_text())
manual=json.loads((review/'audit.json').read_text())
chosen={40,326,896}
summary={}
totals=Counter()
for path in sorted(src.glob('*.jsonl')):
    records=[]
    if path.stem=='neu_001':
        records.extend(r for r in groups.get(path.stem,[]) if r['box'].get('track_id') is None)
        for group in manual[path.stem]:
            if group['id']!='None' and int(group['id']) in chosen:
                assert group['hits']==group['track_length']
                records.extend({**r,'visual_reviewed_track':True} for r in group['rows'])
    expected={(r['frame'],r['index']):r for r in records}
    assert len(expected)==len(records)
    removed_tracks={r['box']['track_id'] for r in records if r['box'].get('track_id') is not None}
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
                assert r.get('rider_vehicle_track_id') not in removed_tracks
                evidence=expected.pop((i,j),None)
                if evidence:
                    assert r==evidence['box'] and (evidence.get('appearance_matches',0)>=2 or evidence.get('visual_reviewed_track'))
                    counts['removed']+=1
                    continue
                if track is not None:
                    assert track not in removed_tracks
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
    summary[path.stem]={**counts,'removed_track_ids':sorted(removed_tracks)}
assert (totals['frames'],totals['boxes_before'])==(26667,2179956)
assert totals['boxes_before']-totals['boxes_after']==totals['removed']
(out/'audit.json').write_text(json.dumps({'totals':dict(totals),'videos':summary},indent=2))
print(dict(totals),flush=True)

