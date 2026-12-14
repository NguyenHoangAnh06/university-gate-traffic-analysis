"""Remove appearance-validated aliases of known background objects."""
import json
from collections import Counter
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
review=root/'background_alias_review'
src=root/'botsort_by_class_60_repaired_v21'
out=root/'botsort_by_class_60_repaired_v22'
out.mkdir(exist_ok=True)
groups=json.loads((review/'appearance_audit.json').read_text())
approved=set(json.loads((review/'approved_videos.json').read_text()))
summary={}
totals=Counter()
for path in sorted(src.glob('*.jsonl')):
    records=groups.get(path.stem,[]) if path.stem in approved else []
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
                    assert r==evidence['box'] and evidence['appearance_matches']>=2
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
assert (totals['frames'],totals['boxes_before'])==(26667,2179965)
assert totals['boxes_before']-totals['boxes_after']==totals['removed']
(out/'audit.json').write_text(json.dumps({'totals':dict(totals),'videos':summary},indent=2))
print(dict(totals),flush=True)
