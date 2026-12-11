"""Attach rider proposals to the exact frames supported by pair motion."""
import json
from collections import Counter, defaultdict
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
review=root/'untracked_motorcycle_rider_review'
audit=json.loads((review/'audit.json').read_text())
accepted={tuple(row) for row in json.loads((review/'accepted.json').read_text())}
src=root/'botsort_by_class_60_repaired_v14'
out=root/'botsort_by_class_60_repaired_v12'
out.mkdir(exist_ok=True)
totals=Counter()
report={}
for path in sorted(src.glob('*.jsonl')):
    pairs=defaultdict(dict)
    for r in audit[path.stem]:
        for i in range(r['start'],r['end']+1):
            if (path.stem,r['frame']) not in accepted:
                continue
            assert r['person'] not in pairs[i]
            pairs[i][r['person']]=r['motorcycle']
    temp=out/path.with_suffix('.partial').name
    counts=Counter()
    with path.open(encoding='utf-8') as old,temp.open('w',encoding='utf-8') as new:
        for i,line in enumerate(old):
            f=json.loads(line)
            rows=f['detections']
            assert int(f['canonical_frame_index'])==i
            ids={r['track_id']:r for r in rows if r.get('track_id') is not None}
            assert len(ids)==sum(r.get('track_id') is not None for r in rows)
            matches=pairs.get(i,{})
            for person,bike in matches.items():
                assert ids[person]['class']=='person' and ids[person]['role_review']=='pedestrian_or_rider' and bike is None
                ids[person]['role_review']='rider_candidate'
                ids[person]['rider_vehicle_track_id']=None
                ids[person]['rider_role_evidence']='untracked_motorcycle_motion'
                ids[person]['pedestrian_count_eligible']=False
            counts.update(frames=1,boxes=len(rows),rider_boxes=len(matches))
            if matches:
                line=json.dumps(f,separators=(',',':'))+'\n'
            new.write(line)
    assert counts['rider_boxes']==sum(map(len,pairs.values()))
    temp.replace(out/path.name)
    report[path.stem]={**counts,'rider_segments':sum((path.stem,r['frame']) in accepted for r in audit[path.stem])}
    totals.update(report[path.stem])
    print(path.stem,dict(counts),flush=True)
assert len(report)==13 and (totals['frames'],totals['boxes'])==(26667,2180881)
(out/'audit.json').write_text(json.dumps({'total':dict(totals),'videos':report,'status':'automatic_role_proposals'},indent=2))
print(dict(totals),flush=True)

