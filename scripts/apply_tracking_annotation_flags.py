"""Apply annotation scope and geometry flags to the v10 tracking proposals."""
import csv
import json
from collections import Counter
from pathlib import Path

project=Path(__file__).resolve().parents[1]
root=project/'review/tracker_all13'
source=root/'botsort_by_class_60_repaired_v10'
out=root/'botsort_by_class_60_repaired_v11'
out.mkdir(exist_ok=True)
with (project/'data/manifest.csv').open(encoding='utf-8-sig') as stream:
    manifest={r['video_id']:r for r in csv.DictReader(stream)}
removed=json.loads((source/'audit.json').read_text())['removed']
prior=json.loads((root/'tracked_vehicle_conflicts/audit.json').read_text())
report={}
for path in sorted(source.glob('*.jsonl')):
    name=path.stem
    w,h=(int(manifest[name][k]) for k in ('width','height'))
    excluded={r['weak_id'] for r in removed[name]}
    ambiguous=set()
    for group in prior[name]:
        if group['weak_id'] in excluded:
            continue
        for e in group['evidence']:
            ambiguous.update((e['frame'],e[k]['track_id']) for k in ('box','keeper'))
    counts=Counter()
    classes={}
    tmp=out/path.with_suffix('.partial').name
    with path.open(encoding='utf-8') as src,tmp.open('w',encoding='utf-8') as dst:
        for i,line in enumerate(src):
            f=json.loads(line)
            assert int(f['canonical_frame_index'])==i
            counts['frames']+=1
            seen=set()
            for r in f['detections']:
                counts['boxes']+=1
                t=r.get('track_id')
                if t is not None:
                    assert t not in seen and classes.setdefault(t,r['class'])==r['class']
                    seen.add(t)
                x,y,u,v=r['xyxy']
                assert 0<=x<u<=w and 0<=y<v<=h,(name,i,r)
                if x==0 or y==0 or u==w or v==h:
                    r['truncated_candidate']=True
                    counts['border_candidates']+=1
                if r['class']=='bicycle':
                    r['annotation_scope']='out_of_scope_candidate'
                    counts['bicycle_out_of_scope_candidates']+=1
                if r['class']=='person':
                    r['role_review']='pedestrian_or_rider'
                    counts['person_role_candidates']+=1
                if (i,t) in ambiguous:
                    r['class_review']='conflicting_vehicle_classes'
                    counts['class_conflict_boxes']+=1
            dst.write(json.dumps(f,separators=(',',':'))+'\n')
    tmp.replace(out/path.name)
    report[name]=dict(counts)
    print(name,counts['border_candidates'],counts['bicycle_out_of_scope_candidates'],counts['class_conflict_boxes'],flush=True)
total=Counter()
for value in report.values():
    total.update(value)
assert (total['frames'],total['boxes'])==(26667,2180881)
(out/'audit.json').write_text(json.dumps({'total':dict(total),'videos':report},indent=2))
print(dict(total),flush=True)
