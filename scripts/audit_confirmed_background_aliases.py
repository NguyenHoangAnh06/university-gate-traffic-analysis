"""Find recurring detections overlapping visually confirmed false-positive regions."""
import json
from collections import Counter,defaultdict
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
base=root/'botsort_by_class_60_repaired_v20'
source=root/'botsort_by_class_60_repaired_v21'
out=root/'background_alias_review'
out.mkdir(exist_ok=True)
accepted=json.loads((root/'stationary_false_positive_review/accepted.json').read_text())
regions=defaultdict(set)
for video,track,_ in accepted:
    regions[video].add(track)
def overlap(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda q:(q[2]-q[0])*(q[3]-q[1])
    return inter/max(area(a)+area(b)-inter,1e-9)
results={}
for video,targets in regions.items():
    references=defaultdict(list)
    with (base/f'{video}.jsonl').open() as stream:
        for line in stream:
            for row in json.loads(line)['detections']:
                track=row.get('track_id')
                if track in targets:
                    references[track].append(row['xyxy'])
    templates=[box for samples in references.values() for box in samples[::max(1,len(samples)//8)]]
    counts=Counter()
    hits=[]
    with (source/f'{video}.jsonl').open() as stream:
        for i,line in enumerate(stream):
            for j,row in enumerate(json.loads(line)['detections']):
                track=row.get('track_id')
                if track is not None: counts[track]+=1
                if row['class'] not in ({'car','truck','bus'} if video=='neu_001' else {'person'}):
                    continue
                score=max(overlap(row['xyxy'],box) for box in templates)
                if score>=.88:
                    hits.append({'frame':i,'index':j,'iou':round(score,3),'box':row})
    groups=defaultdict(list)
    for hit in hits:
        groups[str(hit['box'].get('track_id'))].append(hit)
    results[video]=[{'id':track,'hits':len(rows),'track_length':counts[int(track)] if track!='None' else None,'rows':rows}
                    for track,rows in groups.items()]
    print(video,[(r['id'],r['hits'],r['track_length']) for r in results[video]],flush=True)
(out/'audit.json').write_text(json.dumps(results,indent=2))
