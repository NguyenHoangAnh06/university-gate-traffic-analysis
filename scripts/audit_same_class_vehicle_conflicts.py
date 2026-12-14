"""Find short tracks duplicating a stronger vehicle track across their lifetime."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--version',type=int,default=10)
args=parser.parse_args()
src=root/f'botsort_by_class_60_repaired_v{args.version}'
out=root/('same_class_vehicle_conflicts' if args.version==10 else f'same_class_vehicle_conflicts_v{args.version}')
out.mkdir(exist_ok=True)
categories={'car','bus','truck','motorcycle','bicycle'}
def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda p:(p[2]-p[0])*(p[3]-p[1])
    return inter/max(area(a)+area(b)-inter,1e-9)

report={}
for path in sorted(src.glob('*.jsonl')):
    frames=[]
    tracks=defaultdict(list)
    with path.open(encoding='utf-8') as stream:
        for i,line in enumerate(stream):
            rows=[r for r in json.loads(line)['detections'] if r['class'] in categories and r.get('track_id') is not None]
            frames.append(rows)
            for r in rows:
                tracks[r['track_id']].append((i,r))
    found=[]
    for weaker,points in tracks.items():
        if not 2<=len(points)<=12:
            continue
        keeper=None
        evidence=[]
        for i,row in points:
            matches=[]
            for other in frames[i]:
                if other['class']!=row['class'] or other['track_id']==weaker or other['conf']<max(.60,row['conf']+.18):
                    continue
                if (other['class'] in {'motorcycle','bicycle'}) != (row['class'] in {'motorcycle','bicycle'}):
                    continue
                candidate=other['track_id']
                if len(tracks[candidate])<max(8,len(points)*2):
                    continue
                score=iou(row['xyxy'],other['xyxy'])
                if score>=.84:
                    matches.append((score,other))
            if len(matches)!=1:
                break
            score,other=matches[0]
            if keeper is not None and other['track_id']!=keeper:
                break
            keeper=other['track_id']
            evidence.append({'frame':i,'iou':round(score,3),'box':row,'keeper':other})
        if len(evidence)==len(points):
            found.append({'weak_id':weaker,'keeper_id':keeper,'evidence':evidence})
    report[path.stem]=found
    print(path.stem,len(found),sum(len(r['evidence']) for r in found),flush=True)
(out/'audit.json').write_text(json.dumps(report,indent=2))

