"""Find conflicting untracked vehicle labels on persistent tracked vehicles."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--version',type=int,default=16)
args=parser.parse_args()
source=root/f'botsort_by_class_60_repaired_v{args.version}'
out=root/('near_identical_vehicle_conflicts' if args.version==16 else f'near_identical_vehicle_conflicts_v{args.version}')
out.mkdir(exist_ok=True)
vehicles={'car','truck','bus'}
def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda x:(x[2]-x[0])*(x[3]-x[1])
    return inter/max(area(a)+area(b)-inter,1e-9)
report={}
for path in sorted(source.glob('*.jsonl')):
    with path.open(encoding='utf-8') as stream:
        frames=[json.loads(line)['detections'] for line in stream]
    support=defaultdict(set)
    for i,rows in enumerate(frames):
        for r in rows:
            if r['class'] in vehicles and r.get('track_id') is not None and r['conf']>=.65:
                support[r['track_id']].add(i)
    conflicts=[]
    invalid=[]
    for i,rows in enumerate(frames):
        tracked=[(j,r) for j,r in enumerate(rows) if r['class'] in vehicles and r.get('track_id') in support and i in support[r['track_id']]]
        for j,r in enumerate(rows):
            x,y,u,v=r['xyxy']
            if u<=x or v<=y:
                invalid.append({'frame':i,'index':j,'box':r})
            if r['class'] not in vehicles or r.get('track_id') is not None or r['conf']>.48:
                continue
            choices=[(iou(r['xyxy'],q['xyxy']),k,q) for k,q in tracked]
            matches=[(s,k,q) for s,k,q in choices if s>=.50]
            if len(matches)!=1:
                continue
            s,k,q=matches[0]
            if s<.96 or r['class']==q['class'] or q['conf']-r['conf']<.20 or not all(i+d in support[q['track_id']] for d in (-2,-1,1,2)):
                continue
            conflicts.append({'frame':i,'index':j,'keeper_index':k,'iou':round(s,3),'box':r,'keeper':q})
    report[path.stem]={'detected':len(conflicts),'conflicts':conflicts,'invalid':invalid}
    print(path.stem,len(conflicts),len(invalid),flush=True)
(out/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('TOTAL',sum(r['detected'] for r in report.values()),sum(len(r['invalid']) for r in report.values()),flush=True)

