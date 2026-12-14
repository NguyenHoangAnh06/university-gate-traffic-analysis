"""Find unassigned vehicle sequences that move together across frames."""
import json, math
from collections import defaultdict
from pathlib import Path
from statistics import median
import numpy as np

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
source=root/'botsort_by_class_60_repaired_v18'
out=root/'unassigned_vehicle_tracks'
out.mkdir(exist_ok=True)
targets={'motorcycle','car','bus','truck'}
def overlaps(a,b):
    a=np.asarray(a,dtype=float).reshape(-1,4)
    b=np.asarray(b,dtype=float).reshape(-1,4)
    area=lambda q:np.prod(q[:,2:]-q[:,:2],axis=1)
    inter=np.prod(np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])),axis=2)
    return inter/np.maximum(area(a)[:,None]+area(b)[None,:]-inter,1e-9)

report={}
for path in sorted(source.glob('*.jsonl')):
    active={}
    chains=[]
    with path.open(encoding='utf-8') as stream:
        for i,line in enumerate(stream):
            all_rows=json.loads(line)['detections']
            next_active={}
            for label in targets:
                rows=[(j,r) for j,r in enumerate(all_rows) if r['class']==label and r.get('track_id') is None
                      and r['conf']>=.22 and not r.get('class_review') and r['xyxy'][3]-r['xyxy'][1]>=22]
                tracked=[r['xyxy'] for r in all_rows if r['class']==label and r.get('track_id') is not None]
                if rows and tracked:
                    keep=overlaps([r['xyxy'] for _,r in rows],tracked).max(axis=1)<.30
                    rows=[row for row,k in zip(rows,keep) if k]
                prev=active.pop(label,[])
                continued=set()
                used=set()
                if prev and rows:
                    scores=overlaps([r[-1][2]['xyxy'] for r in prev],[r['xyxy'] for _,r in rows])
                    for a,row in enumerate(scores):
                        b=int(row.argmax())
                        if scores[a,b]<.63 or int(scores[:,b].argmax())!=a:
                            continue
                        alternatives=np.delete(row,b)
                        reverse=np.delete(scores[:,b],a)
                        if (alternatives.size and alternatives.max()>row[b]-.20) or (reverse.size and reverse.max()>row[b]-.20):
                            continue
                        j,r=rows[b]
                        prev[a].append((i,j,r))
                        continued.add(a)
                        used.add(b)
                chains.extend(t for n,t in enumerate(prev) if n not in continued and len(t)>=8)
                next_active[label]=[prev[n] for n in sorted(continued)]+[[(i,j,r)] for n,(j,r) in enumerate(rows) if n not in used]
            active=next_active
    chains.extend(t for tracks in active.values() for t in tracks if len(t)>=8)
    found=[]
    for points in chains:
        box=[p[2]['xyxy'] for p in points]
        centers=np.array([((x+u)/2,(y+v)/2) for x,y,u,v in box])
        move=float(np.linalg.norm(centers[-1]-centers[0]))
        length=float(np.linalg.norm(np.diff(centers,axis=0),axis=1).sum())
        if move<max(23,median(q[3]-q[1] for q in box)*.4) or move<length*.8 or median(p[2]['conf'] for p in points)<.28:
            continue
        b=points[len(points)//2]
        found.append({'class':b[2]['class'],'frame':b[0],'box':b[2],'move':round(move,1),
            'observations':[{'frame':i,'index':j,'box':r} for i,j,r in points]})
    report[path.stem]=sorted(found,key=lambda r:(-len(r['observations']),-r['move']))
    print(path.stem,len(found),sum(len(r['observations']) for r in found),flush=True)
(out/'audit.json').write_text(json.dumps(report,indent=2))
