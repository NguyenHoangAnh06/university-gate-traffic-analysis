"""Rank long, low-confidence stationary tracks for visual false-positive review."""
import json,math
from collections import defaultdict
from pathlib import Path
from statistics import median

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
src=root/'botsort_by_class_60_repaired_v20'
out=root/'stationary_false_positive_review'
out.mkdir(exist_ok=True)
result={}
for path in sorted(src.glob('*.jsonl')):
    tracks=defaultdict(list)
    rider_vehicles=set()
    with path.open() as stream:
        for i,line in enumerate(stream):
            for row in json.loads(line)['detections']:
                vehicle=row.get('rider_vehicle_track_id')
                if vehicle is not None:
                    rider_vehicles.add(vehicle)
                if row.get('track_id') is not None and row['class'] in {'person','motorcycle','car','truck','bus'}:
                    tracks[row['track_id']].append((i,row))
    proposals=[]
    for track,points in tracks.items():
        n=len(points)
        if n<20 or median(r['conf'] for _,r in points)>.57:
            continue
        boxes=[r['xyxy'] for _,r in points]
        centers=[((x+u)/2,(y+v)/2) for x,y,u,v in boxes]
        cx,cy=(median(p[k] for p in centers) for k in range(2))
        distance=sorted(math.hypot(x-cx,y-cy) for x,y in centers)
        scale=median(math.hypot(u-x,v-y) for x,y,u,v in boxes)
        if distance[int(n*.9)]>max(6,scale*.16) or distance[-1]>max(18,scale*.50):
            continue
        if track in rider_vehicles:
            continue
        m=points[n//2]
        proposals.append({'track':track,'class':m[1]['class'],'frames':n,'confidence':round(median(r['conf'] for _,r in points),3),
                          'samples':[{'frame':i,'box':r,'keeper':r} for i,r in [points[0],points[n//2],points[-1]]]})
    proposals.sort(key=lambda r: (-r['frames']*(1-r['confidence']),r['track']))
    result[path.stem]=proposals
    print(path.stem,len(proposals),flush=True)
(out/'audit.json').write_text(json.dumps(result,indent=2))

