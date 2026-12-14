"""Review suspicious links in twenty nonoverlapping batches."""
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[1] / 'review/tracker_all13'
v2 = root / 'botsort_by_class_60_repaired_v2'
v3 = root / 'botsort_by_class_60_repaired_v3'
out = root / 'review_20_batches'
out.mkdir(exist_ok=True)
audit = json.loads((v2/'audit.json').read_text())
reviews = []
for video,data in audit.items():
    path = v3/f'{video}.jsonl'
    confirmed = v3/'appearance_confirmed'/path.name
    if confirmed.exists():
        path = confirmed
    links = data['review']
    ids = {r['track_id'] for r in links}
    tracks = defaultdict(dict)
    with path.open(encoding='utf-8') as stream:
        for i,line in enumerate(stream):
            for box in json.loads(line)['detections']:
                if box.get('track_id') in ids:
                    x,y,u,v = box['xyxy']
                    tracks[box['track_id']][i] = ((x+u)/2,(y+v)/2,max(1,math.hypot(u-x,v-y)))
    for row in links:
        a,b = row['previous_frame'],row['frame']
        track = tracks[row['track_id']]
        if a not in track or b not in track:
            reviews.append({**row,'video':video,'status':'already_split_or_changed'})
            continue
        start,end = track[a],track[b]
        scale=max(start[2],end[2])
        residuals=[]
        for i,sign,origin,other in [(a,-1,start,end),(b,1,end,start)]:
            steps=[]
            for offset in range(4):
                left,right=track.get(i+sign*offset),track.get(i+sign*(offset+1))
                if left and right:
                    steps.append(tuple(sign*(right[k]-left[k]) for k in range(2)))
            if len(steps)>=3:
                vx,vy=(median(step[k] for step in steps) for k in range(2))
                residuals.append(math.hypot(other[0]-origin[0]+sign*vx*(b-a),other[1]-origin[1]+sign*vy*(b-a))/scale)
        reviews.append({**row,'video':video,'status':'needs_visual_review','motion_residuals':[round(x,2) for x in residuals],
                        'priority':round(min(residuals),2) if len(residuals)==2 else round(row['relative_jump']*.5,2)})
reviews.sort(key=lambda row:row.get('priority',-1),reverse=True)
batches=[]
for n in range(20):
    rows=reviews[n*len(reviews)//20:(n+1)*len(reviews)//20]
    filename=f'round_{n+1:02}.json'
    (out/filename).write_text(json.dumps(rows,indent=2),encoding='utf-8')
    batches.append({'round':n+1,'file':filename,'links':len(rows),'needs_visual_review':sum(r['status']=='needs_visual_review' for r in rows)})
(out/'summary.json').write_text(json.dumps({'total':len(reviews),'batches':batches,'identity_edits':0},indent=2),encoding='utf-8')
print(len(reviews),sum(r['needs_visual_review'] for r in batches),len(batches),flush=True)
