import cv2,json
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parents[1]/'review/tracker_comparison/hust_002'
for path in out.glob('*.jsonl'):
    frames=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()[:31]]
    if len(frames)<31:
        continue
    panels=[]
    for j,frame in enumerate(frames[::10],1):
        image=cv2.imread(str(out/f'review_{j}.jpg'))
        for row in frame['detections']:
            track=row.get('track_id')
            if track is None or row['class']!='motorcycle':
                continue
            x,y,u,v=map(round,row['xyxy'])
            color=tuple(65+(track*k)%190 for k in (37,73,113))
            cv2.rectangle(image,(x,y),(u,v),color,3)
            cv2.putText(image,str(track),(x,max(20,y)),0,.85,color,3)
        cv2.putText(image,f'{path.stem} / {j-1}s',(25,75),0,1.5,(255,255,255),4)
        panels.append(cv2.resize(image,(960,540)))
    cv2.imwrite(str(out/f'{path.stem}_sequence.jpg'),np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])]))
