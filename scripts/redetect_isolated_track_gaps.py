"""Redetect isolated missing observations on source pixels."""
import json, subprocess, tempfile
from collections import defaultdict
from pathlib import Path
import cv2
from ultralytics import YOLO
from cvat_import_full_video_prelabels import read_csv

project=Path(__file__).resolve().parents[1]
root=project/'review/tracker_all13'
audit=json.loads((root/'botsort_by_class_60_repaired_v8/audit.json').read_text())['videos']
out=root/'gap_redetection_review'
out.mkdir(exist_ok=True)
model=YOLO(str(project.parent/'yolo26x.pt'))
classes={'person':0,'bicycle':1,'car':2,'motorcycle':3,'bus':5,'truck':7}
def overlap(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda q:(q[2]-q[0])*(q[3]-q[1])
    return inter/max(area(a)+area(b)-inter,1e-9)
result={}
for clip in read_csv(project/'data/manifest.csv'):
    name=clip['video_id']
    groups=defaultdict(list)
    for row in audit[name]['additions']:
        groups[row['frame']].append(row)
    if not groups:
        continue
    frames=sorted(groups)
    filters=['fps=10:round=up:start_time=0',"select='"+'+'.join(f'eq(n,{i})' for i in frames)+"'"]
    if clip['hdr_flag'].lower()=='true':
        filters+=['zscale=t=linear:npl=100','tonemap=tonemap=hable','zscale=t=bt709:p=bt709:m=bt709:r=tv']
    rows=[]
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(['ffmpeg','-y','-loglevel','error','-hwaccel','cuda','-i',str(project.parent/clip['source_path']),
                        '-vf',','.join(filters),'-fps_mode','passthrough','-frames:v',str(len(frames)),str(Path(d)/'%04d.jpg')],check=True)
        for n,i in enumerate(frames,1):
            image=cv2.imread(str(Path(d)/f'{n:04}.jpg'))
            h,w=image.shape[:2]
            for target in groups[i]:
                box=target['xyxy']
                x,y,u,v=box
                pad=max(110,int(max(u-x,v-y)*1.6))
                x0,y0=max(0,int(x)-pad),max(0,int(y)-pad)
                crop=image[y0:min(h,int(v)+pad),x0:min(w,int(u)+pad)]
                pred=model.predict(crop,imgsz=960,conf=.22,classes=list(classes.values()),device=0,quantize=16,verbose=False)[0].boxes
                detections=[]
                for coords,conf,c in zip(pred.xyxy.tolist(),pred.conf.tolist(),pred.cls.tolist()):
                    xyxy=[round(z+(x0 if k%2==0 else y0),1) for k,z in enumerate(coords)]
                    detections.append((overlap(xyxy,box),int(c),conf,xyxy))
                wanted=classes[target['class']]
                same=sorted((r for r in detections if r[1]==wanted),reverse=True)
                other=max((r[0] for r in detections if r[1]!=wanted),default=0)
                match=same[0] if same else None
                ok=bool(match and match[0]>=.50 and match[2]>=.36 and other<match[0]-.15 and (len(same)==1 or match[0]-same[1][0]>=.15))
                record={'frame':i,'track_id':target['track_id'],'class':target['class'],'prediction':box,
                        'other_class_iou':round(other,3),'candidate':match,'eligible':ok}
                rows.append(record)
                if ok:
                    visual=crop.copy()
                    for coords,color in ((box,(0,255,255)),(match[3],(50,255,50))):
                        a,b,c,e=map(round,coords)
                        cv2.rectangle(visual,(a-x0,b-y0),(c-x0,e-y0),color,3)
                    cv2.imwrite(str(out/f'{name}_{i}_{target["track_id"]}.jpg'),visual)
    result[name]=rows
    (out/'audit.json').write_text(json.dumps(result,indent=2))
    print(name,len(rows),sum(r['eligible'] for r in rows),flush=True)
print('TOTAL',sum(map(len,result.values())),sum(r['eligible'] for rows in result.values() for r in rows),flush=True)
