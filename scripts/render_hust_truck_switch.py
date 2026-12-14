import json,subprocess,tempfile
from pathlib import Path
import cv2,numpy as np
p=Path('CampusFlow-MOT/review/tracker_all13')
out=p/'vehicle_label_conflicts'
src=p/'botsort_by_class_60_repaired_v28'
rows={}
audit=json.loads((src/'audit.json').read_text())
extras={(r['frame'],r['track_id']) for r in audit['videos']['hust_003']['unresolved']}
with (src/'hust_003.jsonl').open() as stream:
 for i,line in enumerate(stream):
  det=json.loads(line)['detections']
  found=[(j,r) for j,r in enumerate(det) if r.get('track_id')==106 or (i,r.get('track_id')) in extras]
  if found: rows[i]=(found,next((r['xyxy'] for r in det if r.get('track_id')==8),None))
frames=sorted(rows)
expr='+'.join(f'eq(n,{i})' for i in frames)
vf=f"fps=10:round=up:start_time=0,select='{expr}',zscale=t=linear:npl=100,tonemap=tonemap=hable,zscale=t=bt709:p=bt709:m=bt709:r=tv"
with tempfile.TemporaryDirectory() as d:
 subprocess.run(['ffmpeg','-y','-loglevel','error','-hwaccel','cuda','-i','Video di quay/hust/IMG_8824.MOV','-vf',vf,'-fps_mode','passthrough','-frames:v',str(len(frames)),str(Path(d)/'%04d.jpg')],check=True)
 panels=[]
 for n,i in enumerate(frames,1):
  im=cv2.imread(str(Path(d)/f'{n:04}.jpg'))
  hits,car=rows[i]
  boxes=[r['xyxy'] for _,r in hits]
  if car: boxes.append(car)
  for j,box in enumerate(boxes):
   x,y,u,v=map(round,box)
   cv2.rectangle(im,(x,y),(u,v),(0,255,255) if j<len(hits) else (30,255,30),2)
  left=max(0,round(min(b[0] for b in boxes))-32)
  top=max(0,round(min(b[1] for b in boxes))-28)
  right=round(max(b[2] for b in boxes))+40
  bottom=round(max(b[3] for b in boxes))+32
  panel=cv2.resize(im[top:bottom,left:right],(260,165))
  title=f"{i} "+','.join(str(r['track_id']) for _,r in hits)
  cv2.putText(panel,title,(6,19),0,.52,(0,0,0),4)
  cv2.putText(panel,title,(6,19),0,.52,(255,255,255),1)
  panels.append(panel)
 for start in range(0,len(panels),20):
  page=panels[start:start+20]
  page.extend([np.zeros_like(page[0])]*(-len(page)%4))
  cv2.imwrite(str(out/f'hust_003_truck_switch_{start//20+1}.jpg'),np.vstack([np.hstack(page[j:j+4]) for j in range(0,len(page),4)]))
(out/'hust_003_truck_switch_candidates.json').write_text(json.dumps({str(i):hits for i,(hits,_) in rows.items()},indent=2))
print(len(frames),len(extras),flush=True)

