import json,subprocess,tempfile
from pathlib import Path
import cv2,numpy as np
from cvat_import_full_video_prelabels import read_csv
p=Path(__file__).resolve().parents[1]
out=p/'review/tracker_all13/tracked_vehicle_conflicts'
audit=json.loads((out/'audit.json').read_text())
panels=[]
accepted={('hust_003',184),('neu_003',11005),('vutm_001',88951)}
for clip in read_csv(p/'data/manifest.csv'):
 name=clip['video_id']
 rows=[row for group in audit[name] if (name,group['weak_id']) not in accepted for row in (group['evidence'][0],group['evidence'][-1])]
 if not rows:
    continue
 times=sorted({r['frame'] for r in rows})
 filt=['fps=10:round=up:start_time=0',"select='"+'+'.join(f'eq(n,{i})' for i in times)+"'"]
 if clip['hdr_flag'].lower()=='true':
    filt+=['zscale=t=linear:npl=100','tonemap=tonemap=hable','zscale=t=bt709:p=bt709:m=bt709:r=tv']
 with tempfile.TemporaryDirectory() as d:
    subprocess.run(['ffmpeg','-y','-loglevel','error','-hwaccel','cuda','-i',str(p.parent/clip['source_path']),'-vf',','.join(filt),'-fps_mode','passthrough','-frames:v',str(len(times)),str(Path(d)/'%d.jpg')],check=True)
    for row in rows:
        i=row['frame']
        im=cv2.imread(str(Path(d)/f'{times.index(i)+1}.jpg'))
        x,y,u,v=map(round,row['keeper']['xyxy'])
        for key,color,thickness in [('box',(0,230,255),5),('keeper',(50,255,50),2)]:
            a,b,c,e=map(round,row[key]['xyxy'])
            cv2.rectangle(im,(a,b),(c,e),color,thickness)
        crop=im[max(0,y-48):v+48,max(0,x-48):u+48]
        panel=cv2.resize(crop,(600,350))
        title=f"{name} {i}: {row['box']['class']} vs {row['keeper']['class']}"
        cv2.putText(panel,title,(7,22),0,.53,(0,0,0),4)
        cv2.putText(panel,title,(7,22),0,.53,(255,255,255),1)
        panels.append(panel)
 print('Rendered',name,flush=True)
if len(panels)%2: panels.append(np.zeros_like(panels[0]))
cv2.imwrite(str(out/'remaining_conflicts.jpg'),np.vstack([np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)]))


