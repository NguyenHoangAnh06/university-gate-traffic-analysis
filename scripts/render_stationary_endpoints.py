import json,subprocess,tempfile
from pathlib import Path
import cv2,numpy as np
from cvat_import_full_video_prelabels import read_csv
p=Path(__file__).resolve().parents[1]
out=p/'review/tracker_all13/stationary_false_positive_review'
audit=json.loads((out/'audit.json').read_text())
panels=[cv2.imread(str(f)) for f in sorted(out.glob('endpoint_*.jpg'))]
for clip in read_csv(p/'data/manifest.csv'):
 name=clip['video_id']
 if name in {'hust_001','hust_002'}: continue
 rows=[]
 selected={'hust_001':{33444},'hust_002':{23202},'hust_003':{53478,196},'neu_001':{154,1718,592}}
 for group in audit[name]:
    if group['track'] in selected.get(name,set()):
        for row in (group['samples'][0],group['samples'][-1]):
            rows.append({**row,'track':group['track']})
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
        panel=np.hstack([cv2.resize(im,(400,260)),cv2.resize(crop,(400,260))])
        title=f"{name} {i}: ID {row['track']} {row['box']['class']}"
        cv2.putText(panel,title,(7,22),0,.53,(0,0,0),4)
        cv2.putText(panel,title,(7,22),0,.53,(255,255,255),1)
        panels.append(panel)
 for j,panel in enumerate(panels):
    cv2.imwrite(str(out/f'endpoint_{j+1:02}.jpg'),panel)
 print('Rendered',name,flush=True)
for j in range(0,len(panels),8):
 subset=panels[j:j+8]
 if len(subset)%2: subset.append(np.zeros_like(subset[0]))
 cv2.imwrite(str(out/f'endpoints_{j//8+1}.jpg'),np.vstack([np.hstack(subset[i:i+2]) for i in range(0,len(subset),2)]))





