import json,subprocess,tempfile
from pathlib import Path
import cv2,numpy as np
from cvat_import_full_video_prelabels import read_csv
p=Path(__file__).resolve().parents[1]
out=p/'review/tracker_all13/botsort_by_class_60_repaired_v13'
audit=json.loads((out/'audit.json').read_text())
panels=[]
for clip in read_csv(p/'data/manifest.csv'):
 name=clip['video_id']
 candidates=[row for row in audit['videos'][name]['edits'] if row['boxes']>=3]
 rows=[]
 if candidates:
    span=min(candidates,key=lambda r:r['before'])
    indices=[span['before'],(span['before']+span['after'])//2,span['after']]
    with (out/f'{name}.jsonl').open() as stream:
        for i,line in enumerate(stream):
            if i in indices:
                by_id={r.get('track_id'):r for r in json.loads(line)['detections']}
                rows.append({'frame':i,'person_box':by_id[span['person']]['xyxy'],'bike_box':by_id[span['motorcycle']]['xyxy']})
            if i==indices[-1]:
                break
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
        x,y,u,v=map(round,row['person_box'])
        for key,color,thickness in [('bike_box',(0,230,255),3),('person_box',(50,255,50),3)]:
            a,b,c,e=map(round,row[key])
            cv2.rectangle(im,(a,b),(c,e),color,thickness)
        crop=im[max(0,y-48):v+48,max(0,x-48):u+48]
        panel=cv2.resize(crop,(400,260))
        title=f"{name} frame {i}"
        cv2.putText(panel,title,(7,22),0,.53,(0,0,0),4)
        cv2.putText(panel,title,(7,22),0,.53,(255,255,255),1)
        panels.append(panel)
 print('Rendered',name,flush=True)
for j in range(0,len(panels),3):
 cv2.imwrite(str(out/f'bridge_sample_{j//3+1}.jpg'),np.hstack(panels[j:j+3]))


