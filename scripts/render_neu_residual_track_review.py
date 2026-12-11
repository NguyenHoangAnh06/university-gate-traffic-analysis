"""Render untracked NEU_001 background candidates for direct adjudication."""
import json,subprocess,tempfile
from pathlib import Path
import cv2,numpy as np
from cvat_import_full_video_prelabels import read_csv

project=Path(__file__).resolve().parents[1]
out=project/'review/tracker_all13/background_alias_review'
src=out.parent/'botsort_by_class_60_repaired_v25'
expected_ids=set(json.loads((src/'audit.json').read_text())['videos']['neu_001']['affected_track_ids'])
rows=[]
with (src/'neu_001.jsonl').open() as stream:
    for i,line in enumerate(stream):
        for j,row in enumerate(json.loads(line)['detections']):
            if row.get('track_id') in expected_ids:
                rows.append({'frame':i,'index':j,'box':row})
(out/'neu_residual_candidates.json').write_text(json.dumps(rows,indent=2))
# Keep every frame. Group duplicate boxes in the same frame into one panel.
by_frame={}
for row in rows:
    by_frame.setdefault(row['frame'],[]).append(row)
clip=next(r for r in read_csv(project/'data/manifest.csv') if r['video_id']=='neu_001')
times=sorted(by_frame)
def expression(items):
    if len(items)==1:
        return f'eq(n,{items[0]})'
    m=len(items)//2
    return '('+expression(items[:m])+'+'+expression(items[m:])+')'
with tempfile.TemporaryDirectory() as d:
    filters="fps=10:round=up:start_time=0,select='"+expression(times)+"',zscale=t=linear:npl=100,tonemap=tonemap=hable,zscale=t=bt709:p=bt709:m=bt709:r=tv,crop=390:180:0:900"
    subprocess.run(['ffmpeg','-y','-loglevel','error','-hwaccel','cuda','-i',str(project.parent/clip['source_path']),
                    '-vf',filters,'-fps_mode','passthrough','-frames:v',str(len(times)),str(Path(d)/'%04d.jpg')],check=True)
    pages=[]
    for start in range(0,len(times),48):
        panels=[]
        for n,i in enumerate(times[start:start+48],start+1):
            im=cv2.imread(str(Path(d)/f'{n:04}.jpg'))
            assert im is not None
            for r in by_frame[i]:
                x,y,u,v=map(round,r['box']['xyxy'])
                cv2.rectangle(im,(x,y-900),(u,v-900),(30,240,240),2)
            im=cv2.resize(im,(195,90))
            cv2.putText(im,str(i),(5,14),0,.43,(0,0,0),3)
            cv2.putText(im,str(i),(5,14),0,.43,(255,255,255),1)
            panels.append(im)
        panels.extend([np.zeros_like(panels[0])]*(-len(panels)%6))
        name=f'neu_residual_{start//48+1}.jpg'
        cv2.imwrite(str(out/name),np.vstack([np.hstack(panels[i:i+6]) for i in range(0,len(panels),6)]))
        pages.append({'image':name,'frames':times[start:start+48]})
(out/'neu_residual_pages.json').write_text(json.dumps(pages,indent=2))
print(len(rows),len(times),len(pages),flush=True)

