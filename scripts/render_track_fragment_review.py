import json, subprocess, tempfile
from pathlib import Path
import cv2
import numpy as np
from cvat_import_full_video_prelabels import read_csv

project=Path(__file__).resolve().parents[1]
root=project/'review/tracker_all13'
out=root/'review_20_batches'
v3=root/'botsort_by_class_60_repaired_v3'
out=root/'botsort_by_class_60_repaired_v5'
v3=root/'botsort_by_class_60_repaired_v4'
audit=json.loads((out/'audit.json').read_text())
chosen=[{**r,'video':video,'previous_frame':r['last_frame'],'frame':r['first_frame']}
        for video,data in audit['videos'].items() for r in data['links']]
panels={}
for clip in read_csv(project/'data/manifest.csv'):
    video=clip['video_id']
    selected=[(j,r) for j,r in enumerate(chosen) if r['video']==video]
    if not selected:
        continue
    path=v3/'appearance_confirmed'/f'{video}.jsonl'
    if not path.exists():
        path=v3/f'{video}.jsonl'
    times=sorted({r[k] for _,r in selected for k in ('previous_frame','frame')})
    filters=['fps=10:round=up:start_time=0',"select='"+'+'.join(f'eq(n,{i})' for i in times)+"'"]
    if clip['hdr_flag'].lower()=='true':
        filters+=['zscale=t=linear:npl=100','tonemap=tonemap=hable','zscale=t=bt709:p=bt709:m=bt709:r=tv']
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(['ffmpeg','-y','-loglevel','error','-hwaccel','cuda','-i',str(project.parent/clip['source_path']),'-vf',','.join(filters),'-fps_mode','passthrough','-frames:v',str(len(times)),str(Path(d)/'%04d.jpg')],check=True)
        frames={i:cv2.imread(str(Path(d)/f'{n:04}.jpg')) for n,i in enumerate(times,1)}
        boxes={}
        with path.open() as stream:
            for i,line in enumerate(stream):
                if i in frames:
                    boxes[i]={b['track_id']:b for b in json.loads(line)['detections'] if b.get('track_id') is not None}
                if i==times[-1]:
                    break
        for j,r in selected:
            pair=[]
            for key in ('previous_frame','frame'):
                i=r[key]
                im=frames[i].copy()
                track=r['from_id'] if key=='previous_frame' else r['to_id']
                x,y,u,v=map(round,boxes[i][track]['xyxy'])
                cv2.rectangle(im,(x,y),(u,v),(0,255,255),5)
                h,w=im.shape[:2]
                pad=max(35,min(130,max(u-x,v-y)//2))
                crop=im[max(0,y-pad):min(h,v+pad),max(0,x-pad):min(w,u+pad)]
                full=cv2.resize(im,(480,270))
                detail=np.zeros_like(full)
                if crop.size:
                    ratio=min(480/crop.shape[1],270/crop.shape[0])
                    zoom=cv2.resize(crop,None,fx=ratio,fy=ratio)
                    detail[:zoom.shape[0],:zoom.shape[1]]=zoom
                cv2.putText(full,f'{j+1} {video} {i/10:.1f}s ID {track}',(8,24),0,.55,(0,255,255),2)
                pair.append(np.hstack((full,detail)))
            panels[j]=np.vstack(pair)
        print('Rendered',video,flush=True)
for j,panel in panels.items():
    cv2.imwrite(str(out/f'case_{j+1:02}.jpg'),panel)
(out/'visual_cases.json').write_text(json.dumps(chosen,indent=2))

