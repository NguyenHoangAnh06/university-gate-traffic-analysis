"""Render complete candidate tracks and leftover aliases near confirmed backgrounds."""
import json,subprocess,tempfile
from collections import defaultdict
from pathlib import Path
import cv2,numpy as np
from cvat_import_full_video_prelabels import read_csv

project=Path(__file__).resolve().parents[1]
root=project/'review/tracker_all13'
out=root/'background_alias_review'
source=root/'botsort_by_class_60_repaired_v26'
prior=json.loads((out/'audit.json').read_text())
decisions={}
for clip in read_csv(project/'data/manifest.csv'):
    name=clip['video_id']
    if name not in {'huce_003','hust_002'}:
        continue
    old_untracked=defaultdict(list)
    for group in prior[name]:
        if group['id']=='None':
            for r in group['rows']:
                old_untracked[r['frame']].append(r['box'])
    rows=defaultdict(list)
    with (source/f'{name}.jsonl').open(encoding='utf-8') as stream:
        for i,line in enumerate(stream):
            for j,r in enumerate(json.loads(line)['detections']):
                if (name=='huce_003' and r.get('track_id')==27846) or (
                    r.get('track_id') is None and r in old_untracked.get(i,[])
                ):
                    rows[i].append({'frame':i,'index':j,'box':r})
    times=sorted(rows)
    print(name,len(times),sum(map(len,rows.values())),flush=True)
    filters=['fps=10:round=up:start_time=0',"select='"+'+'.join(f'eq(n,{i})' for i in times)+"'"]
    if clip['hdr_flag'].lower()=='true':
        filters+=['zscale=t=linear:npl=100','tonemap=tonemap=hable','zscale=t=bt709:p=bt709:m=bt709:r=tv']
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(['ffmpeg','-y','-loglevel','error','-hwaccel','cuda','-i',str(project.parent/clip['source_path']),
                        '-vf',','.join(filters),'-fps_mode','passthrough','-frames:v',str(len(times)),str(Path(d)/'%04d.jpg')],check=True)
        for start in range(0,len(times),30):
            images=[]
            for n,i in enumerate(times[start:start+30],start+1):
                im=cv2.imread(str(Path(d)/f'{n:04}.jpg'))
                boxes=[r['box']['xyxy'] for r in rows[i]]
                left=max(0,round(min(r[0] for r in boxes))-40)
                top=max(0,round(min(r[1] for r in boxes))-40)
                right=round(max(r[2] for r in boxes))+40
                bottom=round(max(r[3] for r in boxes))+40
                for x,y,u,v in boxes:
                    cv2.rectangle(im,(round(x),round(y)),(round(u),round(v)),(0,255,255),2)
                panel=cv2.resize(im[top:bottom,left:right],(188,130))
                cv2.putText(panel,str(i),(6,17),0,.56,(0,0,0),3)
                cv2.putText(panel,str(i),(6,17),0,.56,(255,255,255),1)
                images.append(panel)
            images.extend([np.zeros_like(images[0])]*(-len(images)%6))
            cv2.imwrite(str(out/f'{name}_remaining_{start//30+1}.jpg'),np.vstack([np.hstack(images[i:i+6]) for i in range(0,len(images),6)]))
    decisions[name]=[r for i in times for r in rows[i]]
(out/'remaining_candidates.json').write_text(json.dumps(decisions,indent=2))
