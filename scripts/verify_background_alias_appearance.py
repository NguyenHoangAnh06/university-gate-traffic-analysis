"""Compare recurring region detections with confirmed background image crops."""
import json,os,subprocess,tempfile
from pathlib import Path
import cv2,numpy as np
from cvat_import_full_video_prelabels import read_csv

project=Path(__file__).resolve().parents[1]
root=project/'review/tracker_all13'
out=root/'background_alias_review'
audit=json.loads((out/'audit.json').read_text())
ref_audit=json.loads((root/'stationary_false_positive_review/audit.json').read_text())
accepted=json.loads((root/'stationary_false_positive_review/accepted.json').read_text())
def feature(im,box):
    x,y,u,v=map(round,box)
    patch=im[max(0,y):v,max(0,x):u]
    return cv2.resize(patch,(48,48),interpolation=cv2.INTER_AREA).astype(np.float32)/255
def similarity(a,b):
    ag=a.mean(axis=2)
    bg=b.mean(axis=2)
    x=ag-ag.mean()
    y=bg-bg.mean()
    correlation=float((x*y).sum()/max(1e-6,np.linalg.norm(x)*np.linalg.norm(y)))
    return correlation,float(np.abs(a-b).mean())

only=os.environ.get('BACKGROUND_VIDEO')
result=json.loads((out/'appearance_audit.json').read_text()) if only else {}
for clip in read_csv(project/'data/manifest.csv'):
    v=clip['video_id']
    if v not in audit or (only and v!=only):
        continue
    groups=[g for g in audit[v] if g['id']=='None' or g['hits']==g['track_length']]
    refs=[s for name,t,_ in accepted if name==v for r in ref_audit[v] if r['track']==t for s in r['samples']]
    times=sorted({r['frame'] for g in groups for r in g['rows']}|{r['frame'] for r in refs})
    def expression(items):
        if len(items)==1:
            return f'eq(n,{items[0]})'
        mid=len(items)//2
        return '('+expression(items[:mid])+'+'+expression(items[mid:])+')'
    filters=['fps=10:round=up:start_time=0',"select='"+expression(times)+"'"]
    if clip['hdr_flag'].lower()=='true':
        filters+=['zscale=t=linear:npl=100','tonemap=tonemap=hable','zscale=t=bt709:p=bt709:m=bt709:r=tv']
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(['ffmpeg','-y','-loglevel','error','-hwaccel','cuda','-i',str(project.parent/clip['source_path']),
                        '-vf',','.join(filters),'-fps_mode','passthrough','-frames:v',str(len(times)),str(Path(d)/'%04d.jpg')],check=True)
        files={i:Path(d)/f'{j:04}.jpg' for j,i in enumerate(times,1)}
        def read(i):
            image=cv2.imread(str(files[i]))
            if image is None:
                raise ValueError(f'Missing {v}:{i}')
            return image
        fixed_patch=(132,996,262,1074) if v=='neu_001' else None
        def contains(box):
            return not fixed_patch or (box[0]<=fixed_patch[0] and box[2]>=fixed_patch[2] and box[3]>=fixed_patch[3])
        reference=[feature(read(r['frame']),fixed_patch or r['box']['xyxy']) for r in refs if contains(r['box']['xyxy'])]
        verified=[]
        panels=[]
        for g in groups:
            passing=[]
            for r in g['rows']:
                if not contains(r['box']['xyxy']):
                    continue
                patch=feature(read(r['frame']),fixed_patch or r['box']['xyxy'])
                scores=[similarity(patch,ref) for ref in reference]
                support=[(a,b) for a,b in scores if a>=(.94 if fixed_patch else .92) and b<=(.19 if fixed_patch else .11)]
                if len(support)>=2:
                    passing.append(({**r,'appearance_matches':len(support)},patch))
            if g['id']!='None' and len(passing)!=g['track_length']:
                continue
            verified.extend(r for r,_ in passing)
            if passing:
                chosen=[passing[i] for i in sorted({0,len(passing)//2,len(passing)-1})]
                for r,patch in chosen:
                    view=cv2.resize((patch*255).astype(np.uint8),(240,190))
                    cv2.putText(view,f"{v} {r['frame']} ID {g['id']}",(6,20),0,.44,(0,0,0),3)
                    cv2.putText(view,f"{v} {r['frame']} ID {g['id']}",(6,20),0,.44,(255,255,255),1)
                    panels.append(view)
        if panels:
            panels.extend([np.zeros_like(panels[0])]*(-len(panels)%3))
            cv2.imwrite(str(out/f'{v}_appearance.jpg'),np.vstack([np.hstack(panels[i:i+3]) for i in range(0,len(panels),3)]))
    result[v]=verified
    print('Reference patches',v,len(reference),flush=True)
    print(v,len(verified),flush=True)
(out/'appearance_audit.json').write_text(json.dumps(result,indent=2))



