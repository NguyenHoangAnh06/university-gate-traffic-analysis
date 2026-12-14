"""Register gate landmarks directly against the gate at frame 300."""
import json
from datetime import datetime, timezone, timedelta
import cv2
import numpy as np
from build_gate_counts import DEMO, ROOT

reports = ROOT/'reports/tracking'
def progress(msg):
    stamp=datetime.now(timezone(timedelta(hours=7))).isoformat(timespec='seconds')
    (reports/'MOVING_GATE_PROGRESS.md').write_text(f'{stamp} VN · {msg}\n\n[Log](gate_run.log)',encoding='utf8')

def inset_gate(xy, segments, frame, minimum):
    # Horizontal clearance at three points along the gate, in source pixels.
    polygons = max((s for s in segments if s["start_frame"] <= frame),
                   key=lambda s:s["start_frame"])["polygons"]
    offsets = []
    for t in (.25,.5,.75):
        x,y = (1-t)*xy[0]+t*xy[1]
        hits = [u+(y-v)*(a-u)/(b-v) for poly in polygons
                for (u,v),(a,b) in zip(poly,poly[1:]+poly[:1])
                if min(v,b)<=y<max(v,b)]
        if hits and min(hits)-x < 180:
            offsets.append(min(hits)+90-x)
    return min(170 if minimum==60 else 220,max([minimum]+offsets))

def register(folder,count,line):
    sift=cv2.SIFT_create(nfeatures=3500)
    matcher=cv2.BFMatcher()
    def read(i):
        im=cv2.imread(str(folder/f'{i:06d}.jpg'),cv2.IMREAD_REDUCED_COLOR_2)
        assert im.shape[:2]==(540,960)
        kp,des=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),None)
        return im,np.float32([k.pt for k in kp]),des
    _,ref,desc=read(300)
    ends=np.float32(line).reshape(2,2)/2
    marks=[]
    settings=json.loads((DEMO/'gate_lines.json').read_bytes())[folder.name]
    if 'inset' in settings:
        segments=json.loads((folder.parent.parent/'roi_config.json').read_bytes())['videos'][folder.name]['segments']
    step=20 if folder.name.startswith('huce_') else 100
    indices=sorted(set(range(0,count,step))|{300,count-1})
    for i in indices:
        im,pts,des=read(i)
        matches=[a for a,b in matcher.knnMatch(desc,des,k=2) if a.distance<.72*b.distance]
        src=np.float32([ref[m.queryIdx] for m in matches])
        dst=np.float32([pts[m.trainIdx] for m in matches])
        near=np.linalg.norm(src-ends.mean(axis=0),axis=1)<320
        if near.sum()>50:
            src,dst=src[near],dst[near]
        mat,inliers=cv2.estimateAffinePartial2D(src,dst,ransacReprojThreshold=3)
        if mat is None or inliers.sum()<10:
            raise ValueError((folder.name,i,len(src)))
        xy=cv2.transform(ends[None],mat)[0]
        if 'inset' in settings:
            xy[:,0]+=inset_gate(xy*2,segments,i,settings['inset'])/2
        marks.append(dict(frame=i,line=(xy*2).flatten().astype(float).round(2).tolist(),inliers=int(inliers.sum())))
        cv2.line(im,*np.rint(xy).astype(int),(0,255,255),5)
        thumb=cv2.resize(im,(240,135))
        cv2.putText(thumb,str(i),(3,16),0,.5,(0,0,255),2)
        if len(marks)==1:
            sheet=np.zeros(((len(indices)+4)//5*135,1200,3),np.uint8)
        y,x=divmod(len(marks)-1,5)
        sheet[y*135:y*135+135,x*240:x*240+240]=thumb
    cv2.imwrite(str(reports/f'lines_{folder.name}.jpg'),sheet)
    return marks

def main():
    cv2.setNumThreads(4)
    counts={r['video']:r['frames'] for r in json.loads((reports/'detect_final/per_video.json').read_bytes())}
    configs=json.loads((DEMO/'gate_lines.json').read_bytes())
    for n,(clip,c) in enumerate(configs.items()):
        progress(f'Running {n}/11 · {clip}')
        c['keyframes']=register(ROOT/'data/final_v268_truck_bus_reviewed_25/frames'/clip,counts[clip],c.get('anchor',c['line']))
        c['line']=next(m['line'] for m in c['keyframes'] if m['frame']==300)
        print(clip,len(c['keyframes']),min(m['inliers'] for m in c['keyframes']),flush=True)
    (DEMO/'gate_keyframes.json').write_text(json.dumps(configs,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    progress('Complete 11/11 · registration')
if __name__=='__main__':
    try:
        main()
    except Exception as e:
        progress(f'Error · {e}')
        raise
