"""Rank suspect HUCE links using color appearance and local track controls."""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from compare_detector_methods_one_video import read_exact

project = Path(__file__).resolve().parents[1]
root = project / 'review/tracker_all13/botsort_by_class_60_repaired_v2'
name = 'huce_002'
links = json.loads((root/'audit.json').read_text())[name]['review']
with (root/f'{name}.jsonl').open() as stream:
    frames = [{b['track_id']:b for b in json.loads(line)['detections'] if b.get('track_id') is not None} for line in stream]
wanted = {}
for link in links:
    track = link['track_id']
    for i in (link['previous_frame']-1, link['previous_frame'],link['frame'], link['frame']+1):
        if 0<=i<len(frames) and track in frames[i]:
            wanted.setdefault(i,{})[track]=frames[i][track]['xyxy']
filters = 'fps=10:round=up:start_time=0,zscale=t=linear:npl=100,tonemap=tonemap=hable,zscale=t=bt709:p=bt709:m=bt709:r=tv,format=bgr24'
features = {}
command = ['ffmpeg','-loglevel','error','-hwaccel','cuda','-i',str(project.parent/'Video di quay/huce/IMG_8829.MOV'),
           '-vf',filters,'-frames:v',str(max(wanted)+1),'-an','-f','rawvideo','-pix_fmt','bgr24','pipe:1']
with subprocess.Popen(command,stdout=subprocess.PIPE) as proc:
    for i in range(max(wanted)+1):
        raw = read_exact(proc.stdout,1920*1080*3)
        if raw is None:
            raise RuntimeError(f'Missing frame {i}')
        if i%300==0:
            print('Decoded',i,flush=True)
        if i not in wanted:
            continue
        image = np.frombuffer(raw,np.uint8).reshape(1080,1920,3)
        for track,box in wanted[i].items():
            x,y,u,v=map(round,box)
            crop=image[max(0,y):min(v,1080),max(0,x):min(u,1920)]
            if min(crop.shape[:2]) < 14:
                continue
            h,w=crop.shape[:2]
            hsv=cv2.cvtColor(crop[h//6:5*h//6,w//6:5*w//6],cv2.COLOR_BGR2HSV)
            hist=cv2.calcHist([hsv],[0,1,2],None,[12,4,4],[0,180,0,256,0,256])
            features[i,track]=hist/hist.sum()
    if proc.wait():
        raise RuntimeError('FFmpeg failed')

ranked=[]
for row in links:
    a,b,t=row['previous_frame'],row['frame'],row['track_id']
    keys=[(i,t) for i in (a-1,a,b,b+1)]
    if any(key not in features for key in keys):
        continue
    before,left,right,after=(features[key] for key in keys)
    distance=lambda x,y:cv2.compareHist(x,y,cv2.HISTCMP_BHATTACHARYYA)
    cross=distance(left,right)
    control=max(distance(before,left),distance(right,after))
    ranked.append({**row,'appearance_distance':round(cross,3),'local_control':round(control,3),'margin':round(cross-control,3)})
ranked.sort(key=lambda row:row['margin'],reverse=True)
out= root / 'huce_002_appearance_review.json'
out.write_text(json.dumps({'links':len(links),'scored':len(ranked),'ranked':ranked},indent=2),encoding='utf-8')
print('Scored',len(ranked),'of',len(links), ranked[:3],flush=True)
