"""Run the selected detector on all source clips at the candidate map rate."""
import csv
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from compare_detector_methods_one_video import draw_overlay, read_exact, yolo_records

project = Path(__file__).resolve().parents[1]
root = project.parent
out = project / 'review/model_detector_all13/yolo26x_1920_10fps'
out.mkdir(parents=True, exist_ok=True)
model = YOLO(str(root / 'yolo26x.pt'))
with (project / 'data/manifest.csv').open(encoding='utf-8-sig') as stream:
    manifest = list(csv.DictReader(stream))
for clip in manifest:
    name = clip['video_id']
    final = out / f'{name}.jsonl'
    if final.exists():
        continue
    temporary = final.with_suffix('.partial')
    with (project / f'data/frame_mapping_sampled/candidate/{name}.csv').open(encoding='utf-8-sig') as stream:
        mapping = list(csv.DictReader(stream))
    w, h = int(clip['width']), int(clip['height'])
    filters = ['fps=10:round=up:start_time=0']
    if clip['hdr_flag'].lower() == 'true':
        filters += ['zscale=t=linear:npl=100', 'tonemap=tonemap=hable', 'zscale=t=bt709:p=bt709:m=bt709:r=tv']
    command = ['ffmpeg','-loglevel','error','-hwaccel','cuda','-i',str(root / clip['source_path']),
               '-vf',','.join(filters),'-frames:v',str(len(mapping)),'-an','-f','rawvideo','-pix_fmt','bgr24','pipe:1']
    print(name, len(mapping), flush=True)
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder, temporary.open('w',encoding='utf-8') as output:
        try:
            for start in range(0,len(mapping),2):
                images = []
                for index in range(start,min(start+2,len(mapping))):
                    raw = read_exact(decoder.stdout,w*h*3)
                    if raw is None:
                        raise RuntimeError(f'{name}: ended at {index}')
                    images.append(np.frombuffer(raw,np.uint8).reshape(h,w,3).copy())
                results = model.predict(images,imgsz=1920,conf=.10,device=0,quantize=16,
                                        classes=[0,1,2,3,5,7],max_det=600,verbose=False)
                if len(results) != len(images):
                    raise RuntimeError(f'{name}: incomplete batch')
                for index,result in enumerate(results,start):
                    boxes = yolo_records(result,model.names)
                    output.write(json.dumps({**mapping[index],'detections':boxes},separators=(',',':'))+'\n')
                    if index in {0,len(mapping)//2,len(mapping)-1}:
                        cv2.imwrite(str(out / f'{name}_{index:05}.jpg'),draw_overlay(result.orig_img,boxes))
                if start % 200 == 0:
                    print(name,start,flush=True)
            if decoder.wait():
                raise RuntimeError(f'{name}: FFmpeg failed')
        finally:
            if decoder.poll() is None:
                decoder.kill()
    temporary.replace(final)
    print('DONE',name,flush=True)
