import sys,os,json,time
from pathlib import Path
from collections import Counter
base=Path(os.environ['LOCALAPPDATA'])/'CampusFlow-GroundingDINO'
sys.path.insert(0,str(base/'python-packages'))
os.environ['HF_HOME']=str(base/'hf-cache')
import cv2,torch
from PIL import Image
from transformers import AutoImageProcessor,AutoModelForObjectDetection
from compare_detector_methods_one_video import OUT,draw_overlay
methods={'dfine_x':'ustc-community/dfine-xlarge-coco','rtdetr':'PekingU/rtdetr_v2_r101vd'}
# Decode the same full-resolution frames used by the previous comparison.
import subprocess
raw=OUT/'sota_frames'
raw.mkdir(exist_ok=True)
files=sorted((OUT/'raw_frames').glob('*.jpg'))
if len(list(raw.glob('*.png')))!=len(files):
 subprocess.run(['ffmpeg','-y','-loglevel','error','-hwaccel','cuda','-i','Video di quay/hust/IMG_8821.MOV','-vf','fps=1:round=up:start_time=0,zscale=t=linear:npl=100,tonemap=tonemap=hable,zscale=t=bt709:p=bt709:m=bt709:r=tv','-frames:v',str(len(files)),str(raw/'%04d.png')],check=True)
for key,repo in methods.items():
 try:
  processor=AutoImageProcessor.from_pretrained(repo)
  model=AutoModelForObjectDetection.from_pretrained(repo,use_safetensors=True).to('cuda').eval()
  out=OUT/'overlays'/key
  out.mkdir(exist_ok=True)
  preds={};counts=Counter();t=time.monotonic()
  for i,path in enumerate(files,1):
   with Image.open(raw/f'{i:04}.png') as image:
    image=image.convert('RGB')
    inputs=processor(images=image,return_tensors='pt').to('cuda')
    with torch.inference_mode():
     result=processor.post_process_object_detection(model(**inputs),threshold=.30,target_sizes=[image.size[::-1]])[0]
   rows=[]
   for box,label,score in zip(result['boxes'].tolist(),result['labels'].tolist(),result['scores'].tolist()):
    name=model.config.id2label[label].lower()
    if name == 'motorbike': name = 'motorcycle'
    if name in {'person','motorcycle','car','bus','truck','bicycle'}:
     rows.append(dict(class_=name,conf=score,xyxy=box))
     rows[-1]['class']=rows[-1].pop('class_')
   preds[path.name]=rows
   counts.update(row['class'] for row in rows)
   if i in (1,31,76,101,151,188):
    cv2.imwrite(str(out/path.name),draw_overlay(cv2.cvtColor(__import__('numpy').array(image),cv2.COLOR_RGB2BGR),rows))
   if i%30==0: print(key,i,flush=True)
  (OUT/f'{key}.json').write_text(json.dumps(dict(counts=counts,frames=preds)),encoding='utf-8')
  print(key,dict(counts),round(time.monotonic()-t,1),flush=True)
  del model
  torch.cuda.empty_cache()
 except Exception:
  import traceback
  traceback.print_exc()

