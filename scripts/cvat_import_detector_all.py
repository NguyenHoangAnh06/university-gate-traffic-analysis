import json, subprocess
from contextlib import ExitStack
from pathlib import Path

import requests
from cvat_import_full_video_prelabels import RAW_TO_CVAT, read_csv, wait_for_request

project = Path(__file__).resolve().parents[1]
run = project / 'review/model_detector_all13/yolo26x_1920_10fps'
code = "from django.contrib.auth import get_user_model; from rest_framework.authtoken.models import Token; u=get_user_model().objects.filter(is_superuser=True,is_active=True).order_by('id').first(); print(Token.objects.get_or_create(user=u)[0].key)"
token = subprocess.check_output(['docker','exec','cvat_server','python','manage.py','shell','-c',code],text=True).strip().splitlines()[-1]
class Api:
    def request(self, method, path, **kwargs):
        response = requests.request(method,'http://localhost:8080'+path,headers={'Authorization':'Token '+token},timeout=180,**kwargs)
        if not response.ok:
            raise RuntimeError(f'{method} {path} {response.status_code} {response.text[:500]}')
        return response
api = Api()

from cvat_import_full_video_prelabels import upload_video
import os
import tempfile

api.request('GET','/api/server/about')
progress = run / 'cvat_full_progress.json'
completed = {}
if progress.exists():
    completed = json.loads(progress.read_text(encoding='utf-8'))['videos']
for clip in read_csv(project / 'data/manifest.csv'):
    name = clip['video_id']
    if name in completed:
        continue
    lines = (run / f'{name}.jsonl').read_text(encoding='utf-8').splitlines()
    title = f'YOLO26x 1920 10 FPS - {name}'
    print('Preparing',name,len(lines),flush=True)
    existing = api.request('GET','/api/tasks',params={'search':title}).json()['results']
    task = next((row for row in existing if row['name']==title),None)
    if task is None:
        task = api.request('POST','/api/tasks',json={'name':title,'labels':[{'name':label} for label in RAW_TO_CVAT.values()]}).json()
    task_id = task['id']
    if not task.get('size'):
        filters = ['fps=10:round=up:start_time=0']
        if clip['hdr_flag'].lower() == 'true':
            filters += ['zscale=t=linear:npl=100','tonemap=tonemap=hable','zscale=t=bt709:p=bt709:m=bt709:r=tv']
        with tempfile.TemporaryDirectory(prefix='cvat-yolo26x-') as directory:
            video = Path(directory) / f'{name}.mp4'
            subprocess.run(['ffmpeg','-y','-loglevel','error','-hwaccel','cuda','-i',str(project.parent / clip['source_path']),
                            '-vf',','.join(filters),'-frames:v',str(len(lines)),'-an','-c:v','libx264','-preset','ultrafast',
                            '-crf','22','-pix_fmt','yuv420p',str(video)],check=True)
            upload_video(api,task_id,video,len(lines))
    meta = api.request('GET',f'/api/tasks/{task_id}/data/meta').json()
    if meta['size'] != len(lines):
        raise RuntimeError(f'{name}: CVAT frame count mismatch')
    ids = {row['name']:row['id'] for row in api.request('GET','/api/labels',params={'task_id':task_id,'page_size':100}).json()['results']}
    path = f'/api/tasks/{task_id}/annotations'
    old = api.request('GET',path).json()
    shapes = []
    for i,line in enumerate(lines):
        frame = json.loads(line)
        if int(frame['canonical_frame_index']) != i:
            raise RuntimeError(f'{name}: inconsistent frame index')
        shapes.extend({'type':'rectangle','frame':i,'label_id':ids[RAW_TO_CVAT[box['class']]],'points':box['xyxy'],
                       'occluded':False,'outside':False,'z_order':0,'rotation':0,'group':0,'source':'auto','attributes':[]}
                      for box in frame['detections'])
    if not any(old.get(key) for key in ('shapes','tracks','tags')):
        api.request('PUT',path,json={'version':old['version'],'shapes':shapes,'tracks':[],'tags':[]})
    actual = len(api.request('GET',path).json()['shapes'])
    if actual != len(shapes):
        raise RuntimeError(f'{name}: expected {len(shapes)} boxes, CVAT has {actual}')
    jobs = api.request('GET','/api/jobs',params={'task_id':task_id,'page_size':100}).json()['results']
    completed[name] = {'task':task_id,'jobs':[row['id'] for row in jobs],'frames':len(lines),'boxes':actual}
    temporary = progress.with_suffix('.tmp')
    temporary.write_text(json.dumps({'done':len(completed),'total':13,'videos':completed},indent=2),encoding='utf-8')
    temporary.replace(progress)
    print('Done',name,completed[name],flush=True)
