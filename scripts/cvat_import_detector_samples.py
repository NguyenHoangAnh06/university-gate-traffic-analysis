import json, subprocess
from contextlib import ExitStack
from pathlib import Path

import requests
from cvat_import_full_video_prelabels import RAW_TO_CVAT, read_csv, wait_for_request

project = Path(__file__).resolve().parents[1]
run = project / 'review/model_detector_all13/yolo26x_1920_10fps'
media = run / 'cvat_clean_frames'
media.mkdir(exist_ok=True)
frames = {}
for clip in read_csv(project / 'data/manifest.csv'):
    name = clip['video_id']
    lines = (run / f'{name}.jsonl').read_text(encoding='utf-8').splitlines()
    indices = [0, len(lines)//2, len(lines)-1]
    filters = ['fps=10:round=up:start_time=0']
    filters += ["select='" + '+'.join(f'eq(n,{i})' for i in indices) + "'"]
    if clip['hdr_flag'].lower() == 'true':
        filters += ['zscale=t=linear:npl=100','tonemap=tonemap=hable','zscale=t=bt709:p=bt709:m=bt709:r=tv']

    subprocess.run(['ffmpeg','-y','-loglevel','error','-hwaccel','cuda','-i',str(project.parent / clip['source_path']),
                    '-vf',','.join(filters),'-fps_mode','passthrough','-frames:v','3','-q:v','2',str(media / f'{name}_tmp_%d.jpg')],check=True)
    for number,index in enumerate(indices,1):
        filename = f'{name}_{index:05}.jpg'
        (media / f'{name}_tmp_{number}.jpg').replace(media / filename)
        frames[filename] = json.loads(lines[index])['detections']
    print('Prepared',name,flush=True)

code = "from django.contrib.auth import get_user_model; from rest_framework.authtoken.models import Token; u=get_user_model().objects.filter(is_superuser=True,is_active=True).order_by('id').first(); print(Token.objects.get_or_create(user=u)[0].key)"
token = subprocess.check_output(['docker','exec','cvat_server','python','manage.py','shell','-c',code],text=True).strip().splitlines()[-1]
class Api:
    def request(self, method, path, **kwargs):
        response = requests.request(method,'http://localhost:8080'+path,headers={'Authorization':'Token '+token},timeout=180,**kwargs)
        if not response.ok:
            raise RuntimeError(f'{method} {path} {response.status_code} {response.text[:500]}')
        return response
api = Api()
title = 'YOLO26x 1920 - 39 sample frames'
existing = api.request('GET','/api/tasks',params={'search':title}).json()['results']
task = next((row for row in existing if row['name']==title),None)
if task is None:
    task = api.request('POST','/api/tasks',json={'name':title,'labels':[{'name':name} for name in RAW_TO_CVAT.values()]}).json()
task_id = task['id']
data_path = f'/api/tasks/{task_id}/data'
meta = api.request('GET',data_path+'/meta').json() if task.get('size') else None
if meta is None:
    with ExitStack() as stack:
        files = {f'client_files[{i}]':(name,stack.enter_context((media/name).open('rb')),'image/jpeg') for i,name in enumerate(sorted(frames))}
        upload = api.request('POST',data_path,data={'image_quality':95,'sorting_method':'lexicographical'},files=files).json()
    wait_for_request(api,upload['rq_id'])
    meta = api.request('GET',data_path+'/meta').json()
names = [Path(frame['name']).name for frame in meta['frames']]
if len(names)!=len(frames) or set(names)!=set(frames):
    raise RuntimeError('CVAT image list does not match source frames')
ids = {row['name']:row['id'] for row in api.request('GET','/api/labels',params={'task_id':task_id,'page_size':100}).json()['results']}
shapes = [{'type':'rectangle','frame':i,'label_id':ids[RAW_TO_CVAT[box['class']]],'points':box['xyxy'],
           'occluded':False,'outside':False,'z_order':0,'rotation':0,'group':0,'source':'auto','attributes':[]}
          for i,name in enumerate(names) for box in frames[name]]
annotations = f'/api/tasks/{task_id}/annotations'
old = api.request('GET',annotations).json()
if not any(old.get(key) for key in ('shapes','tracks','tags')):
    api.request('PUT',annotations,json={'version':old['version'],'shapes':shapes,'tracks':[],'tags':[]})
actual = len(api.request('GET',annotations).json()['shapes'])
jobs = api.request('GET','/api/jobs',params={'task_id':task_id}).json()['results']
result = {'task':task_id,'jobs':[row['id'] for row in jobs],'frames':len(names),'boxes':actual}
(run/'cvat_sample_task.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(result,flush=True)

