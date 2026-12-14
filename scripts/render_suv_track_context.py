import json,subprocess,tempfile
from pathlib import Path
import cv2,numpy as np
from cvat_import_full_video_prelabels import read_csv
p=Path(__file__).resolve().parents[1]
out=p/'review/tracker_all13/vehicle_label_conflicts'
audit=json.loads((out/'audit.json').read_text())
panels=[]
for clip in read_csv(p/'data/manifest.csv'):
 name=clip['video_id']
 rows=[]
 wanted={'hust_002':[(8,[0,192,384]),(2030,[483,752,1018]),(3806,[1027,1450,1871])],'hust_003':[(8,[0,264,529]),(932,[536,1090,1646]),(2636,[1662,1686,1711]),(2726,[1726,1771,1816]),(2870,[1821,1836,1852]),(22,[73,82,117]),(28,[155,346,464]),(40,[506,753,924]),(82,[941,974,1003]),(94,[1023,1052,1066]),(106,[1107,1192,1217]),(166,[1184,1272,1411]),(196,[1490,1565,1689]),(280,[1746,1798,1815]),(382,[1838,1845,1851])]}
 if name in wanted:
    lookup={i:track for track,times in wanted[name] for i in times}
    times=sorted(lookup)
    with (out.parent/'botsort_by_class_60_repaired_v27'/f'{name}.jsonl').open() as stream:
        for i,line in enumerate(stream):
            if i in times:
                r=next((q for q in json.loads(line)['detections'] if q.get('track_id')==lookup[i]),None)
                if r:
                    rows.append({'frame':i,'box':r,'keeper':r})
            if i==times[-1]:
                break
 if not rows:
    continue
 times=sorted({r['frame'] for r in rows})
 filt=['fps=10:round=up:start_time=0',"select='"+'+'.join(f'eq(n,{i})' for i in times)+"'"]
 if clip['hdr_flag'].lower()=='true':
    filt+=['zscale=t=linear:npl=100','tonemap=tonemap=hable','zscale=t=bt709:p=bt709:m=bt709:r=tv']
 with tempfile.TemporaryDirectory() as d:
    subprocess.run(['ffmpeg','-y','-loglevel','error','-hwaccel','cuda','-i',str(p.parent/clip['source_path']),'-vf',','.join(filt),'-fps_mode','passthrough','-frames:v',str(len(times)),str(Path(d)/'%d.jpg')],check=True)
    for row in rows:
        i=row['frame']
        im=cv2.imread(str(Path(d)/f'{times.index(i)+1}.jpg'))
        x,y,u,v=map(round,row['keeper']['xyxy'])
        for key,color,thickness in [('box',(0,230,255),5),('keeper',(50,255,50),2)]:
            a,b,c,e=map(round,row[key]['xyxy'])
            cv2.rectangle(im,(a,b),(c,e),color,thickness)
        crop=im[max(0,y-48):v+48,max(0,x-48):u+48]
        panel=cv2.resize(crop,(540,320))
        title=f"{name} {i} ID {row['box']['track_id']} {row['box']['class']}"
        cv2.putText(panel,title,(7,22),0,.53,(0,0,0),4)
        cv2.putText(panel,title,(7,22),0,.53,(255,255,255),1)
        panels.append(panel)
 print('Rendered',name,flush=True)
for j in range(0,len(panels),9):
    page=panels[j:j+9]
    page.extend([np.zeros_like(page[0])]*(-len(page)%3))
    cv2.imwrite(str(out/f'suv_track_context_{j//9+1}.jpg'),np.vstack([np.hstack(page[i:i+3]) for i in range(0,len(page),3)]))
