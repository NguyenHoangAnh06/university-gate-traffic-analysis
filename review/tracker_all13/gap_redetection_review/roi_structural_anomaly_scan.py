from __future__ import annotations
import importlib.util, json, math, sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SOURCE=ROOT/'botsort_by_class_60_repaired_v268'
ROI_PATH=ROOT/'roi_config_v268.json'
DB_PATH=ROOT/'label_editor_v268/draft/annotations.sqlite3'
OUT=ROOT/'gap_redetection_review/roi_structural_anomaly_scan.json'
W,H=1920,1080
VEHICLES={'bicycle','motorcycle','car','bus','truck'}
def iou(a,b):
 x1,y1=max(a[0],b[0]),max(a[1],b[1]); x2,y2=min(a[2],b[2]),min(a[3],b[3])
 inter=max(0,x2-x1)*max(0,y2-y1); aa=max(0,a[2]-a[0])*max(0,a[3]-a[1]); ab=max(0,b[2]-b[0])*max(0,b[3]-b[1])
 return inter/max(1,aa+ab-inter)
def center(b): return ((b[0]+b[2])/2,(b[1]+b[3])/2)
def diag(b): return max(1,math.hypot(b[2]-b[0],b[3]-b[1]))
spec=importlib.util.spec_from_file_location('roi_scan',HERE/'roi_cross_video_static_vehicle_scan'/'scan_current_draft.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
rois=json.loads(ROI_PATH.read_text(encoding='utf-8-sig'))['videos']
with sqlite3.connect(DB_PATH) as con: patches={(v,f):json.loads(j) for v,f,j in con.execute('SELECT video_id,frame_index,detections_json FROM frame_patches')}
tracks=defaultdict(dict); same_id_twice=[]; exact_dups=[]; invalid=[]; outside=[]; total=Counter(); classsets=defaultdict(set)
for path in sorted(SOURCE.glob('*.jsonl')):
 video=path.stem
 if video not in rois: continue
 with path.open(encoding='utf-8-sig') as fh:
  for line_no,line in enumerate(fh):
   rec=json.loads(line); frame=int(rec.get('canonical_frame_index',rec.get('frame_index',line_no)))
   ds=patches.get((video,frame),rec.get('detections',[])); polys=mod.regions_at(rois[video],frame); vis=[]
   for idx,d in enumerate(ds):
    if d.get('class') not in VEHICLES or not d.get('xyxy'): continue
    b=list(map(float,d['xyxy'])); cx,cy=center(b)
    if not any(mod.point_inside(cx,cy,p) for p in polys): continue
    total['roi_vehicle_rows']+=1; vis.append((idx,d,b))
    if any(not math.isfinite(v) for v in b) or b[2]<=b[0] or b[3]<=b[1]:
     invalid.append({'video':video,'frame':frame,'index':idx,'class':d.get('class'),'track_id':d.get('track_id'),'xyxy':b}); continue
    if b[0]<-2 or b[1]<-2 or b[2]>W+2 or b[3]>H+2:
     outside.append({'video':video,'frame':frame,'index':idx,'class':d.get('class'),'track_id':d.get('track_id'),'xyxy':b})
    if d.get('track_id') is not None:
     key=(video,d['class'],str(d['track_id'])); classsets[(video,str(d['track_id']))].add(d['class'])
     if frame not in tracks[key]: tracks[key][frame]=(idx,d,b)
     else: tracks[key][frame]=None
   groups=defaultdict(list)
   for idx,d,b in vis:
    if d.get('track_id') is not None: groups[(d['class'],str(d['track_id']))].append((idx,d,b))
   for (cls,tid),items in groups.items():
    if len(items)>1: same_id_twice.append({'video':video,'frame':frame,'class':cls,'track_id':tid,'rows':[{'index':i,'xyxy':b,'conf':d.get('conf')} for i,d,b in items]})
   for i in range(len(vis)):
    for j in range(i+1,len(vis)):
     ia,a,ba=vis[i]; ib,b,bb=vis[j]
     if a.get('class')==b.get('class') and iou(ba,bb)>=0.98:
      exact_dups.append({'video':video,'frame':frame,'a':{'index':ia,'track_id':a.get('track_id'),'xyxy':ba},'b':{'index':ib,'track_id':b.get('track_id'),'xyxy':bb},'iou':round(iou(ba,bb),5)})
outliers=[]
for (video,cls,tid),obs in tracks.items():
 arr=sorted((f,rec) for f,rec in obs.items() if rec is not None)
 if len(arr)<3: continue
 for k in range(1,len(arr)-1):
  (pf,(_,pd,pb)),(f,(idx,d,b)),(nf,(_,nd,nb))=arr[k-1:k+2]
  if f-pf>2 or nf-f>2: continue
  t=(f-pf)/(nf-pf); pc,nc=center(pb),center(nb); pred=[pb[q]+(nb[q]-pb[q])*t for q in range(4)]
  c=center(b); pcx=pred[0]/2+pred[2]/2; pcy=pred[1]/2+pred[3]/2
  norm=math.hypot(c[0]-pcx,c[1]-pcy)/max(1,(diag(pb)+diag(nb))/2)
  area=(b[2]-b[0])*(b[3]-b[1]); pa=max(1,(pb[2]-pb[0])*(pb[3]-pb[1])); na=max(1,(nb[2]-nb[0])*(nb[3]-nb[1])); ratio=area/max(1,math.sqrt(pa*na))
  score=iou(pred,b)
  if norm>=1.0 and score<=0.05:
   yield_item={'video':video,'class':cls,'track_id':tid,'frame':f,'prev_frame':pf,'next_frame':nf,'row_index':idx,'xyxy':b,'prev_xyxy':pb,'next_xyxy':nb,'center_residual_diag':round(norm,3),'iou_to_linear_box':round(score,4),'area_ratio_geom_mean':round(ratio,3),'conf':d.get('conf')}
   if ratio>1.8 or ratio<0.55: yield_item['size_anomaly']=True
   # Persist only a sharp spatial jump-and-return pattern, not every fast move.
   outliers.append(yield_item)
class_mixes=[]
for (video,tid),classes in classsets.items():
 if len(classes)>1: class_mixes.append({'video':video,'track_id':tid,'classes':sorted(classes)})
report={'created_utc':datetime.now(timezone.utc).isoformat(timespec='seconds'),'scope':'current editable draft; active ROI videos only; PTIT excluded','dimensions':[W,H],'counts':{'roi_vehicle_rows':total['roi_vehicle_rows'],'invalid_or_zero_area':len(invalid),'outside_frame_beyond_2px':len(outside),'same_class_track_id_multiple_boxes_in_frame':len(same_id_twice),'same_class_pairs_iou_ge_0_98':len(exact_dups),'local_jump_return_outliers':len(outliers),'ids_with_multiple_classes_in_video':len(class_mixes)},'invalid_or_zero_area':invalid,'outside_frame_beyond_2px':outside,'same_id_multiple_boxes':same_id_twice,'near_exact_same_class_duplicates':exact_dups,'local_jump_return_outliers':outliers,'track_ids_with_multiple_classes':class_mixes}
OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report['counts'],ensure_ascii=False))
print(f'Saved {OUT}')
