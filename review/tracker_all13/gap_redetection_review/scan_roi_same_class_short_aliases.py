import importlib.util,json,sqlite3
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; SCAN=HERE/'roi_cross_video_static_vehicle_scan'
SOURCE=ROOT/'botsort_by_class_60_repaired_v268'; ROI=ROOT/'roi_config_v268.json'; DB=ROOT/'label_editor_v268/draft/annotations.sqlite3'; OUT=HERE/'roi_same_class_short_track_alias_scan.json'
VEHICLES={'bicycle','motorcycle','car','bus','truck'}
def iou(a,b):
 x1,y1=max(a[0],b[0]),max(a[1],b[1]); x2,y2=min(a[2],b[2]),min(a[3],b[3]); inter=max(0,x2-x1)*max(0,y2-y1); aa=max(0,a[2]-a[0])*max(0,a[3]-a[1]); ab=max(0,b[2]-b[0])*max(0,b[3]-b[1]); return inter/max(1,aa+ab-inter)
spec=importlib.util.spec_from_file_location('roi_scan',SCAN/'scan_current_draft.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
rois=json.loads(ROI.read_text(encoding='utf-8-sig'))['videos']
with sqlite3.connect(DB) as c: patches={(v,f):json.loads(j) for v,f,j in c.execute('SELECT video_id,frame_index,detections_json FROM frame_patches')}
tracks=defaultdict(dict); by_frame=defaultdict(list)
for path in sorted(SOURCE.glob('*.jsonl')):
 video=path.stem
 if video not in rois: continue
 with path.open(encoding='utf-8-sig') as f:
  for n,line in enumerate(f):
   rec=json.loads(line); frame=int(rec.get('canonical_frame_index',rec.get('frame_index',n))); ds=patches.get((video,frame),rec.get('detections',[])); polys=mod.regions_at(rois[video],frame)
   for d in ds:
    if d.get('class') not in VEHICLES or d.get('track_id') is None or not d.get('xyxy'): continue
    b=list(map(float,d['xyxy'])); cx=(b[0]+b[2])/2; cy=(b[1]+b[3])/2
    if not any(mod.point_inside(cx,cy,p) for p in polys): continue
    key=(video,d['class'],str(d['track_id'])); tracks[key][frame]=d
    by_frame[(video,d['class'],frame)].append((str(d['track_id']),d))
pairs=defaultdict(list)
for (video,cls,frame),rows in by_frame.items():
 uniq={}
 for tid,d in rows: uniq[tid]=d
 ids=list(uniq)
 for i,a in enumerate(ids):
  for b in ids[i+1:]:
   score=iou(uniq[a]['xyxy'],uniq[b]['xyxy'])
   if score>=0.70: pairs[(video,cls,a,b)].append((frame,score,uniq[a].get('conf'),uniq[b].get('conf')))
candidates=[]
for (video,cls,a,b),obs in pairs.items():
 ta=tracks[(video,cls,a)]; tb=tracks[(video,cls,b)]
 # Normalize pair ordering so the genuinely shorter track becomes the source.
 if len(ta)<=len(tb): short,long,short_id,long_id=ta,tb,a,b
 else: short,long,short_id,long_id=tb,ta,b,a
 if len(short)>10 or len(long)<max(15,5*len(short)): continue
 common=sorted((f,s,ca,cb) for f,s,ca,cb in obs if f in short and f in long)
 if not common or min(x[1] for x in common)<0.85 or sum(x[1] for x in common)/len(common)<0.90: continue
 # A very short fragment needs at least one exact overlap; longer fragments need >=50% of their rows anchored.
 if len(short)<=2 and max(x[1] for x in common)<0.97: continue
 if len(short)>2 and len(common)<max(2,int(0.5*len(short))): continue
 candidates.append({'video':video,'class':cls,'short_id':int(short_id),'short_rows':len(short),'short_frames':[min(short),max(short)],'long_id':int(long_id),'long_rows':len(long),'long_frames':[min(long),max(long)],'overlap_frames':len(common),'overlap_coverage':round(len(common)/len(short),3),'mean_iou':round(sum(x[1] for x in common)/len(common),4),'min_iou':round(min(x[1] for x in common),4),'common':common})
candidates.sort(key=lambda x:(-x['overlap_coverage'],-x['mean_iou'],-x['short_rows']))
report={'created_utc':datetime.now(timezone.utc).isoformat(timespec='seconds'),'scope':'current draft; active ROI videos; same-class assigned tracks only; PTIT excluded','rule':'short <=10 rows; destination >=max(15,5x short); same-frame overlap IoU >=0.85 on all shared candidate frames; mean >=0.90; longer fragments require >=50% row coverage; fragments <=2 rows require IoU>=0.97','candidate_pairs':len(candidates),'candidates':candidates}
OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(f"candidate short-track aliases={len(candidates)}")
for x in candidates[:80]: print(x['video'],x['class'],x['short_id'],'->',x['long_id'],'rows',x['short_rows'],'overlap',x['overlap_frames'],'IoU',x['mean_iou'],'coverage',x['overlap_coverage'])
print(OUT)
