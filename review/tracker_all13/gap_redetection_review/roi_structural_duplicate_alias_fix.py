from __future__ import annotations
import argparse, importlib.util, json, sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SCAN=HERE/'roi_cross_video_static_vehicle_scan'
SOURCE=ROOT/'botsort_by_class_60_repaired_v268'
ROI_PATH=ROOT/'roi_config_v268.json'
DB_PATH=ROOT/'label_editor_v268/draft/annotations.sqlite3'
OUT=HERE/'roi_structural_duplicate_alias_fix.json'
ALIAS_LINKS=[
 ('neu_001','bicycle',23,2845),
 ('neu_001','bicycle',539,112709),
 ('vutm_001','car',590,82),
 ('vutm_001','bicycle',1289,83293),
 ('vutm_002','car',2348,400),
 ('vutm_002','truck',502,2504),
]
def iou(a,b):
 x1,y1=max(a[0],b[0]),max(a[1],b[1]); x2,y2=min(a[2],b[2]),min(a[3],b[3])
 inter=max(0,x2-x1)*max(0,y2-y1); aa=max(0,a[2]-a[0])*max(0,a[3]-a[1]); ab=max(0,b[2]-b[0])*max(0,b[3]-b[1])
 return inter/max(1,aa+ab-inter)
def build_plan():
 spec=importlib.util.spec_from_file_location('roi_scan',SCAN/'scan_current_draft.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
 rois=json.loads(ROI_PATH.read_text(encoding='utf-8-sig'))['videos']
 structural=json.loads((HERE/'roi_structural_anomaly_scan.json').read_text(encoding='utf-8'))
 videos=sorted({v for v,_,_,_ in ALIAS_LINKS}|{x['video'] for x in structural['near_exact_same_class_duplicates']})
 with sqlite3.connect(DB_PATH) as con:
  patches={(v,f):json.loads(j) for v,f,j in con.execute('SELECT video_id,frame_index,detections_json FROM frame_patches') if v in videos}
 frames={}; roi_indices={}
 for video in videos:
  with (SOURCE/f'{video}.jsonl').open(encoding='utf-8-sig') as fh:
   for line_no,line in enumerate(fh):
    rec=json.loads(line); f=int(rec.get('canonical_frame_index',rec.get('frame_index',line_no)))
    ds=patches.get((video,f),rec.get('detections',[])); frames[(video,f)]=[dict(d) for d in ds]
    polys=mod.regions_at(rois[video],f); roi_indices[(video,f)]=set()
    for i,d in enumerate(ds):
     b=d.get('xyxy')
     if b and any(mod.point_inside((b[0]+b[2])/2,(b[1]+b[3])/2,p) for p in polys): roi_indices[(video,f)].add(i)
 changes=defaultdict(lambda:{'remove':set(),'replace':{},'operations':[]})
 # Remove only same-class near-exact duplicates where the tracked counterpart is retained.
 null_removals=[]
 for pair in structural['near_exact_same_class_duplicates']:
  a,b=pair['a'],pair['b']; candidates=[x for x in (a,b) if x['track_id'] is None]
  tracked=[x for x in (a,b) if x['track_id'] is not None]
  if len(candidates)!=1 or len(tracked)!=1: continue
  video,frame=pair['video'],pair['frame']; ds=frames[(video,frame)]; null=candidates[0]; keep=tracked[0]
  if pair['iou']<0.98 or null['index'] not in roi_indices[(video,frame)] or keep['index'] not in roi_indices[(video,frame)]: raise RuntimeError(f'Out-of-scope/weak null duplicate {video} f{frame}')
  nr,kr=ds[null['index']],ds[keep['index']]
  if nr.get('track_id') is not None or kr.get('track_id') is None or nr.get('class')!=kr.get('class') or iou(nr['xyxy'],kr['xyxy'])<0.98: raise RuntimeError(f'Stale null duplicate {video} f{frame}')
  changes[(video,frame)]['remove'].add(null['index'])
  changes[(video,frame)]['operations'].append({'action':'remove_null_id_duplicate','remove_index':null['index'],'keep_index':keep['index'],'class':nr['class'],'track_id':kr['track_id'],'iou':pair['iou']})
  null_removals.append({'video':video,'frame':frame,'index':null['index'],'row':nr,'kept_index':keep['index'],'kept_row':kr,'iou':pair['iou']})
 # Merge six short alias tracklets into the longer IDs using exact same-frame anchors.
 alias_results=[]
 for video,cls,src_id,dst_id in ALIAS_LINKS:
  src_rows=[]
  for (v,f),ds in frames.items():
   if v!=video: continue
   for i,d in enumerate(ds):
    if i in roi_indices[(v,f)] and d.get('class')==cls and str(d.get('track_id'))==str(src_id): src_rows.append((f,i,d))
  if not src_rows: raise RuntimeError(f'No in-ROI rows for short ID {video}/{src_id}')
  src_rows.sort(); overlap_count=0; reassigned=0; removed_src=0
  for f,si,srow in src_rows:
   ds=frames[(video,f)]
   dests=[i for i,d in enumerate(ds) if d.get('class')==cls and str(d.get('track_id'))==str(dst_id)]
   if len(dests)>1: raise RuntimeError(f'Multiple destination IDs {video} f{f} ID{dst_id}')
   if dests:
    di=dests[0]; drow=ds[di]
    score=iou(srow['xyxy'],drow['xyxy'])
    if score<0.98: raise RuntimeError(f'Collision is not an exact duplicate {video} f{f} IDs{src_id}/{dst_id} IoU{score:.3f}')
    # Keep the higher-confidence geometry while retaining the stable destination ID.
    if float(srow.get('conf') or 0)>float(drow.get('conf') or 0):
     repl=dict(srow); repl['track_id']=int(dst_id); repl['track_repair']='short_track_exact_duplicate_alias'; repl['merged_from_track_id']=int(src_id)
     changes[(video,f)]['replace'][di]=repl
     chosen='source_box'
    else: chosen='destination_box'
    changes[(video,f)]['remove'].add(si); removed_src+=1; overlap_count+=1
    changes[(video,f)]['operations'].append({'action':'merge_duplicate_track_rows','source_index':si,'destination_index':di,'source_id':src_id,'destination_id':dst_id,'iou':round(score,5),'kept':chosen,'source_conf':srow.get('conf'),'destination_conf':drow.get('conf')})
   else:
    revised=dict(srow); revised['track_id']=int(dst_id); revised['track_repair']='short_track_exact_duplicate_alias'; revised['merged_from_track_id']=int(src_id)
    changes[(video,f)]['replace'][si]=revised; reassigned+=1
    changes[(video,f)]['operations'].append({'action':'reassign_short_alias_row','index':si,'source_id':src_id,'destination_id':dst_id})
  alias_results.append({'video':video,'class':cls,'source_id':src_id,'destination_id':dst_id,'source_rows_in_roi':len(src_rows),'anchor_overlap_rows':overlap_count,'reassigned_nonoverlap_rows':reassigned,'source_rows_removed_at_duplicate_frames':removed_src,'frames':[f for f,_,_ in src_rows]})
 # Detect overlapping proposals, create immutable before/after snapshots, and count target IDs left in ROI.
 frame_changes=[]
 for key,ch in sorted(changes.items()):
  ds=frames[key]
  if any(i in ch['remove'] and i in ch['replace'] for i in ch['remove']): raise RuntimeError(f'Conflicting row operations {key}')
  after=[ch['replace'].get(i,d) for i,d in enumerate(ds) if i not in ch['remove']]
  frame_changes.append({'video':key[0],'frame':key[1],'before':ds,'after':after,'operations':ch['operations']})
 for link in ALIAS_LINKS:
  video,cls,src_id,dst_id=link
  remaining=[]
  for fr in frame_changes:
   if fr['video']!=video: continue
   for i,d in enumerate(fr['after']):
    if d.get('class')==cls and str(d.get('track_id'))==str(src_id):
     b=d.get('xyxy')
     if b and any(mod.point_inside((b[0]+b[2])/2,(b[1]+b[3])/2,p) for p in mod.regions_at(rois[video],fr['frame'])): remaining.append(fr['frame'])
  if remaining: raise RuntimeError(f'Short ID rows remain in changed frames {video}/{src_id}: {remaining[:5]}')
 return {'created_utc':datetime.now(timezone.utc).isoformat(timespec='seconds'),'source_version':268,'scope':'active ROI videos only; PTIT excluded','method':'near-exact same-class duplicate removal plus short-track alias consolidation at IoU>=0.98 anchors','applied':False,'null_id_duplicates_removed':len(null_removals),'short_track_aliases':alias_results,'frame_count':len(frame_changes),'frame_changes':frame_changes,'null_removal_rows':null_removals}
def apply_plan(plan):
 with sqlite3.connect(DB_PATH) as con:
  con.execute('BEGIN IMMEDIATE')
  for item in plan['frame_changes']:
   key=(item['video'],item['frame']); row=con.execute('SELECT detections_json FROM frame_patches WHERE video_id=? AND frame_index=?',key).fetchone()
   if row:
    current=json.loads(row[0])
   else:
    # The dry-run snapshot is the immutable baseline for frames with no prior patch.
    current=item['before']
   if current!=item['before']: raise RuntimeError(f'Stale frame before write: {key}')
  timestamp=datetime.now(timezone.utc).isoformat(timespec='seconds')
  for item in plan['frame_changes']:
   key=(item['video'],item['frame'])
   con.execute('INSERT INTO frame_patches(video_id,frame_index,detections_json,updated_at) VALUES(?,?,?,?) ON CONFLICT(video_id,frame_index) DO UPDATE SET detections_json=excluded.detections_json,updated_at=excluded.updated_at',(key[0],key[1],json.dumps(item['after'],ensure_ascii=False),timestamp))
   check=json.loads(con.execute('SELECT detections_json FROM frame_patches WHERE video_id=? AND frame_index=?',key).fetchone()[0])
   if check!=item['after']: raise RuntimeError(f'Read-back failure: {key}')
  con.commit()
 plan['applied']=True; plan['applied_utc']=datetime.now(timezone.utc).isoformat(timespec='seconds')
def main():
 parser=argparse.ArgumentParser(); parser.add_argument('--apply',action='store_true'); parser.add_argument('--output',type=Path,default=OUT); args=parser.parse_args()
 if args.output.exists() and json.loads(args.output.read_text(encoding='utf-8')).get('applied'): raise SystemExit(f'Refusing to overwrite applied report {args.output}')
 plan=build_plan(); args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
 if args.apply:
  apply_plan(plan); args.output.write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
 print(f"null duplicates removed={plan['null_id_duplicates_removed']}; aliases={len(plan['short_track_aliases'])}; frames={plan['frame_count']}; applied={plan['applied']}")
 for x in plan['short_track_aliases']: print(x)
 print(args.output)
if __name__=='__main__': main()
