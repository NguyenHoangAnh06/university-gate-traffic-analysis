from pathlib import Path
import json
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[1]/'review'/'tracker_all13'
SOURCE=ROOT/'botsort_by_class_60_repaired_v184'
OUTPUT=ROOT/'botsort_by_class_60_repaired_v186'
STAGING=ROOT/'botsort_by_class_60_repaired_v186.partial'
REVIEW_ROOT=ROOT/'gap_redetection_review'
BATCH=REVIEW_ROOT/'untracked_short_cross_class_review_v184_batch1'
DECISION=REVIEW_ROOT/'untracked_short_cross_class_decision_v186.json'
DELETE_INDICES={1,2,5,7,10,14,16,20}
VERDICTS={
 1:('DELETE_UNTRACKED','Same moving two-wheeler as motorcycle ID9175; remove only the overlapping bicycle-class hypothesis.'),
 2:('DELETE_UNTRACKED','The crop shows one conventional bicycle; remove the overlapping untracked motorcycle hypothesis and retain bicycle ID161.'),
 3:('HOLD','The bicycle-like untracked box overlaps motorcycle ID16213; the short track may have the wrong class, so do not remove either row yet.'),
 4:('HOLD','Nighttime edge object is too small to resolve bicycle/motorcycle class safely.'),
 5:('DELETE_UNTRACKED','Both boxes cover one obscured passenger car/SUV; remove the untracked truck-class duplicate and retain car ID2732.'),
 6:('HOLD','Low-resolution object partly occluded; bicycle/motorcycle class and object identity remain uncertain.'),
 7:('DELETE_UNTRACKED','Exact same-frame class duplicate of truck ID478; remove the extra car row only. Truck ID478 remains separately held for class/object scope review.'),
 8:('HOLD','Tiny distant object; no reliable evidence to choose car or motorcycle class.'),
 9:('HOLD','Tiny distant two-wheeler; bicycle/motorcycle class cannot be resolved safely.'),
 10:('DELETE_UNTRACKED','The edge-cropped box duplicates the same passenger vehicle tracked as car ID890; remove only the truck-class row.'),
 11:('HOLD','Tiny far vehicle; bus/truck subtype is indistinguishable.'),
 12:('HOLD','Right-edge crop is too incomplete to distinguish car from truck with confidence.'),
 13:('HOLD','Right-edge crop is too incomplete to choose bus or truck class.'),
 14:('DELETE_UNTRACKED','Same moving two-wheeler as motorcycle ID9175 at the adjacent frame; remove only the overlapping bicycle-class hypothesis.'),
 15:('HOLD','The visible object is bicycle-like, but the continuing motorcycle track may need a class remap rather than deleting the untracked row.'),
 16:('DELETE_UNTRACKED','The crop shows one pedal bicycle with rider; remove the duplicate untracked motorcycle row and retain bicycle ID677.'),
 17:('HOLD','Dark, partly occluded two-wheeler; the untracked motorcycle row and bicycle ID83 require further class review.'),
 18:('HOLD','One gray van/minibus-like vehicle is visible; bus/car subtype remains unclear.'),
 19:('HOLD','Tiny distant object partly overlapped by bicycle ID941; no safe class/object decision.'),
 20:('DELETE_UNTRACKED','The clipped row is the same passenger car tracked as car ID3314; remove only the untracked motorcycle-class hypothesis.'),
}
VOTES={
 1:{'cross_class':'DELETE_UNTRACKED','fixed_background':'DELETE_UNTRACKED','repeat_review':'HOLD'},
 2:{'cross_class':'DELETE_UNTRACKED','fixed_background':'DELETE_UNTRACKED','repeat_review':'DELETE_UNTRACKED'},
 3:{'cross_class':'HOLD','fixed_background':'HOLD','repeat_review':'HOLD'},
 4:{'cross_class':'HOLD','fixed_background':'DELETE_UNTRACKED','repeat_review':'HOLD'},
 5:{'cross_class':'DELETE_UNTRACKED','fixed_background':'DELETE_UNTRACKED','repeat_review':'HOLD'},
 6:{'cross_class':'HOLD','fixed_background':'HOLD','repeat_review':'HOLD'},
 7:{'cross_class':'DELETE_UNTRACKED','fixed_background':'DELETE_UNTRACKED','repeat_review':'DELETE_UNTRACKED'},
 8:{'cross_class':'HOLD','fixed_background':'DELETE_UNTRACKED','repeat_review':'HOLD'},
 9:{'cross_class':'HOLD','fixed_background':'DELETE_UNTRACKED','repeat_review':'HOLD'},
 10:{'cross_class':'DELETE_UNTRACKED','fixed_background':'DELETE_UNTRACKED','repeat_review':'HOLD'},
 11:{'cross_class':'HOLD','fixed_background':'HOLD','repeat_review':'HOLD'},
 12:{'cross_class':'HOLD','fixed_background':'DELETE_UNTRACKED','repeat_review':'DELETE_UNTRACKED'},
 13:{'cross_class':'HOLD','fixed_background':'DELETE_UNTRACKED','repeat_review':'HOLD'},
 14:{'cross_class':'DELETE_UNTRACKED','fixed_background':'DELETE_UNTRACKED','repeat_review':'HOLD'},
 15:{'cross_class':'HOLD','fixed_background':'HOLD','repeat_review':'HOLD'},
 16:{'cross_class':'DELETE_UNTRACKED','fixed_background':'DELETE_UNTRACKED','repeat_review':'DELETE_UNTRACKED'},
 17:{'cross_class':'HOLD','fixed_background':'HOLD','repeat_review':'HOLD'},
 18:{'cross_class':'DELETE_UNTRACKED','fixed_background':'HOLD','repeat_review':'HOLD'},
 19:{'cross_class':'HOLD','fixed_background':'HOLD','repeat_review':'HOLD'},
 20:{'cross_class':'DELETE_UNTRACKED','fixed_background':'DELETE_UNTRACKED','repeat_review':'DELETE_UNTRACKED'},
}

def main():
 if OUTPUT.exists() or STAGING.exists(): raise FileExistsError('V186 output/staging exists; refusing overwrite')
 files=sorted(SOURCE.glob('*.jsonl'))
 if len(files)!=13: raise AssertionError(f'Expected 13 source files, found {len(files)}')
 source_integrity=json.loads((SOURCE/'integrity_audit.json').read_text(encoding='utf-8'))
 if source_integrity.get('status')!='passed' or source_integrity.get('version')!=184: raise AssertionError('V184 integrity is not passed')
 source_audit=json.loads((SOURCE/'audit.json').read_text(encoding='utf-8'))
 expected_frames=int(source_audit['frames']); expected_boxes=int(source_audit['output_boxes'])
 if (expected_frames,expected_boxes)!=(26667,2163840): raise AssertionError(f'Unexpected V184 counts {(expected_frames,expected_boxes)}')
 candidates=json.loads((BATCH/'review_candidates.json').read_text(encoding='utf-8'))
 by_idx={int(x['review_index']):x for x in candidates}
 if len(by_idx)!=20 or set(by_idx)!=set(VERDICTS): raise AssertionError('Unexpected V184 reviewed candidate list')
 operations=defaultdict(list)
 for idx in sorted(DELETE_INDICES):
  c=by_idx[idx]; row=c['untracked']
  if row.get('track_id') is not None: raise AssertionError(f'Candidate #{idx} is not untracked')
  spec={'video':c['video'],'frame':int(c['frame']),'class':row['class'],'track_id':None,'xyxy':row['xyxy'],'conf':row['conf'],'review_index':idx}
  with (SOURCE/f"{spec['video']}.jsonl").open(encoding='utf-8') as s:
   for f,line in enumerate(s):
    if f==spec['frame']:
     record=json.loads(line)
     matches=[r for r in record['detections'] if r.get('class')==spec['class'] and r.get('track_id') is None and r.get('xyxy')==spec['xyxy'] and r.get('conf')==spec['conf']]
     if len(matches)!=1: raise AssertionError(f'Expected one exact untracked row #{idx}, found {len(matches)}')
     operations[(spec['video'],spec['frame'])].append(spec)
     break
   else: raise AssertionError(f'Missing source frame {spec["video"]}:{spec["frame"]}')
 if sum(map(len,operations.values()))!=8 or len(operations)!=8: raise AssertionError('Expected 8 exact rows in 8 frames')

 STAGING.mkdir(); frames=before=after=removed=0;changed=set()
 try:
  for src_path in files:
   video=src_path.stem
   with src_path.open(encoding='utf-8') as src,(STAGING/src_path.name).open('w',encoding='utf-8',newline='\n') as dst:
    for frame,line in enumerate(src):
     record=json.loads(line)
     if int(record.get('canonical_frame_index',-1))!=frame: raise AssertionError(f'Noncanonical frame {video}:{frame}')
     before+=len(record['detections'])
     for spec in operations.get((video,frame),[]):
      ix=[i for i,r in enumerate(record['detections']) if r.get('class')==spec['class'] and r.get('track_id') is None and r.get('xyxy')==spec['xyxy'] and r.get('conf')==spec['conf']]
      if len(ix)!=1: raise AssertionError(f'Exact row missing/ambiguous: {spec}')
      record['detections'].pop(ix[0]);removed+=1;changed.add((video,frame))
     after+=len(record['detections']);frames+=1
     dst.write(json.dumps(record,ensure_ascii=False,separators=(',',':'))+'\n')
  if (frames,before,removed,after,len(changed))!=(expected_frames,expected_boxes,8,expected_boxes-8,8): raise AssertionError('V186 totals differ from reviewed manifest')
  checked=checked_boxes=0
  for src_path in files:
   video=src_path.stem
   with src_path.open(encoding='utf-8') as src,(STAGING/src_path.name).open(encoding='utf-8') as out:
    for frame,(a,b) in enumerate(zip(src,out)):
     expected=json.loads(a)
     for spec in operations.get((video,frame),[]):
      ix=[i for i,r in enumerate(expected['detections']) if r.get('class')==spec['class'] and r.get('track_id') is None and r.get('xyxy')==spec['xyxy'] and r.get('conf')==spec['conf']]
      if len(ix)!=1: raise AssertionError(f'Reconstruction missing exact row {spec}')
      expected['detections'].pop(ix[0])
     actual=json.loads(b)
     if expected!=actual: raise AssertionError(f'Unapproved modification at {video}:{frame}')
     checked+=1;checked_boxes+=len(actual['detections'])
    if src.readline() or out.readline(): raise AssertionError(f'Frame count changed: {video}')
  if (checked,checked_boxes)!=(frames,after): raise AssertionError('Independent reconstruction counts differ')
  audit={'status':'passed','version':186,'parent_version':184,'videos':len(files),'frames':frames,'input_boxes':before,'output_boxes':after,'removed_boxes':removed,'changed_video_frame_pairs':len(changed),'checks':['only 8 exact visually reviewed untracked cross-class duplicate rows were removed','all 13 videos and 26,667 frames were retained','all other rows and metadata match V184','independent reconstruction from V184 and exact reviewed manifest passed']}
  (STAGING/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');(STAGING/'integrity_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
  outcomes=[]; reviewed=[]
  for idx,c in sorted(by_idx.items()):
   verdict,evidence=VERDICTS[idx];c['verdict']=verdict;c['evidence']=evidence;c['reviewer_votes']=VOTES[idx]
   row={'review_index':idx,'video':c['video'],'frame':c['frame'],'untracked_class':c['untracked']['class'],'untracked_xyxy':c['untracked']['xyxy'],'untracked_conf':c['untracked']['conf'],'tracked_class':c['tracked']['class'],'tracked_id':c['tracked'].get('track_id'),'tracked_length':c['tracked_length'],'iou':c['iou'],'verdict':verdict,'evidence':evidence,'reviewer_votes':VOTES[idx]}
   outcomes.append(row)
   if idx in DELETE_INDICES: reviewed.append({'video':c['video'],'frame':c['frame'],'class':c['untracked']['class'],'track_id':None,'exact_xyxy':c['untracked']['xyxy'],'exact_conf':c['untracked']['conf'],'review_index':idx,'reason':evidence})
  decision={'source_version':184,'target_version':186,'review_batch':'untracked_short_cross_class_review_v184_batch1','method':'Reviewed 20 high-IoU untracked detections overlapping 1-5-row tracked objects, with three independent visual passes and adjacent-track context. Deleted only exact untracked duplicate hypotheses where at least two reviewers agreed; class-ambiguous cases remain held.','reviewed_pair_count':20,'reviewed_outcomes':outcomes,'reviewed_suppressions':reviewed,'integrity_audit':audit}
  STAGING.rename(OUTPUT)
  (BATCH/'review_candidates.json').write_text(json.dumps(candidates,ensure_ascii=False,indent=2),encoding='utf-8')
  (BATCH/'review_outcomes.json').write_text(json.dumps({'version':184,'outcomes':outcomes},ensure_ascii=False,indent=2),encoding='utf-8')
  (BATCH/'review_notes.md').write_text('# V184 untracked cross-class review\n\nReviewed 20 high-IoU untracked rows that overlap 1-5-row tracked objects. Removed 8 exact untracked class hypotheses where at least two visual reviewers agreed, while retaining the tracked hypothesis. Holds remain for tiny edge-clipped or class-ambiguous cases. NEU001 truck ID478 is retained here pending a separate tracked-row scope decision.\n',encoding='utf-8')
  DECISION.write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding='utf-8')
  print(json.dumps({'status':'passed','output':str(OUTPUT),**audit},ensure_ascii=False,indent=2))
 except Exception: raise
if __name__=='__main__':main()
