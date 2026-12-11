from pathlib import Path
import json
base=Path('CampusFlow-MOT/review/tracker_all13/gap_redetection_review')
batch=base/'short_track_noise_review_v177_batch1'
p= batch/'review_candidates.json'
candidates=json.loads(p.read_text(encoding='utf-8'))
decisions={
1:('KEEP','A tiny motorcycle is visible in the moving traffic lane.'),
2:('KEEP','A real motorcycle is present among dense traffic.'),
3:('HOLD','Tiny distant motorcycle-like target; retain because the object is not resolved enough for safe deletion.'),
4:('KEEP','A person/rider is visible beside the scooter.'),
5:('HOLD','A person-like object is partly under foliage at the roadside; no fixed-background evidence.'),
6:('HOLD','One-frame motorcycle-like shape is partly obscured by the roof ledge; adjacent detections are on a parked-bike cluster, so it is not safe to call a false positive.'),
7:('KEEP','A person is visible in the road scene.'),
8:('KEEP','A person is visible near the storefront.'),
9:('HOLD','Small edge/background person-like target; retain pending clearer evidence.'),
10:('HOLD','Tiny left-edge car candidate; preserve because the target is truncated.'),
11:('KEEP','A real car is visible in traffic.'),
12:('KEEP','A person is visible beside the roadway.'),
13:('HOLD','Possible person partly occluded above a moving red car; do not remove.'),
14:('HOLD','Edge person candidate is too small and partly occluded for a safe deletion.'),
15:('KEEP','A person is visible beside the car.'),
16:('KEEP','A bicycle and rider are visible in the street.'),
17:('HOLD','Bicycle-shaped object remains partly behind the flower-bed shrub; it may be a parked bicycle.'),
18:('HOLD','The truck box overlaps a crossing-sign pole and a real white van; keep pending box/class correction review.'),
19:('HOLD','A moving vehicle is clipped by the right edge; truck class is uncertain, but the rows are not background noise.'),
20:('KEEP','The box follows a white bus/van as it moves behind the sign and tree.'),
}
outcomes=[]
for row in candidates:
 idx=int(row['review_index']); verdict,evidence=decisions[idx]
 row['verdict']=verdict; row['evidence']=evidence
 outcomes.append({'review_index':idx,'video':row['video'],'class':row['class'],'track_id':row['track_id'],'frames':row['frames'],'verdict':verdict,'evidence':evidence})
if len(candidates)!=20: raise AssertionError(len(candidates))
p.write_text(json.dumps(candidates,ensure_ascii=False,indent=2),encoding='utf-8')
(batch/'review_outcomes.json').write_text(json.dumps({'version':177,'source_version':176,'outcomes':outcomes},ensure_ascii=False,indent=2),encoding='utf-8')
decision={'source_version':176,'review_batch':'short_track_noise_review_v177_batch1','reviewed_short_tracks_count':20,'confirmed_false_short_tracks':[],'confirmed_suppressions':[],'label_changes_applied':False,'reviewed_candidates':outcomes,'summary':'Temporal review found no deletion-safe row in this batch. Several ambiguous vehicle boxes overlap real parked or moving road users; all uncertain candidates were retained.'}
(base/'short_track_noise_decision_v177.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding='utf-8')
notes='''# V177 short-track review

Source: V176 labels. Reviewed 20 new 1-5-box tracks after excluding 517 previously reviewed tracklets. Full source frames, enlarged crops, and adjacent-frame sweeps were checked.

No row in this batch was safe to delete. The HUST003 motorcycle candidate is partly obscured by a roof ledge and near a cluster of parked bikes. VUTM002 bicycle ID17 may be a real parked bicycle behind shrubbery. HUST003 truck ID268 overlaps a real white van and crossing sign. PTIT001 truck ID322 is clipped at the right edge and shifts toward the edge. HUST002 bus ID165 follows a white van/bus moving behind a sign and tree. These stay KEEP/HOLD.

All 20 reviewed tracklets are recorded in `review_outcomes.json`; the future selector excludes them. No annotation rows or IDs were changed. Latest label data remains V176 with 9,338 tracks / 25,029 boxes at lengths 1-5.
'''
(batch/'review_notes.md').write_text(notes,encoding='utf-8')
progress=Path('CampusFlow-MOT/review/tracker_all13/tracking_progress.md')
header='## V177 short-track review (read-only)'
entry='''

## V177 short-track review (read-only)
- Reviewed the next 20 risk-ranked 1-5-box tracklets from V176, with 517 earlier tracklets excluded. Adjacent-frame checks showed several detections sit on/over real parked or moving vehicles, including the HUST002 bus moving behind a sign and a right-edge vehicle in PTIT001. No row in this batch was safe to delete; ambiguous tracks remain retained.
- No label dataset version was created because the review found no deletion-safe changes. Latest labels remain V176 (9,338 short tracks / 25,029 boxes). [V177 outcomes](gap_redetection_review/short_track_noise_review_v177_batch1/review_outcomes.json); [decision](gap_redetection_review/short_track_noise_decision_v177.json).
- The next risk-ranked 20-track batch will be selected from V176 with the 20 V177 candidates excluded.
'''
t=progress.read_text(encoding='utf-8')
if header in t: raise FileExistsError('V177 progress section already exists')
with progress.open('a',encoding='utf-8',newline='\n') as f:f.write(entry)
print('Recorded V177 review outcomes and progress.')
