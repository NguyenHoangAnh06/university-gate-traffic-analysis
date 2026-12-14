from pathlib import Path
import json
base=Path('CampusFlow-MOT/review/tracker_all13/gap_redetection_review')
batch=base/'short_track_noise_review_v178_batch1'
p=batch/'review_candidates.json'; candidates=json.loads(p.read_text(encoding='utf-8'))
decisions={
1:('HOLD','Tiny distant person-like candidate; no safe deletion evidence.'),
2:('KEEP','A real motorcycle is present in active traffic.'),
3:('KEEP','A tiny but moving motorcycle is visible in the roadway.'),
4:('KEEP','A person/rider is visible beside the scooter.'),
5:('KEEP','A real motorcycle is visible in night traffic.'),
6:('HOLD','The person box is clipped at the left edge beside a cone/stand; it may be background, but a person cannot be ruled out.'),
7:('KEEP','A person is visible at the frame edge.'),
8:('KEEP','A person is visible near the storefront.'),
9:('HOLD','Small motorcycle candidate in low-resolution traffic; retain.'),
10:('KEEP','A car is visible in traffic.'),
11:('KEEP','A real red car is visible in the roadway.'),
12:('KEEP','A motorcycle and rider are present near the crossing.'),
13:('KEEP','A real motorcycle/rider is visible beside the car.'),
14:('KEEP','A person is visible among the parked motorcycles.'),
15:('KEEP','Adjacent frames show a dark-clothed person standing in front of the poster boards.'),
16:('KEEP','A cyclist/bicycle is visible in the roadway.'),
17:('KEEP','A person with a bicycle is visible at the frame edge.'),
18:('HOLD','The truck box is on a stationary frontage under columns, but reviewers disagree whether it is a vehicle partly occluded by the building; retain pending clearer evidence.'),
19:('KEEP','A real truck/van moves out from behind the tree; box contracts as it becomes occluded.'),
20:('KEEP','A blue vehicle/bus moves across the frames behind the tree.'),
}
outcomes=[]
for row in candidates:
 idx=int(row['review_index']); verdict,evidence=decisions[idx]; row['verdict']=verdict;row['evidence']=evidence
 outcomes.append({'review_index':idx,'video':row['video'],'class':row['class'],'track_id':row['track_id'],'frames':row['frames'],'verdict':verdict,'evidence':evidence})
if len(candidates)!=20: raise AssertionError(len(candidates))
p.write_text(json.dumps(candidates,ensure_ascii=False,indent=2),encoding='utf-8')
(batch/'review_outcomes.json').write_text(json.dumps({'version':178,'source_version':176,'outcomes':outcomes},ensure_ascii=False,indent=2),encoding='utf-8')
decision={'source_version':176,'review_batch':'short_track_noise_review_v178_batch1','reviewed_short_tracks_count':20,'confirmed_false_short_tracks':[],'confirmed_suppressions':[],'label_changes_applied':False,'reviewed_candidates':outcomes,'summary':'Three-way review and temporal context checks found no deletion-safe row. The stationary-looking VUTM001 truck candidate remains on HOLD due conflicting vehicle-versus-background interpretations; uncertain road users were retained.'}
(base/'short_track_noise_decision_v178.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding='utf-8')
(batch/'review_notes.md').write_text('''# V178 short-track review

Source: V176 labels. Reviewed 20 new 1-5-box tracklets after excluding 537 previously reviewed tracklets. Three reviewers checked source frames, focus crops and adjacent-frame context.

No row in this batch was safe to delete. The VUTM001 truck ID556 f1598-1600 is stationary under a building overhang; one review called it a fixed booth/sign, while two found it could be a real partly occluded vehicle. It remains HOLD. HUCE001 person ID41010 f1540 is a real person standing in front of portrait posters in adjacent frames, not a printed portrait. HUST002 truck ID364 and HUST003 bus ID57 move across their sequences; retain them.

All candidate outcomes are recorded in `review_outcomes.json` and excluded from future batches. No labels changed. Latest label data remains V176 (9,338 tracks / 25,029 boxes at lengths 1-5).
''',encoding='utf-8')
progress=Path('CampusFlow-MOT/review/tracker_all13/tracking_progress.md')
header='## V178 short-track review (read-only)'
entry='''

## V178 short-track review (read-only)
- Reviewed 20 new risk-ranked 1-5-box tracklets from V176 with 537 previously reviewed tracklets excluded. No row was deletion-safe after temporal cross-review. The stationary-looking VUTM001 truck is disputed (fixed frontage versus partly occluded vehicle) and remains HOLD; the HUCE001 person near posters is confirmed as a real person in adjacent frames.
- No label version changed; V176 remains current at 9,338 short tracks / 25,029 boxes. [V178 outcomes](gap_redetection_review/short_track_noise_review_v178_batch1/review_outcomes.json); [decision](gap_redetection_review/short_track_noise_decision_v178.json).
- The next batch is being selected from V176 with V177 and V178 candidates excluded.
'''
t=progress.read_text(encoding='utf-8')
if header in t: raise FileExistsError('V178 progress section already exists')
with progress.open('a',encoding='utf-8',newline='\n') as f:f.write(entry)
print('Recorded V178 review outcomes and progress.')
