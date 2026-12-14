import importlib.util,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
base=HERE/'roi_cross_video_static_vehicle_scan'/'scan_same_id_gap_null_bridges.py'
spec=importlib.util.spec_from_file_location('gap_bridge',base); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
mod.MIN_GAP=16; mod.MAX_GAP=60; mod.MIN_CONF=0.25; mod.MIN_IOU=0.50; mod.MAX_CENTER_DIST=0.20; mod.MIN_CONSECUTIVE=4
plan=mod.build_plan()
plan['candidate_rule']='same-ID vehicle gap of 16-60 frames; existing same-class no-ID box matches interpolated endpoints by IoU>=0.50 or center distance<=0.20 box diagonals; size ratio 0.65-1.50; confidence>=0.25; at least 4 consecutive matches and >=40% of gap; no nearby competing vehicle track; active ROI only'
plan['strict_long_gap_scan']=True
out=HERE/'roi_same_id_long_gap_null_bridge_plan.json'; out.write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
print('candidate_gaps',plan['candidate_gap_count'],'proposals',len(plan['proposals']),'rows',len(plan['row_reassignments']))
for p in plan['proposals']: print(p['video'],p['class'],p['track_id'],p['left_frame'],p['right_frame'],'gap',p['gap_frames'],'matches',[m['frame'] for m in p['matching_null_rows']])
print(out)
