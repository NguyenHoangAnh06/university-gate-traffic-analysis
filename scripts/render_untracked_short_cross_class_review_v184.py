from pathlib import Path
import csv,json,cv2
from PIL import Image,ImageDraw
import numpy as np
PROJECT=Path(__file__).resolve().parents[1]
ROOT=PROJECT/'review/tracker_all13'
REPORT=ROOT/'gap_redetection_review/untracked_short_cross_class_pairs_v184.json'
LABELS=ROOT/'botsort_by_class_60_repaired_v184'
MANIFEST=PROJECT/'data/manifest.csv'
MAP_DIR=PROJECT/'data/frame_mapping_sampled/candidate'
OUT=ROOT/'gap_redetection_review/untracked_short_cross_class_review_v184_batch1'

# Prefer exact duplicates involving a 1-5-row tracked object, with two per
# video max, so the sample covers more sites and object classes.
def main():
    if OUT.exists(): raise FileExistsError(f'Refusing to overwrite {OUT}')
    OUT.mkdir(parents=True)
    report=json.loads(REPORT.read_text(encoding='utf-8'))
    candidates=[];seen=set()
    for p in report['pairs']:
        if p['tracked_length']>5 or p['iou']<.985: continue
        u,t=p['untracked'],p['tracked']
        key=(p['video'],p['frame'],u['class'],tuple(u['xyxy']),t['class'],t.get('track_id'))
        if key in seen: continue
        seen.add(key)
        p=dict(p)
        p['risk_score']=round(2*p['iou'] + .035*(6-p['tracked_length']) + .02*max(0,t['conf']-u['conf']),5)
        candidates.append(p)
    by_video={}
    for p in candidates: by_video.setdefault(p['video'],[]).append(p)
    for video in by_video: by_video[video].sort(key=lambda p:(-p['risk_score'],-p['iou'],p['frame']))
    selected=[]
    for pass_no in (1,2):
        for video in sorted(by_video):
            if len(selected)>=20: break
            if len(by_video[video])>=pass_no: selected.append(by_video[video][pass_no-1])
    selected=selected[:20]
    if len(selected)<20: raise AssertionError(f'Only {len(selected)} candidates selected')
    manifests={r['video_id']:r for r in csv.DictReader(MANIFEST.open(encoding='utf-8-sig',newline=''))}
    cap_cache={};map_cache={};out_frames=OUT/'source_frames';out_frames.mkdir()
    panels=[]
    for idx,p in enumerate(selected,1):
        v=p['video'];f=p['frame']
        if v not in map_cache:
            with (MAP_DIR/f'{v}.csv').open(encoding='utf-8-sig',newline='') as s:
                map_cache[v]={int(r['canonical_frame_index']):int(r['source_frame_idx']) for r in csv.DictReader(s)}
        if v not in cap_cache:
            src=PROJECT.parent/manifests[v]['source_path'];cap=cv2.VideoCapture(str(src))
            if not cap.isOpened(): raise RuntimeError(f'Cannot open {src}')
            cap_cache[v]=cap
        cap=cap_cache[v];cap.set(cv2.CAP_PROP_POS_FRAMES,map_cache[v][f]);ok,bgr=cap.read()
        if not ok: raise RuntimeError(f'Cannot read {v}:{f}')
        im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        cache=out_frames/f'{v}_f{f:04d}.jpg';im.save(cache,quality=96)
        base=im.copy();d=ImageDraw.Draw(base)
        for row,color,label in ((p['tracked'],(30,240,100),'TRACKED'),(p['untracked'],(255,150,20),'UNTRACKED')):
            x1,y1,x2,y2=row['xyxy'];d.rectangle((x1,y1,x2,y2),outline=color,width=6)
            d.text((x1,max(0,y1-24)),f"{label} {row['class']} ID{row.get('track_id')} {row['conf']:.2f}",fill=color,stroke_width=2,stroke_fill='black')
        union=[p['untracked']['xyxy'],p['tracked']['xyxy']]
        x1=min(b[0] for b in union);y1=min(b[1] for b in union);x2=max(b[2] for b in union);y2=max(b[3] for b in union)
        pad=max(70,int(max(x2-x1,y2-y1)*1.5));crop=im.crop((max(0,int(x1-pad)),max(0,int(y1-pad)),min(im.width,int(x2+pad)),min(im.height,int(y2+pad))))
        cd=ImageDraw.Draw(crop)
        for row,color,label in ((p['tracked'],(30,240,100),'T'),(p['untracked'],(255,150,20),'U')):
            bx=row['xyxy'];cd.rectangle((bx[0]-max(0,int(x1-pad)),bx[1]-max(0,int(y1-pad)),bx[2]-max(0,int(x1-pad)),bx[3]-max(0,int(y1-pad))),outline=color,width=5)
            cd.text((bx[0]-max(0,int(x1-pad)),max(0,bx[1]-max(0,int(y1-pad))-20)),f"{label}:{row['class']} {row.get('track_id')}",fill=color,stroke_width=2,stroke_fill='black')
        base.thumbnail((390,220));crop.thumbnail((390,220))
        panel=Image.new('RGB',(800,280),(24,24,24));panel.paste(base,(5,35));panel.paste(crop,(405,35))
        title=f"{idx:02d} {v} f{f} | untracked {p['untracked']['class']} c{p['untracked']['conf']:.2f} vs {p['tracked']['class']} ID{p['tracked'].get('track_id')} n{p['tracked_length']} c{p['tracked']['conf']:.2f} IoU {p['iou']:.3f}"
        ImageDraw.Draw(panel).text((6,8),title,fill='white')
        ImageDraw.Draw(panel).text((405,258),'left: full frame   |   right: crop; green=tracked, orange=untracked',fill=(220,220,220))
        panels.append(panel)
        p['review_index']=idx
        p['verdict']='PENDING_VISUAL_REVIEW'
        p['evidence_image']=str(cache.relative_to(OUT))
    for start in range(0,len(panels),4):
        page=Image.new('RGB',(1600,560),(18,18,18))
        for j,panel in enumerate(panels[start:start+4]): page.paste(panel,((j%2)*800,(j//2)*280))
        page.save(OUT/f'page_{start//4+1:02d}.jpg',quality=94)
    payload={'source_version':184,'source_report':str(REPORT.relative_to(PROJECT)),'thresholds':{'tracked_length_max':5,'iou_min':.985},'candidate_count':len(selected),'candidate_pool_count':len(candidates),'candidates':selected,'warning':'High IoU indicates a possible duplicate only. Confirm the object and class visually before deleting any row.'}
    (OUT/'manifest.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'review_candidates.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'candidate_pool_count':len(candidates),'rendered':len(selected),'output':str(OUT),'selected':[(x['review_index'],x['video'],x['frame'],x['untracked']['class'],x['tracked']['class'],x['tracked'].get('track_id'),x['tracked_length'],x['iou']) for x in selected]},indent=2))
    for c in cap_cache.values(): c.release()
if __name__=='__main__': main()
