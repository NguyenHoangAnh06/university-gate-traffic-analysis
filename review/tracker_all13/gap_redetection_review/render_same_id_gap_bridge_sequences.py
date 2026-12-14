import csv,io,json,shutil,subprocess
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
PLAN=HERE/'roi_same_id_gap_null_bridge_structural_postscan.json'
OUTDIR=HERE/'roi_same_id_gap_bridge_sequence_review'
SOURCE=ROOT/'botsort_by_class_60_repaired_v268'
with open(ROOT.parent.parent/'data/manifest.csv',newline='',encoding='utf-8-sig') as f: manifest={r['video_id']:Path(r['source_path']) for r in csv.DictReader(f)}
plan=json.loads(PLAN.read_text(encoding='utf-8')); proposals=plan['proposals']
ff=shutil.which('ffmpeg')
if not ff: raise SystemExit('ffmpeg missing')
OUTDIR.mkdir(parents=True,exist_ok=True)
frames_by_video={}; pts_by_video={}
for v in sorted({p['video'] for p in proposals}):
 frames=set()
 for p in proposals:
  if p['video']==v: frames.update([p['left_frame'],p['right_frame'],*[m['frame'] for m in p['matching_null_rows']]])
 pts={}
 with (SOURCE/f'{v}.jsonl').open(encoding='utf-8-sig') as f:
  for line in f:
   r=json.loads(line); ix=int(r.get('canonical_frame_index',0))
   if ix in frames: pts[ix]=float(r.get('source_pts_ms',r.get('timestamp_ms',ix*100)))/1000
 frames_by_video[v]=frames; pts_by_video[v]=pts
cache={}; unique=[(v,f) for v in sorted(frames_by_video) for f in sorted(frames_by_video[v])]
for k,(v,ix) in enumerate(unique,1):
 cmd=[ff,'-v','error','-ss',str(pts_by_video[v][ix]),'-i',str(manifest[v]),'-frames:v','1','-vf','scale=960:540','-f','image2pipe','-vcodec','png','pipe:1']
 data=subprocess.run(cmd,capture_output=True,check=True).stdout
 cache[(v,ix)]=Image.open(io.BytesIO(data)).convert('RGB')
 if k%15==0: print(f'extracted {k}/{len(unique)}',flush=True)
panel_w,panel_h=200,170; cols=5; per_page=3
font=ImageFont.load_default()
def make_panel(v,frame,box,label,color,meta):
 im=cache[(v,frame)]; x1,y1,x2,y2=box
 cx=(x1+x2)/4; cy=(y1+y2)/4
 cw=min(480,max(270,(x2-x1)/2+100)); ch=min(320,max(180,(y2-y1)/2+90))
 left=max(0,min(960-cw,cx-cw/2)); top=max(0,min(540-ch,cy-ch/2))
 crop=im.crop((int(left),int(top),int(left+cw),int(top+ch)))
 draw=ImageDraw.Draw(crop); draw.rectangle((x1/2-left,y1/2-top,x2/2-left,y2/2-top),outline=color,width=3)
 panel=Image.new('RGB',(panel_w,panel_h),'#101820'); panel.paste(crop.resize((panel_w,panel_h-25)),(0,25))
 ImageDraw.Draw(panel).text((4,4),f'{label} f{frame} {meta}',font=font,fill='white')
 return panel
for page_start in range(0,len(proposals),per_page):
 page=page_start//per_page+1; subset=proposals[page_start:page_start+per_page]
 height=len(subset)*2*panel_h; sheet=Image.new('RGB',(cols*panel_w,height),'#080d12')
 for pos,p in enumerate(subset):
  entries=[('L',p['left_frame'],p['left_row'],'#00ff66','ID')]
  for m in p['matching_null_rows']:
   entries.append(('gap',m['frame'],m['row'],'#ffad33',f"c{m['row'].get('conf',0):.2f} i{m['iou_to_predicted']:.2f}"))
  entries.append(('R',p['right_frame'],p['right_row'],'#00ff66','ID'))
  panels=[make_panel(p['video'],fr,row['xyxy'],tag,color,meta) for tag,fr,row,color,meta in entries]
  for j,im in enumerate(panels): sheet.paste(im,((j%cols)*panel_w,(pos*2+j//cols)*panel_h))
  d=ImageDraw.Draw(sheet); d.rectangle((0,pos*2*panel_h,cols*panel_w,pos*2*panel_h+21),fill='#283849')
  d.text((4,pos*2*panel_h+4),f"{p['video']} ID {p['track_id']} gap {p['left_frame']}-{p['right_frame']} · {len(p['matching_null_rows'])} proposed boxes",font=font,fill='white')
 out=OUTDIR/f'page_{page:02d}.jpg'; sheet.save(out,quality=91); print(f'saved {out} {sheet.size}',flush=True)
