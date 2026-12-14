"""Find moving person/motorcycle pairs with consistent rider geometry."""
import argparse,json,math
from collections import defaultdict
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'review/tracker_all13'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--version',type=int,default=14)
args=parser.parse_args()
src=root/f'botsort_by_class_60_repaired_v{args.version}'
out=root/('untracked_motorcycle_rider_review' if args.version==14 else f'untracked_motorcycle_rider_review_v{args.version}')
out.mkdir(exist_ok=True)
report={}
for path in sorted(src.glob('*.jsonl')):
    pairs=defaultdict(list)
    with path.open() as stream:
        for i,line in enumerate(stream):
            rows=json.loads(line)['detections']
            bikes=[r for r in rows if r['class']=='motorcycle' and r.get('track_id') is None and r['conf']>=.14]
            for r in rows:
                if r['class']!='person' or r.get('track_id') is None or r['conf']<.55 or r.get('role_review')!='pedestrian_or_rider':
                    continue
                x,y,u,v=r['xyxy']
                height=v-y
                if height<28:
                    continue
                pc=(x+u)/2
                options=[]
                for q in bikes:
                    a,b,c,d=q['xyxy']
                    bw,bh=c-a,d-b
                    bc=(a+c)/2
                    if bw<18 or bh<18 or not .65<=height/bh<=2.8:
                        continue
                    if abs(pc-bc)>.30*bw or not .27<=(v-b)/bh<=.93 or b-y<.30*height:
                        continue
                    options.append((q,bc,(b+d)/2))
                if len(options)==1:
                    q,bc,by=options[0]
                    pairs[r['track_id'],q.get('track_id')].append((i,pc,(y+v)/2,bc,by,r['xyxy'],q['xyxy']))
    found=[]
    for (person,bike),points in pairs.items():
        start=0
        for stop in range(1,len(points)+1):
            if stop<len(points) and points[stop][0]==points[stop-1][0]+1:
                continue
            s=points[start:stop]
            start=stop
            if len(s)<6 or any(math.hypot(b[3]-a[3],b[4]-a[4])>14 for a,b in zip(s,s[1:])):
                continue
            first,last=s[0],s[-1]
            bike_move=math.hypot(last[3]-first[3],last[4]-first[4])
            if bike_move<30:
                continue
            if max(math.hypot(p[1]-p[3]-first[1]+first[3],p[2]-p[4]-first[2]+first[4]) for p in s)>min(11,bike_move*.18):
                continue
            mid=s[len(s)//2]
            found.append(dict(person=person,motorcycle=bike,start=first[0],end=last[0],
                              frame=mid[0],person_box=mid[5],bike_box=mid[6],distance=round(bike_move,1)))
    report[path.stem]=found
    print(path.stem,len(found),sum(r['end']-r['start']+1 for r in found),flush=True)
(out/'audit.json').write_text(json.dumps(report,indent=2))



