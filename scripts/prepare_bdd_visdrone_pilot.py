"""Create B2 using 3,072 BDD train images and 1,024 VisDrone train images."""
import csv
import hashlib
import json
import os
import random
import re
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(os.environ["LOCALAPPDATA"]) / "CampusFlowMOT"
BDD = ROOT / "bdd100k/pilot_4096_512"
TARGET = ROOT / "bdd100k/pilot_bdd_visdrone_screened_4096_512"
ARCHIVE = ROOT / "visdrone/VisDrone2019-DET-train.zip"
MAP = {1:0, 2:0, 4:2, 6:4, 9:3, 10:1}
NAMES = ("person","motorcycle","car","bus","truck")
SEED = 42
# Rejected based on dominant-scene contact sheets (steep overhead or off-domain).
REJECTED_SCENES = {
    "0000068", "0000261", "0000305", "0000334", "0000348", "0000366",
    "9999940", "9999951", "9999953", "9999956", "9999965", "9999974",
    "9999975", "9999981", "9999982", "9999984", "9999987", "9999991",
}


def link(src, dst):
    if not dst.exists():
        os.link(src, dst)


def main():
    rng = random.Random(SEED)
    with (BDD/"manifest.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    day = [r for r in rows if r["split"]=="train" and r["timeofday"]=="daytime"]
    def has_motor(row):
        return any(line.startswith("1 ") for line in (BDD/"labels/train"/f"{row['image']}.txt").read_text().splitlines())
    eligible = [r for r in day if not has_motor(r)]
    drop = {r["image"] for r in rng.sample(eligible,1024)}
    kept = [r for r in rows if r["image"] not in drop]
    records = []
    for spl in ("train","val"):
        for kind in ("images","labels"):
            (TARGET/kind/spl).mkdir(parents=True,exist_ok=True)
    for r in kept:
        for kind, ext in (("images","jpg"),("labels","txt")):
            relative = Path(kind)/r["split"]/f"{r['image']}.{ext}"
            link(BDD/relative,TARGET/relative)
        records.append(dict(**r,source="bdd100k-enriched"))
    audit=[]
    stats=Counter()
    with zipfile.ZipFile(ARCHIVE) as z:
        folders = {Path(n).parent.parent.as_posix() for n in z.namelist() if "/annotations/" in n and n.endswith(".txt")}
        if len(folders)!=1:
            raise ValueError(f"Expected one train annotation folder, found {folders}")
        prefix=folders.pop()
        candidates=[]
        for path in z.namelist():
            if not path.startswith(prefix+"/annotations/") or not path.endswith(".txt"):
                continue
            name=Path(path).stem
            if not re.fullmatch(r"[\w-]+",name):
                continue
            data=[list(map(int,row.strip().strip(",").split(","))) for row in z.read(path).decode("utf-8-sig").splitlines() if row.strip()]
            keep=[r for r in data if r[4]>0 and r[5] in MAP and r[2]>0 and r[3]>0]
            ignored=[r for r in data if r[4]==0 or r[5] in (0,11)]
            # Prioritize small motorcycles and people while limiting ignored regions.
            small=[r for r in keep if r[2]*r[3]<32**2 and MAP[r[5]] in (0,1)]
            if not small:
                continue
            ignore_area=sum(max(0,r[2])*max(0,r[3]) for r in ignored)
            candidates.append((name,keep,ignore_area,bool(any(r[5]==10 for r in small)), len(small)))
        rng.shuffle(candidates)
        candidates.sort(key=lambda p:(p[2]==0,p[3],min(p[4],30)),reverse=True)
        accepted=set()
        scene_counts=Counter()
        hashes={r["sha256"] for r in records}
        for name,boxes,ignored,_,_ in candidates:
            if len(accepted)==1024:
                break
            scene = name.split('_', 1)[0]
            if scene in REJECTED_SCENES or scene_counts[scene] >= 12:
                continue
            raw=z.read(f"{prefix}/images/{name}.jpg")
            digest=hashlib.sha256(raw).hexdigest()
            if digest in hashes:
                continue
            img=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(name)
            h,w=img.shape[:2]
            if ignored>0.05*w*h:
                continue
            labels=[]
            for x,y,bw,bh,_,cat,*_ in boxes:
                u,v=min(w,x+bw),min(h,y+bh)
                x,y=max(0,x),max(0,y)
                if u<=x or v<=y: continue
                cid=MAP[cat]
                labels.append(f"{cid} {(x+u)/(2*w):.8f} {(y+v)/(2*h):.8f} {(u-x)/w:.8f} {(v-y)/h:.8f}")
                stats[NAMES[cid]]+=1
                if len(audit)<48:
                    cv2.rectangle(img,(x,y),(u,v),(0,255,255),2)
            if not labels:
                continue
            dst=f"vd_{name}"
            (TARGET/"images/train"/f"{dst}.jpg").write_bytes(raw)
            (TARGET/"labels/train"/f"{dst}.txt").write_text("\n".join(labels)+"\n",encoding="utf-8")
            records.append(dict(split="train",image=dst,timeofday="unknown",boxes=len(labels),sha256=digest,source="visdrone2019-det"))
            hashes.add(digest)
            accepted.add(dst)
            scene_counts[scene] += 1
            if len(audit)<48:
                thumb=cv2.resize(img,(320,180))
                cv2.putText(thumb,dst,(5,16),0,.42,(0,255,90),1)
                audit.append(thumb)
        assert len(accepted)==1024
    assert max(scene_counts.values()) <= 12
    assert Counter(r["split"] for r in records)=={"train":4096,"val":512}
    assert len({r["sha256"] for r in records})==len(records)
    for i in range(0,48,16):
        sheet=np.vstack([np.hstack(audit[j:j+4]) for j in range(i,i+16,4)])
        assert cv2.imwrite(str(TARGET/f"audit_{1+i//16}.jpg"),sheet)
    (TARGET/"dataset.yaml").write_text(f"path: {TARGET.as_posix()}\ntrain: images/train\nval: images/val\nnames: {json.dumps(NAMES)}\n",encoding="utf-8")
    with (TARGET/"manifest.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    (TARGET/"visdrone_counts.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    print(TARGET,stats)


if __name__=="__main__":
    main()


