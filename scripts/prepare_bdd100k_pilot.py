"""Prepare a balanced five-class BDD100K legacy detection pilot."""
import argparse
import csv
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(os.environ["LOCALAPPDATA"]) / "CampusFlowMOT/bdd100k"
NAMES = ("person", "motorcycle", "car", "bus", "truck")
MAP = {"person": 0, "rider": 0, "motor": 1, "motorcycle": 1, "car": 2, "bus": 3, "truck": 4}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=4096)
    parser.add_argument("--val", type=int, default=512)
    args = parser.parse_args()
    files = [pq.ParquetFile(ROOT / f"enriched-{i}.parquet") for i in (0, 9)]
    target = ROOT / f"pilot_{args.train}_{args.val}"
    rows = {}
    fields = ["image_id","split","timeofday","ann_categories","ann_bboxes","width","height","is_duplicate"]
    for source in files:
        for row in source.read(columns=fields).to_pylist():
            if not row["is_duplicate"]:
                if row["image_id"] in rows:
                    raise ValueError(f"Repeated image id {row['image_id']}")
                rows[row["image_id"]] = row
    def choose(split, limit):
        rng = random.Random(42)
        pool = [r for r in rows.values() if r["split"] == split and r["ann_categories"] is not None]
        rng.shuffle(pool)
        ranked = sorted(pool, key=lambda r: (
            bool(set(r["ann_categories"]) & {"motor","motorcycle","bus","truck"}),
            any((b[2]-b[0])*(b[3]-b[1]) < 32**2 for c,b in zip(r["ann_categories"],r["ann_bboxes"],strict=True) if MAP.get(c) in (0,1)),
            len(r["ann_categories"]) >= 12), reverse=True)
        dark = [r for r in ranked if r["timeofday"] in ("night","dawn/dusk")]
        day = [r for r in ranked if r["timeofday"] == "daytime"]
        n = limit // 2
        chosen = dark[:n] + day[:limit-n]
        ids = {r["image_id"] for r in chosen}
        chosen += [r for r in ranked if r["image_id"] not in ids][:limit-len(chosen)]
        if len(chosen)!=limit:
            raise ValueError(f"Only {len(chosen)} labeled {split} images")
        return {r["image_id"] for r in chosen}
    chosen = {k:choose(k,n) for k,n in (("train",args.train),("val",args.val))}
    stats = Counter()
    manifest = []
    previews = []
    preview_ids=set()
    for ids in chosen.values():
        rng=random.Random(42)
        preview_ids.update(rng.sample(sorted(ids), min(32,len(ids))))
    for source in files:
        for batch in source.iter_batches(batch_size=128, columns=["image_id","image_bytes"]):
            for record in batch.to_pylist():
                image_id=record["image_id"]
                r=rows.get(image_id)
                if r is None or image_id not in chosen.get(r["split"], set()):
                    continue
                split, w, h = r["split"], r["width"], r["height"]
                assert Path(image_id).name==image_id
                name=Path(image_id).stem
                payload=record["image_bytes"]["bytes"]
                image=cv2.imdecode(np.frombuffer(payload,dtype=np.uint8),cv2.IMREAD_COLOR)
                assert image is not None and image.shape[:2]==(h,w),image_id
                imgdir=target/"images"/split
                lbldir=target/"labels"/split
                imgdir.mkdir(parents=True,exist_ok=True)
                lbldir.mkdir(parents=True,exist_ok=True)
                (imgdir/f"{name}.jpg").write_bytes(payload)
                labels=[]
                for cat, box in zip(r["ann_categories"],r["ann_bboxes"],strict=True):
                    if cat not in MAP:
                        continue
                    x,y,u,v=box
                    x,y,u,v=max(0,x),max(0,y),min(w,u),min(h,v)
                    if u<=x or v<=y:
                        stats[split,"invalid_box",cat]+=1
                        continue
                    cid=MAP[cat]
                    labels.append(f"{cid} {(x+u)/(2*w):.8f} {(y+v)/(2*h):.8f} {(u-x)/w:.8f} {(v-y)/h:.8f}")
                    stats[split,"box",cat]+=1
                    if image_id in preview_ids:
                        cv2.rectangle(image,(int(x),int(y)),(int(u),int(v)),(0,220,255),2)
                        cv2.putText(image,cat,(int(x),max(12,int(y)-4)),0,.45,(0,220,255),1)
                (lbldir/f"{name}.txt").write_text("\n".join(labels)+"\n" if labels else "",encoding="utf-8")
                stats[split,"image",r["timeofday"]]+=1
                manifest.append((split,name,r["timeofday"],len(labels),hashlib.sha256(payload).hexdigest()))
                if image_id in preview_ids:
                    thumb=cv2.resize(image,(320,180))
                    cv2.putText(thumb,f"{split} {r['timeofday']} {name}",(5,15),0,.4,(40,255,80),1)
                    previews.append(thumb)
    assert len(manifest)==args.train+args.val
    assert len({x[-1] for x in manifest})==len(manifest),"Duplicate image bytes"
    for i in range(0,len(previews),16):
        tiles=previews[i:i+16]
        tiles += [np.zeros_like(tiles[0])]*(16-len(tiles))
        sheet=np.vstack([np.hstack(tiles[j:j+4]) for j in range(0,16,4)])
        assert cv2.imwrite(str(target/f"audit_{1+i//16}.jpg"),sheet)
    with (target/"manifest.csv").open("w",newline="",encoding="utf-8") as f:
        wr=csv.writer(f)
        wr.writerow(("split","image","timeofday","boxes","sha256"))
        wr.writerows(sorted(manifest))
    (target/"counts.json").write_text(json.dumps({" / ".join(k):v for k,v in sorted(stats.items())},indent=2))
    (target/"dataset.yaml").write_text(f"path: {target.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"+"".join(f"  {i}: {c}\n" for i,c in enumerate(NAMES)),encoding="utf-8")
    print(target,dict(stats),flush=True)


if __name__=="__main__":
    main()

