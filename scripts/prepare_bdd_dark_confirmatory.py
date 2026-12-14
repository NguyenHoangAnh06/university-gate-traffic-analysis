"""Build a disjoint BDD dark validation slice from the additional inventory."""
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

from prepare_bdd100k_pilot import MAP, NAMES, ROOT

OUT = Path(__file__).resolve().parents[1]/"reports/finetune_bdd_pilot"
DST = ROOT/"additional_dark_val_512"


def main():
    with (OUT/"bdd_additional_dark_val.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    with (ROOT/"pilot_4096_512/manifest.csv").open(encoding="utf-8-sig") as f:
        previous=list(csv.DictReader(f))
    pilot_hashes={r["sha256"] for r in previous}
    pilot_ids={r["image"] for r in previous}
    rng=random.Random(53)
    mandatory=[r for r in rows if int(r["small_motorcycle"])>0]
    rest=[r for r in rows if not int(r["small_motorcycle"])]
    rng.shuffle(rest)
    rest.sort(key=lambda r:bool(int(r["small_person"])),reverse=True)
    target_ids={r["image_id"] for r in mandatory+rest[:512-len(mandatory)]}
    assert len(target_ids)==512 and not ({Path(n).stem for n in target_ids}&pilot_ids)
    images=DST/"images/val"
    labels=DST/"labels/val"
    images.mkdir(parents=True,exist_ok=True)
    labels.mkdir(parents=True,exist_ok=True)
    support=Counter()
    hashes=set()
    actual=[]
    fields=["image_id","split","timeofday","ann_categories","ann_bboxes","width","height","image_bytes"]
    for shard in (8,9):
        p=pq.ParquetFile(ROOT/f"enriched-{shard}.parquet")
        for batch in p.iter_batches(batch_size=128,columns=fields):
            for r in batch.to_pylist():
                if r["image_id"] not in target_ids:
                    continue
                name=Path(r["image_id"]).stem
                assert r["split"]=="val" and r["timeofday"] in {"night","dawn/dusk"}
                raw=r["image_bytes"]["bytes"]
                digest=hashlib.sha256(raw).hexdigest()
                if digest in hashes or digest in pilot_hashes:
                    raise ValueError(f"Duplicate image pixels in comparison sets: {name}")
                hashes.add(digest)
                image=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR)
                h,w=image.shape[:2]
                assert (w,h)==(r["width"],r["height"])
                lines=[]
                for category, (x,y,u,v) in zip(r["ann_categories"],r["ann_bboxes"],strict=True):
                    if category not in MAP:
                        continue
                    x,y,u,v=max(0,x),max(0,y),min(w,u),min(h,v)
                    if u<=x or v<=y:
                        continue
                    cid=MAP[category]
                    lines.append(f"{cid} {(x+u)/(2*w):.8f} {(y+v)/(2*h):.8f} {(u-x)/w:.8f} {(v-y)/h:.8f}")
                    support[NAMES[cid],"small" if (u-x)*(v-y)<1024 else "other"]+=1
                (images/f"{name}.jpg").write_bytes(raw)
                (labels/f"{name}.txt").write_text("\n".join(lines)+"\n" if lines else "",encoding="utf-8")
                actual.append((name,r["timeofday"],len(lines),digest))
    assert len(actual)==512
    (DST/"val_dark.txt").write_text("".join(f"./images/val/{name}.jpg\n" for name,*_ in sorted(actual)),encoding="utf-8")
    (DST/"dataset.yaml").write_text(f"path: {DST.as_posix()}\ntrain: images/val\nval: images/val\nnames: {json.dumps(NAMES)}\n",encoding="utf-8")
    with (OUT/"bdd_dark_confirmatory_manifest.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("image","timeofday","boxes","sha256"))
        writer.writerows(sorted(actual))
    report=dict(images=len(actual),time_of_day=dict(Counter(r[1] for r in actual)),
                support={c:{s:support[c,s] for s in ("small","other")} for c in NAMES},
                selection="additional original BDD validation, enriched for small person/motorcycle, held out by image ID and image SHA256",
                purpose="check selected thresholds without recalibration; no physical camera split guarantee")
    (OUT/"bdd_dark_confirmatory_support.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report,flush=True)


if __name__=="__main__":
    main()
