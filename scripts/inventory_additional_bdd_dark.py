"""Inventory additional dark BDD validation rows disjoint from the pilot."""
import csv,json,os
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT=Path(os.environ["LOCALAPPDATA"])/"CampusFlowMOT/bdd100k"
OUT=Path(__file__).resolve().parents[1]/"reports/finetune_bdd_pilot"
FIELDS=["image_id","split","timeofday","ann_categories","ann_bboxes","is_duplicate"]


def main():
    with (ROOT/"pilot_4096_512/manifest.csv").open(encoding="utf-8-sig") as stream:
        pilot={r["image"] for r in csv.DictReader(stream)}
    dark=[]
    by_shard=Counter()
    seen=set()
    for n in (8,9):
        path=ROOT/f"enriched-{n}.parquet"
        if not path.is_file():
            continue
        for r in pq.ParquetFile(path).read(columns=FIELDS).to_pylist():
            name=Path(r["image_id"]).stem
            if r["split"]!="val" or r["timeofday"] not in ("night","dawn/dusk") or r["is_duplicate"] or name in pilot or name in seen:
                continue
            seen.add(name)
            categories=Counter()
            for c,(x,y,u,v) in zip(r["ann_categories"] or [],r["ann_bboxes"] or [],strict=True):
                if (u-x)*(v-y)<1024:
                    categories[c]+=1
            dark.append(dict(shard=n,image_id=r["image_id"],timeofday=r["timeofday"],small_person=categories["person"]+categories["rider"],
                             small_motorcycle=categories["motor"]+categories["motorcycle"]))
            by_shard[n]+=1
    assert not (seen & pilot)
    dark.sort(key=lambda row:(-row["small_motorcycle"],-row["small_person"],row["image_id"]))
    if not dark:
        raise RuntimeError("No unused BDD validation images found.")
    with (OUT/"bdd_additional_dark_val.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=dark[0])
        writer.writeheader()
        writer.writerows(dark)
    report=dict(images=len(dark),shards=dict(by_shard),small_person=sum(r["small_person"] for r in dark),
                small_motorcycle=sum(r["small_motorcycle"] for r in dark),grain="image ID; camera independence unverified")
    (OUT/"bdd_additional_dark_val_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report)


if __name__=="__main__":
    main()
