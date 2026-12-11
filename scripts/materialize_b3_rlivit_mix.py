"""Build an equal-budget BDD/R-LiViT mix and a held-out RGB dev set."""
import argparse
import csv
import hashlib
import json
import os
import random
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from prepare_b3_rlivit_audit import CACHE, MD5, ROOT
from prepare_c2_sampler import SOURCE

NAMES = ("person","motorcycle","car","bus","truck")
DEST = SOURCE.with_name("pilot_bdd_rlivit_4096")
SOURCE_LIGHT = {"daytime":"day","night":"night"}


def read_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def choose_samples(bdd, rgb, max_per_light):
    rng = random.Random(42)
    changes = {}
    for light in ("day","night"):
        source = [row for row in rgb if row["lighting"] == light]
        candidates = [row for row in bdd if SOURCE_LIGHT.get(row["timeofday"]) == light]
        rng.shuffle(source)
        rng.shuffle(candidates)
        # Keep as many BDD motorcycle, bus and truck examples as possible.
        def rarity(row):
            text = (SOURCE/"labels/train"/f"{row['image']}.txt").read_text()
            classes = Counter(int(line.split()[0]) for line in text.splitlines() if line.strip())
            return classes[1],classes[3]+classes[4]
        candidates.sort(key=rarity)
        source.sort(key=lambda r:(int(r["small_motorcycle"])>0,int(r["motorcycle"])>0),reverse=True)
        n = min(max_per_light,len(candidates),len(source))
        changes.update((a["image"],b) for a,b in zip(candidates[:n],source[:n],strict=True))
    return changes


def link(src,dst):
    if dst.exists():
        if not os.path.samefile(src,dst):
            raise ValueError(f"Destination already links to a different file: {dst}")
    else:
        os.link(src,dst)


def export_rgb(bundle,row,images,labels):
    stem = row["sequence"]+"_"+Path(row["rgb"]).stem
    anno = ET.fromstring(bundle.read(row["xml"]))
    width,height = (float(anno.findtext("size/"+key)) for key in ("width","height"))
    output = []
    for item in anno.findall("object"):
        name = item.findtext("name")
        if name not in NAMES:
            continue
        x,y,u,v = (float(item.findtext("bndbox/"+key)) for key in ("xmin","ymin","xmax","ymax"))
        x,u = max(0,x),min(width,u)
        y,v = max(0,y),min(height,v)
        if u>x and v>y:
            values = ((x+u)/(2*width),(y+v)/(2*height),(u-x)/width,(v-y)/height)
            output.append(f"{NAMES.index(name)} "+" ".join(f"{value:.8f}" for value in values))
    (images/f"{stem}.png").write_bytes(bundle.read(row["rgb"]))
    (labels/f"{stem}.txt").write_text("\n".join(output),encoding="utf-8")
    return stem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-per-light",type=int,default=512)
    parser.add_argument("--exclude-frames",type=Path,help="Optional text file of rejected RGB paths from the box audit")
    parser.add_argument("--rgb-manifest",type=Path,default=ROOT/"rgb_manifest.csv",
                        help="Use early XML inventory with --dry-run")
    parser.add_argument("--dry-run",action="store_true")
    args = parser.parse_args()
    if args.max_per_light<1:
        parser.error("--max-per-light must be positive")
    lock = json.loads((ROOT/"split_lock.json").read_text())
    if not args.dry_run and args.rgb_manifest != ROOT/"rgb_manifest.csv":
        parser.error("Full materialization uses the verified archive manifest")
    rows = read_rows(args.rgb_manifest)
    exclusions = set(args.exclude_frames.read_text().splitlines()) if args.exclude_frames else set()
    if exclusions-{row["rgb"] for row in rows}:
        raise ValueError("Audit exclusion list has unknown RGB paths")
    train_locations = set(lock["train_locations"])
    dev_locations = set(lock["dev_locations"])
    if train_locations & dev_locations:
        raise ValueError("Train/dev camera overlap")
    source = [r for r in rows if r["location"] in train_locations and r["rgb"] not in exclusions]
    dev = [r for r in rows if r["location"] in dev_locations and r["rgb"] not in exclusions]
    bdd = read_rows(SOURCE/"manifest.csv")
    train = [r for r in bdd if r["split"]=="train"]
    val = [r for r in bdd if r["split"]=="val"]
    changes = choose_samples(train,source,args.max_per_light)
    if set(r["sequence"] for r in dev)&set(r["sequence"] for r in changes.values()):
        raise ValueError("R-LiViT sequence overlap")
    report = dict(dataset=str(DEST/"dataset.yaml"),dev_images=str(DEST/"images/dev"),
                  train_slots=len(train),bdd_val_images=len(val),
                  source_manifest_sha256=hashlib.sha256(args.rgb_manifest.read_bytes()).hexdigest(),
                  replacements=dict(Counter(r["lighting"] for r in changes.values())),
                  replacement_small_motorcycle_boxes={
                      light:sum(int(r["small_motorcycle"]) for r in changes.values() if r["lighting"]==light)
                      for light in ("day","night")},
                  dev_frames=dict(Counter(r["lighting"] for r in dev)),
                  excluded_rgb_frames=sorted(exclusions),archive_md5=MD5,
                  rlivit_protocol="Custom location split; official sequence split is recorded for provenance only",
                  seed=42,dev_locations=sorted(dev_locations))
    print(json.dumps(report,indent=2),flush=True)
    if args.dry_run:
        return
    for role in ("train","val","dev"):
        for kind in ("images","labels"):
            (DEST/kind/role).mkdir(parents=True,exist_ok=True)
    archive = CACHE/"R-LiViT_RGB-T.zip"
    with ZipFile(archive) as bundle, (ROOT/"mixed_train_manifest.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("bdd_slot","source","rgb","lighting","location","sequence"))
        for row in bdd:
            role,key = row["split"],row["image"]
            chosen = changes.get(key) if role=="train" else None
            if chosen:
                file = export_rgb(bundle,chosen,DEST/"images/train",DEST/"labels/train")
                writer.writerow((key,"R-LiViT",file+".png",chosen["lighting"],chosen["location"],chosen["sequence"]))
            else:
                for kind,ext in (("images",".jpg"),("labels",".txt")):
                    link(SOURCE/kind/role/(key+ext),DEST/kind/role/(key+ext))
                if role=="train":
                    writer.writerow((key,"BDD100K",key+".jpg",row["timeofday"],"",""))
        for row in dev:
            export_rgb(bundle,row,DEST/"images/dev",DEST/"labels/dev")
    for role,expected in (("train",len(train)),("val",len(val)),("dev",len(dev))):
        stems = {p.stem for p in (DEST/"images"/role).iterdir()}
        labels = {p.stem for p in (DEST/"labels"/role).glob("*.txt")}
        if stems != labels or len(stems)!=expected:
            raise ValueError(f"Unexpected {role} image/label pairing or count: {len(stems)} of {expected}")
    base = f"path: {json.dumps(DEST.as_posix())}\ntrain: images/train\nnames: {json.dumps(NAMES)}\n"
    (DEST/"dataset.yaml").write_text(base+"val: images/val\n",encoding="utf-8")
    for light in ("day","night"):
        files = [DEST/"images/dev"/(r["sequence"]+"_"+Path(r["rgb"]).name)
                 for r in dev if r["lighting"]==light]
        (DEST/f"dev_{light}.txt").write_text("\n".join(p.as_posix() for p in files)+"\n",encoding="utf-8")
        (DEST/f"dev_{light}.yaml").write_text(base+f"val: dev_{light}.txt\n",encoding="utf-8")
    (ROOT/"materialized.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
