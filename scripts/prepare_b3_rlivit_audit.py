"""Download the pinned R-LiViT RGB-T release and audit its 2D RGB labels."""
import csv
import hashlib
import io
import json
import os
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zipfile import ZipFile

import requests
from PIL import Image, ImageDraw

from inventory_campusflow_test import OUT

ROOT = OUT/"b3_rlivit"
CACHE = Path(os.environ["LOCALAPPDATA"])/"CampusFlowMOT/rlivit"
URL = "https://zenodo.org/records/16356714/files/R-LiViT_RGB-T.zip"
BYTES = 3798751628
MD5 = "88e3db20698705017e4f06e4bbb2dde6"
PREFIX = "R-LiViT_RGB-T/"
COLORS = {"person":"#62ff7a","motorcycle":"#ffd154","car":"#ff6464",
          "bus":"#b99cff","truck":"#ff884d","bicycle":"#6ee1ff"}


def status(stage):
    now = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
    text = f"# B3 · R-LiViT RGB\n\n{stage} · {now}\n\n[Log chạy](stdout.log) · [Log lỗi](stderr.log)\n"
    temp = ROOT/"B3_PROGRESS.tmp"
    temp.write_text(text,encoding="utf-8")
    for retry in range(8):
        try:
            temp.replace(ROOT/"B3_PROGRESS.md")
            return
        except PermissionError:
            if retry == 7:
                raise
            time.sleep(.15)


def download():
    CACHE.mkdir(parents=True,exist_ok=True)
    archive = CACHE/"R-LiViT_RGB-T.zip"
    part = archive.with_suffix(".partial")
    if not archive.exists():
        for attempt in range(5):
            offset = part.stat().st_size if part.exists() else 0
            if offset == BYTES:
                break
            if offset > BYTES:
                raise ValueError("Partial archive is larger than expected")
            status(f"Đang tải · {offset:,}/{BYTES:,} byte")
            try:
                headers = {"Range":f"bytes={offset}-","Accept-Encoding":"identity"}
                with requests.get(URL,headers=headers,stream=True,timeout=(20,60)) as response:
                    response.raise_for_status()
                    if response.status_code == 206:
                        if response.headers.get("Content-Range") != f"bytes {offset}-{BYTES-1}/{BYTES}":
                            raise ValueError("Unexpected Content-Range for R-LiViT")
                    elif offset or response.status_code != 200:
                        raise ValueError("Server did not accept the requested download range")
                    updated = time.monotonic()
                    with part.open("ab") as stream:
                        for data in response.iter_content(2**20):
                            stream.write(data)
                            offset += len(data)
                            if time.monotonic()-updated >= 5:
                                status(f"Đang tải · {offset:,}/{BYTES:,} byte ({100*offset/BYTES:.1f}%)")
                                updated = time.monotonic()
                    if offset != BYTES:
                        raise IOError(f"Incomplete archive: {offset}/{BYTES} bytes")
                    break
            except (requests.RequestException,OSError) as error:
                print(f"Download attempt {attempt+1}: {error}",flush=True)
                if attempt == 4:
                    raise
                time.sleep(3)
    path = archive if archive.exists() else part
    if path.stat().st_size != BYTES:
        raise ValueError("Unexpected archive length")
    status(f"Đang kiểm tra MD5 · {BYTES:,}/{BYTES:,} byte")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream,"md5").hexdigest() != MD5:
            raise ValueError("Zenodo archive MD5 mismatch")
    if path == part:
        part.replace(archive)
    return archive


def audit(archive):
    with ZipFile(archive) as bundle:
        seqs = ET.fromstring(bundle.read(PREFIX+"sequences.xml")).findall("sequence")
        meta = {s.findtext("rgbt_seq_id"):(s.findtext("location"),s.findtext("daytime")) for s in seqs}
        names = set(bundle.namelist())
        labels = sorted(n for n in names if n.startswith(PREFIX+"annotations/") and n.endswith(".xml"))
        split = {seq.strip().zfill(3):name for name in ("train","test")
                 for seq in bundle.read(PREFIX+name+".txt").decode().splitlines() if seq.strip()}
        stats = defaultdict(Counter)
        samples = defaultdict(list)
        with (ROOT/"rgb_manifest.csv").open("w",encoding="utf-8-sig",newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("location","lighting","sequence","released_split","rgb","xml","person","motorcycle",
                             "small_person","small_motorcycle","car","bus","truck","bicycle"))
            for index,name in enumerate(labels,1):
                annotation = ET.fromstring(bundle.read(name))
                seq = annotation.findtext("sequence")
                rgb = name.replace("/annotations/","/rgb/").removesuffix(".xml")+".png"
                if rgb not in names:
                    raise ValueError(f"Missing RGB frame: {rgb}")
                location,light = meta[seq]
                counts,small,boxes = Counter(),Counter(),[]
                for item in annotation.findall("object"):
                    category = item.findtext("name")
                    coords = tuple(float(item.findtext("bndbox/"+k)) for k in ("xmin","ymin","xmax","ymax"))
                    x,y,u,v = coords
                    if x>=u or y>=v:
                        continue
                    counts[category] += 1
                    small[category] += (u-x)*(v-y)<32**2
                    boxes.append((category,coords))
                stats[location,light].update(counts)
                stats[location,light].update(frames=1,small_person=small["person"],
                                             small_motorcycle=small["motorcycle"])
                writer.writerow((location,light,seq,split[seq],rgb,name,counts["person"],counts["motorcycle"],
                                 small["person"],small["motorcycle"],*(counts[k] for k in ("car","bus","truck","bicycle"))))
                if counts["motorcycle"]:
                    samples[light,seq].append((small["motorcycle"],location,rgb,boxes))
                if index % 200 == 0:
                    status(f"Đang kiểm kê XML · {index}/{len(labels)} frame")
        selected = []
        for light in ("night","day"):
            choices = [max(entries,key=lambda s:s[0]) for (lighting,_),entries in samples.items() if lighting==light]
            selected.extend((light,*item) for item in sorted(choices,key=lambda s:s[0],reverse=True)[:24])
        for start in range(0,len(selected),12):
            group = selected[start:start+12]
            canvas = Image.new("RGB",(1440,((len(group)+2)//3)*285))
            for i,(light,_,location,rgb,boxes) in enumerate(group):
                image = Image.open(io.BytesIO(bundle.read(rgb))).convert("RGB")
                width,height = image.size
                image.thumbnail((480,258))
                draw = ImageDraw.Draw(image)
                for category,(x,y,u,v) in boxes:
                    if category in COLORS:
                        draw.rectangle((x*image.width/width,y*image.height/height,
                                        u*image.width/width,v*image.height/height),outline=COLORS[category])
                draw.text((5,5),f"{light} loc {location} {rgb.removeprefix(PREFIX)}",fill="white",
                          stroke_width=2,stroke_fill="black")
                canvas.paste(image,(i%3*480,i//3*285))
            canvas.save(ROOT/f"motorcycle_audit_{start//12+1}.jpg",quality=90)
            status(f"Đang xuất ảnh kiểm tra · {start+len(group)}/{len(selected)} mẫu")
    report = dict(source=URL,archive_md5=MD5,frames=len(labels),audit_images=len(selected),
                  by_location_light={f"{location}/{light}":counts
                                     for (location,light),counts in sorted(stats.items())})
    (ROOT/"inventory.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    status(f"Kiểm kê xong · {len(labels)} frame và {len(selected)} ảnh đối chiếu · đang chờ rà box")


if __name__ == "__main__":
    try:
        audit(download())
    except Exception:
        status("Dừng do lỗi · xem stderr.log")
        raise
