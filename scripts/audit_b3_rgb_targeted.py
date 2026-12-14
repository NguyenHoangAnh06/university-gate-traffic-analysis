"""Audit targeted R-LiViT RGB frames without waiting for the full ZIP."""
import csv
import io
import json
import random
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from zipfile import ZipFile

import requests
from PIL import Image, ImageDraw

from prepare_b3_rlivit_audit import BYTES, CACHE, ROOT, URL

AUDIT = ROOT/"targeted_audit"


class RangeArchive(io.RawIOBase):
    def __init__(self, cache=()):
        self.position = 0
        self.cache = cache
        self.session = requests.Session()

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0,self.position,BYTES)[whence]+offset
        return self.position

    def fetch(self, start, stop):
        with self.session.get(URL,headers={"Range":f"bytes={start}-{stop-1}"},stream=True,
                              timeout=(15,40)) as response:
            response.raise_for_status()
            expected = f"bytes {start}-{stop-1}/{BYTES}"
            if response.status_code!=206 or response.headers.get("Content-Range")!=expected:
                raise ValueError("Unexpected R-LiViT ZIP range response")
            return response.content

    def read(self, size=-1):
        start = self.position
        stop = min(BYTES,start+size if size>=0 else BYTES)
        if stop<=start:
            return b""
        self.position = stop
        for offset,data in self.cache:
            if offset<=start and stop<=offset+len(data):
                return data[start-offset:stop-offset]
        return self.fetch(start,stop)


def select(rows):
    rng = random.Random(42)
    rng.shuffle(rows)
    groups = defaultdict(list)
    for row in rows:
        if int(row["motorcycle"]):
            groups[row["lighting"],row["location"]].append(row)
    selected = []
    for (lighting,_),group in sorted(groups.items()):
        counts = defaultdict(int)
        limit = 12 if lighting=="night" else 4
        remaining = sorted(group,key=lambda row:int(row["small_motorcycle"])>0,reverse=True)
        for _ in range(min(limit,len(remaining))):
            index = min(range(len(remaining)),key=lambda i:counts[remaining[i]["sequence"]])
            row = remaining.pop(index)
            counts[row["sequence"]] += 1
            selected.append(row)
    return selected


def progress(stage, done, total):
    now = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
    (AUDIT/"AUDIT_PROGRESS.md").write_text(
        f"# B3 · Audit ảnh RGB có xe máy\n\n{stage} · {done}/{total} frame · {now}\n\n"
        "[Log chạy](stdout.log) · [Log lỗi](stderr.log)\n",encoding="utf-8")


def render(root, row, image):
    boxes = []
    for item in root.findall("object"):
        label = item.findtext("name")
        if label in ("person","motorcycle"):
            xyxy = [int(item.findtext("bndbox/"+k)) for k in ("xmin","ymin","xmax","ymax")]
            if xyxy[2]>xyxy[0] and xyxy[3]>xyxy[1]:
                boxes.append((label,xyxy))
    def rank(box):
        x,y,u,v = box
        area = (u-x)*(v-y)
        return area>=32**2,abs(area-32**2)
    target = min((b for label,b in boxes if label=="motorcycle"),key=rank)
    x,y,u,v = target
    span = max(160,round(1.5*(u-x)),round(2.25*(v-y)))
    span = min(image.width,span)
    height = round(span*.60)
    left = max(0,min(round((x+u-span)/2),image.width-span))
    top = max(0,min(round((y+v-height)/2),image.height-height))
    tile = image.crop((left,top,left+span,top+height)).resize((400,240))
    draw = ImageDraw.Draw(tile)
    for label,(x,y,u,v) in boxes:
        if u<=left or x>=left+span or v<=top or y>=top+height:
            continue
        draw.rectangle(((x-left)*400/span,(y-top)*240/height,(u-left)*400/span,(v-top)*240/height),
                       outline="#54ff80" if label=="person" else "#ffd34a",width=2)
    return tile,dict(**row,motorcycle_box=target)


def main():
    with (ROOT/"early_rgb_manifest.csv").open(encoding="utf-8-sig",newline="") as stream:
        selected = select(list(csv.DictReader(stream)))
    total = len(selected)
    done = 0
    progress("Đang mở chỉ mục ZIP",done,total)
    try:
        archive = CACHE/"R-LiViT_RGB-T.zip"
        reader = RangeArchive()
        using_local = archive.exists()
        with ZipFile(archive if using_local else reader) as bundle:
            archives = {r["rgb"]:bundle.getinfo(r["rgb"]) for r in selected}
            cache = ()
            if not using_local:
                labels = [bundle.getinfo(r["xml"]) for r in selected]
                start = min(i.header_offset for i in labels)
                stop = max(i.header_offset+i.compress_size+1024 for i in labels)
                cache = ((bundle.start_dir,reader.fetch(bundle.start_dir,BYTES)),)
                reader.cache = ((start,reader.fetch(start,stop)),)
            annotations = [ET.fromstring(bundle.read(r["xml"])) for r in selected]

        def build(pair):
            row,annotation = pair
            member = archives[row["rgb"]]
            if using_local:
                access = archive
            else:
                access = RangeArchive(cache)
                start = member.header_offset
                stop = min(BYTES,start+member.compress_size+1024)
                access.cache = (*cache,(start,access.fetch(start,stop)))
            with ZipFile(access) as source:
                image = Image.open(io.BytesIO(source.read(member))).convert("RGB")
            return render(annotation,row,image)

        with ThreadPoolExecutor(max_workers=6) as pool:
            pairs = []
            for tile,row in pool.map(build,zip(selected,annotations,strict=True)):
                done += 1
                pairs.append((tile,row))
                progress("Đang đọc và vẽ box RGB",done,total)
        for start in range(0,total,12):
            group = pairs[start:start+12]
            canvas = Image.new("RGB",(1200,((len(group)+2)//3)*259),(17,23,34))
            draw = ImageDraw.Draw(canvas)
            for idx,(tile,row) in enumerate(group):
                x,y = idx%3*400,idx//3*259
                canvas.paste(tile,(x,y+19))
                draw.text((x+4,y+2),f"{row['lighting']} loc {row['location']} {row['rgb'].split('rgb/')[-1]}",
                          fill="white")
            canvas.save(AUDIT/f"sheet_{start//12+1:02d}.jpg",quality=88)
        (AUDIT/"samples.json").write_text(json.dumps([row for _,row in pairs],indent=2),encoding="utf-8")
        progress("Đã xuất ảnh · chờ rà nhãn",done,total)
    except Exception:
        progress("Dừng do lỗi",done,total)
        raise


if __name__ == "__main__":
    main()
