import csv
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPORT = Path(__file__).resolve().parent
PROJECT = REPORT.parents[1]
SOURCE = PROJECT / "data" / "final_v268_truck_bus_reviewed_01"
sys.path.insert(0, str(PROJECT / "scripts"))
from assemble_final_data_v268 import active_regions, roi_contains, validate_detection
from publish_truck_reviewed_v268 import apply_edits

with (REPORT / "short_gap_candidates.csv").open() as stream:
    gaps = {int(row["number"]): row for row in csv.DictReader(stream)}
with (REPORT / "next_neu_bus_geometry.csv").open() as stream:
    night = {int(row["frame"]): row for row in csv.DictReader(stream)}
config = json.loads((SOURCE / "roi_config.json").read_text())["videos"]
class_ids = json.loads((SOURCE / "dataset_manifest.json").read_text())["class_ids"]


def xyxy(row):
    return [float(row[k]) for k in ("x1", "y1", "x2", "y2")]


def frame_key(row):
    return row["video"], int(row["frame"])


def regions(video, frame):
    return active_regions(config[video], frame)


# Right edge marked on full-width source frames; glow and road reflection excluded.
right = {
    244: 775, 245: 788, 246: 808, 247: 855, 248: 900, 249: 941, 250: 992,
    251: 1044, 252: 1112, 253: 1150, 254: 1217, 255: 1285, 256: 1351,
    257: 1448, 258: 1555, 259: 1655, 260: 1640, 261: 1648, 262: 1645,
    263: 1619, 264: 1588, 265: 1571, 266: 1540,
    371: 817, 372: 867, 373: 921, 374: 969, 375: 1011, 376: 1075,
    377: 1148, 378: 1205, 379: 1350, 380: 1450, 381: 1570, 382: 1640,
    383: 1657, 384: 1640, 385: 1650, 386: 1660, 387: 1690, 388: 1660,
    1412: 825, 1413: 845, 1414: 862, 1415: 890, 1416: 920,
    1417: 959, 1418: 989, 1419: 1025, 1420: 1065, 1421: 1126,
    1422: 1195, 1423: 1225, 1424: 1300, 1425: 1360, 1426: 1385,
    1427: 1363, 1428: 1340, 1429: 1332, 1430: 1350, 1431: 1360,
    1432: 1390, 1433: 1445,
}
plan = defaultdict(list)


def add(video, frame, action, value, reason, **key):
    plan[video, frame].append(dict(video=video, frame=frame, action=action, value=value, reason=reason, **key))


for f, edge in right.items():
    row = night[f]
    box = xyxy(row)
    box[2] = edge
    box[3] = 1080 if box[3] >= 1066 else box[3]
    if box[2] - float(row["x2"]) <= 20:
        continue
    if roi_contains({"xyxy": box}, regions("neu_001", f)):
        add("neu_001", f, "box", box, "Extend box to the visible right edge of the city bus, excluding headlight flare.", index=int(row["index"]))

# Bounds from the visual gap sheets. Unlisted gaps use the motion-guided bounds
# only where the reviewed image shows the object within those bounds.
corrected = {
    1:[1211,382,1415,531],2:[1185,382,1416,534],3:[1135,463,1429,617],
    4:[1153,498,1490,601],5:[1123,488,1490,600],
    13:[891,626,1080,755],22:[1234,619,1377,730],23:[1259,621,1382,731],
    29:[213,731,407,986],31:[0,612,49.5,780],32:[325,811,1020,1080],
    33:[1888,283,1920,407],
}
partial_car = {1:21,2:15,4:54,7:71,8:45,28:35,31:87,33:49}
targets = defaultdict(dict)
for n,row in gaps.items():
    v,f=frame_key(row)
    targets[v][f]=(n,row)

for v, frames in targets.items():
    with (SOURCE / "labels" / "full" / f"{v}.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            f = record["frame_idx"]
            if f not in frames:
                continue
            n,row=frames[f]
            ds=record["detections"]
            polygons=regions(v,f)
            indices=[i for i,d in enumerate(ds) if roi_contains(d,polygons)]
            box=corrected.get(n,xyxy(row))
            cls,identity=row["class"],int(row["track_id"])
            if n==27:
                add(v,f,"remove",None,"Box is only an in-ROI fragment of bus 183, whose full vehicle box is outside the ROI.",index=36)
            if n in {24,25,26,27,30}:
                # The intact vehicle box for the same ID is already outside ROI.
                if n==30:
                    add(v,f,"remove",None,"Remove redundant in-ROI fragment of truck ID 34, already boxed outside the ROI.",index=117)
                continue
            if not roi_contains({"xyxy":box},polygons):
                print("Review box center outside ROI",n,v,f,box)
                continue
            already=[i for i,d in enumerate(ds) if d.get("track_id")==identity]
            if already:
                raise ValueError(f"Existing track {identity}: {v} {f}")
            extras = []
            if n in partial_car:
                index=partial_car[n]
                full_index=indices[index]
                if n==4:
                    extras.append(indices[56])
            else:
                full_index=None
            if n in {6,7,8}:
                # Existing outside-ROI fragments show parts of the same bus.
                matching=[i for i,d in enumerate(ds) if i not in indices and d["class"] in {"car","truck"} and
                          d["xyxy"][0]<3 and 470<=d["xyxy"][1]<=510 and 565<=d["xyxy"][3]<=640]
                if full_index is None and matching:
                    full_index=matching.pop(0)
                extras.extend(matching)
            reason="Source image confirms the same vehicle between consecutive observations."
            if full_index is None:
                d=dict(class_=cls, raw_label=cls, conf=1.0, xyxy=box, track_id=identity)
                d["class"]=d.pop("class_")
                d["label_source"]="manual_visual_gap_review"
                if box[0]<=0.1 or box[2]>=1919.5 or box[3]>=1079:
                    d["truncated"]=True
                if n in {3,5,9,10,11,12,13,19,20,21,22,23}:
                    d["occluded"]=True
                validate_detection(d, record["width"], record["height"])
                add(v,f,"add",d,reason)
            else:
                current=ds[full_index]
                if current["class"]!=cls:
                    add(v,f,"class",cls,"Existing partial box belongs to the visually confirmed tracked vehicle.",full_index=full_index)
                if current["xyxy"]!=box:
                    add(v,f,"box",box,reason,full_index=full_index)
                add(v,f,"id",identity,reason,full_index=full_index)
            for index in extras:
                add(v,f,"remove",None,"Second partial box on the same vehicle confirmed in the source image.",full_index=index)

with (REPORT / "bus_boxes.csv").open() as stream:
    original = {int(row["box"]): row for row in csv.DictReader(stream)}
passengers = defaultdict(dict)
for n in (1,2,3,4,236,1126,1245,1246,1247):
    row = original[n]
    v,f = frame_key(row)
    passengers[v][f] = xyxy(row)

for v, frames in passengers.items():
    with (SOURCE / "labels" / "roi" / f"{v}.jsonl").open() as stream:
        for line in stream:
            r = json.loads(line)
            f = r["frame_idx"]
            if f not in frames:
                continue
            box = frames[f]
            ds = r["detections"]
            [(i,d)] = [(i,d) for i,d in enumerate(ds) if d["class"]=="bus" and d["xyxy"]==box]
            x1,y1,x2,y2 = box
            area = (x2-x1)*(y2-y1)
            duplicate = False
            for det in ds:
                if det["class"] != "car":
                    continue
                a,b,c,e = det["xyxy"]
                overlap=max(0,min(x2,c)-max(x1,a))*max(0,min(y2,e)-max(y1,b))
                if overlap/(area+(c-a)*(e-b)-overlap)>=.60:
                    duplicate=True
                    break
            add(v,f,"remove" if duplicate else "class",None if duplicate else "car",
                "Passenger van with a visible row of side windows, confirmed in enlarged frame context.",index=i)

# Check every edit against full/ROI correspondence, box dimensions and ID uniqueness.
files=defaultdict(dict)
for (v,f),edits in plan.items():
    files[v][f]=edits
for v, frames in files.items():
    with (SOURCE / "labels" / "full" / f"{v}.jsonl").open() as full, (SOURCE / "labels" / "roi" / f"{v}.jsonl").open() as scoped:
        for a,b in zip(full,scoped,strict=True):
            r=json.loads(a)
            f=r["frame_idx"]
            if f not in frames:
                continue
            ds=r["detections"]
            inds=[i for i,d in enumerate(ds) if roi_contains(d,regions(v,f))]
            assert [ds[i] for i in inds]==json.loads(b)["detections"]
            final=apply_edits(ds,inds,frames[f],io.StringIO(),class_ids)
            for d in final:
                validate_detection(d,r["width"],r["height"])
flat=[e for k in sorted(plan) for e in plan[k]]
print(len(flat),Counter(e["action"] for e in flat),"frames",len(plan))
(REPORT / "refinement_plan.json").write_text(json.dumps(flat,indent=2)+"\n",encoding="utf-8")
