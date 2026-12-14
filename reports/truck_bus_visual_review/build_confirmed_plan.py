import csv
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPORT = Path(__file__).resolve().parent
PROJECT = REPORT.parents[1]
SOURCE = PROJECT / "data" / "final_v268_truck_rechecked"
sys.path.insert(0, str(PROJECT / "scripts"))
from assemble_final_data_v268 import active_regions, roi_contains
from publish_truck_reviewed_v268 import apply_edits

with (REPORT / "bus_boxes.csv").open() as file:
    bus = {int(r["box"]): r for r in csv.DictReader(file)}
plan = json.loads((REPORT / "confirmed_batch_01.json").read_text())
roi = json.loads((SOURCE / "roi_config.json").read_text())["videos"]
rows = {}


def get(video):
    if video not in rows:
        with (SOURCE / "labels" / "roi" / f"{video}.jsonl").open() as file:
            rows[video] = {r["frame_idx"]: r["detections"] for line in file if (r := json.loads(line))}
    return rows[video]


def op(video, frame, index, action, value, reason):
    plan.append(dict(video=video, frame=frame, index=index, action=action, value=value, reason=reason))


def ref(number):
    row = bus[number]
    return row["video"], int(row["frame"]), int(row["index"])


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return overlap / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap)


for n in [446,447,448,463,494,496,500,521,524,526,542,543,648,741,744,748,*range(781,794)]:
    op(*ref(n), "remove", None, "False bus detection over fixed gate or roadside sign.")
for n in [426,428,431,433,435,479,482,497,499,504,563,566,567,569,578,607,627,629,804,1138]:
    op(*ref(n), "remove", None, "Same-frame extra fragment of the main tracked city bus.")
for n, identity in [(442,69),(443,69),(444,69),(582,141),(583,141),(584,141),(585,141),(586,141),
                    (598,183),(613,183),(1123,9),(1124,9),(1141,39),(1242,328),(1243,328),(1244,328)]:
    v, f, i = ref(n)
    action, value = ("remove", None) if any(d.get("track_id") == identity for d in get(v)[f]) else ("id", identity)
    op(v, f, i, action, value, "Same bus in the reviewed neighboring frames.")
for n, identity in [(445,418), *((n,34) for n in range(878,890))]:
    v, f, i = ref(n)
    if any(d.get("track_id") == identity for d in get(v)[f]):
        op(v,f,i,"remove",None,"Extra bus-class box on the same already tracked cargo vehicle.")
    else:
        op(v,f,i,"class","truck","Visually confirmed cargo vehicle incorrectly tagged bus.")
        op(v,f,i,"id",identity,"Continues the verified truck track in neighboring frames.")
passenger = [*range(98,108),588,590,591,592,794,795,890,891,892,947,
             *[n for n in range(1006,1065) if bus[n]["track_id"]=="742"]]
for n in passenger:
    v, f, i = ref(n)
    ds = get(v)[f]
    duplicate = any(c["class"]=="car" and iou(c["xyxy"],ds[i]["xyxy"])>=.55 for c in ds)
    op(v,f,i,"remove" if duplicate else "class",None if duplicate else "car",
       "Identifiable passenger van or SUV. Preserve an existing car box for the same vehicle.")
for f in range(334,359):
    for i, d in enumerate(get("huce_002")[f]):
        if d["class"]=="truck" and d.get("track_id")==100:
            op("huce_002",f,i,"class","car","Windowed Ha Son passenger shuttle marked XE TRUNG CHUYEN.")
        if d["class"]=="car" and d.get("track_id")==482 and f in (334,335):
            op("huce_002",f,i,"remove",None,"Second, smaller box on the same passenger shuttle as ID 100.")

right=[72,210,306,420,548,685,830,978,1125,1328,1545,1762,1868,1920,1920,1920,1920,1920,1920,1920,1920,1920,1920,1920,1920,1920]
left =[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,128,270,420,556,720,886,1065,1255,1452,1633,1802]
top  =[550,480,465,448,433,431,425,418,414,409,405,402,399,396,397,399,402,405,409,412,416,420,425,432,441,467]
for f, (x1, y1, x2) in enumerate(zip(left,top,right,strict=True), start=1545):
    v = "huce_003"
    candidates=[(i,d) for i,d in enumerate(get(v)[f]) if d["class"]=="bus"]
    if not candidates:
        continue
    i, keep = max(candidates,key=lambda x:(x[1].get("track_id")==27,float(x[1]["conf"])))
    box=[x1,y1,x2,1080]
    if not roi_contains({"xyxy":box},active_regions(roi[v],f)):
        print("Corrected center falls outside ROI", f, box)
        continue
    op(v,f,i,"box",box,"Manually bound the visible GrabFood city bus from calibrated source frames.")
    if keep.get("track_id")!=27:
        op(v,f,i,"id",27,"One continuous green city-bus track.")
    for k, _ in candidates:
        if k!=i:
            op(v,f,k,"remove",None,"Duplicate partial box on the same GrabFood city bus.")

for frame, bottom in {1214: 972, 1216: 989, 1219: 1038, 1220: 1065, 1221: 1080}.items():
    [(index, detection)] = [
        (i, d) for i, d in enumerate(get("neu_002")[frame])
        if d["class"] == "truck" and d.get("track_id") == 105732
    ]
    op("neu_002", frame, index, "box", [*detection["xyxy"][:3], bottom],
       "Extend the lower edge to the visible front wheel of the cargo tricycle, using the source-pixel scale.")

# A target ID may already exist on a detection in the full frame outside the ROI.
# Preserve those ambiguous links for review rather than forcing an ID collision.
pending = defaultdict(lambda: defaultdict(list))
for e in plan:
    pending[e["video"]][e["frame"]].append(e)
checked=[]
deferred=[]
for v, by_frame in pending.items():
    with (SOURCE / "labels" / "full" / f"{v}.jsonl").open() as file:
        for line in file:
            r=json.loads(line)
            f=r["frame_idx"]
            if f not in by_frame:
                continue
            ds=r["detections"]
            inds=[i for i,d in enumerate(ds) if roi_contains(d,active_regions(roi[v],f))]
            assert [ds[i] for i in inds]==get(v)[f]
            edits=by_frame[f]
            removed={inds[e["index"]] for e in edits if e["action"]=="remove"}
            approved=[]
            for e in edits:
                if e["action"]=="id" and any(
                    i != inds[e["index"]] and i not in removed and d.get("track_id")==e["value"]
                    for i,d in enumerate(ds)
                ):
                    deferred.append(e)
                else:
                    approved.append(e)
            apply_edits(ds,inds,approved,io.StringIO(),{"car":3,"truck":5,"bus":4})
            checked.extend(approved)
checked.sort(key=lambda e:(e["video"],e["frame"],e["index"],e["action"]=="id"))
print(len(checked),Counter(e["action"] for e in checked),"ID links deferred:",len(deferred))
(REPORT / "confirmed_batch_02.json").write_text(json.dumps(checked,indent=2)+"\n",encoding="utf-8")
(REPORT / "deferred_id_links.json").write_text(json.dumps(deferred,indent=2)+"\n",encoding="utf-8")
