"""Test a shared car/truck tracker while preserving detector class labels."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import ultralytics
from ultralytics.cfg import get_cfg
from ultralytics.engine.results import Boxes
from ultralytics.trackers import BOTSORT

from benchmark_tracking import identity, ratio, score_input, write
from report_tracking_benchmark import load

VEHICLES = ("car", "truck")


def replay(rows, size):
    cfg = get_cfg(str(Path(ultralytics.__file__).parent/"cfg/trackers/botsort.yaml"))
    cfg.gmc_method = "none"
    cfg.with_reid = False
    tracker = BOTSORT(cfg)
    outputs = []
    last_class = {}
    transitions = Counter()
    for idx,row in enumerate(rows):
        boxes = [b for b in row["detections"] if b["class"] in VEHICLES]
        matrix = np.asarray([[*b["xyxy"],b["conf"],VEHICLES.index(b["class"])]
                             for b in boxes],dtype=np.float32).reshape(-1,6)
        tracks = tracker.update(Boxes(matrix,size))
        ids = {int(t[-1]):int(t[4]) for t in tracks}
        if len(ids)!=len(tracks) or any(not 0<=i<len(boxes) for i in ids):
            raise ValueError(f"Invalid association index at frame {idx}")
        output = []
        for j, box in enumerate(boxes):
            tid = ids.get(j, -(idx*1000000+j+1))
            if tid >= 0:
                category=box["class"]
                previous=last_class.get(tid)
                if previous is not None and previous!=category:
                    transitions[f"{previous}_to_{category}"]+=1
                last_class[tid]=category
            output.append(dict(box,track_id=tid))
        if len({b["track_id"] for b in output})!=len(output):
            raise ValueError(f"Duplicate identity at frame {idx}")
        outputs.append(output)
    return outputs,transitions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    labels=Path(__file__).resolve().parents[1]/"data/final_v268_truck_bus_reviewed_25/labels/roi"
    totals={name:{cls:Counter() for cls in VEHICLES} for name in ("baseline","shared")}
    clips={}
    for path in sorted(args.baseline.glob("*.metrics.json")):
        clip=path.name.split(".")[0]
        ref,rows=(load(folder/f"{clip}.jsonl") for folder in (labels,args.baseline))
        if [r["frame_idx"] for r in ref]!=[r["frame_idx"] for r in rows]:
            raise ValueError(f"Frame mismatch: {clip}")
        new,transitions=replay(rows,(ref[0]["height"],ref[0]["width"]))
        base=__import__("json").loads(path.read_bytes())["classes"]
        report={}
        for cls in VEHICLES:
            before={k:base[cls][k] for k in ("IDTP","IDFP","IDFN")}
            after=identity(score_input([[x for x in row["detections"] if x["class"]==cls] for row in ref],
                                       [[x for x in row if x["class"]==cls] for row in new])[0])
            if before["IDTP"]+before["IDFP"]!=after["IDTP"]+after["IDFP"]:
                raise ValueError(f"Changed box count at {clip}/{cls}")
            totals["baseline"][cls].update(before)
            totals["shared"][cls].update(after)
            report[cls]=dict(baseline=ratio(before),shared=ratio(after))
        clips[clip]=dict(classes=report,transitions=transitions)
        print(clip,transitions,flush=True)
    if len(clips)!=11:
        raise ValueError("Expected 11 clips")
    write(args.output,dict(scope="exploratory shared ID only; no detector relabeling",
        totals={method:{cls:dict(**values,**ratio(values)) for cls,values in counts.items()}
                for method,counts in totals.items()},clips=clips))


if __name__=="__main__":
    main()
