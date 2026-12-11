"""Compare every-frame and alternating exact-size tiles on public 10 FPS videos."""
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

from analyze_yolo_errors import overlaps
from audit_campusflow_v2_baseline import OUTPUT, ROOT, progress, suppress_by_class
from predict_frozen_campusflow import sha256
from probe_campusflow_v2_small_tiles import infer
from probe_campusflow_v2_temporal import CACHES, reciprocal
from score_frozen_campusflow import accumulate, row_from_counts


def interpolate(left, right):
    return [
        dict(left[i], xyxy=[(a+b)/2 for a,b in zip(left[i]["xyxy"],right[j]["xyxy"],strict=True)],
             conf=.9*min(left[i]["conf"],right[j]["conf"]))
        for i,j in reciprocal(left,right,.35)
        if left[i]["class"] == right[j]["class"]
    ]


def main():
    local = Path(os.environ["LOCALAPPDATA"]) / "CampusFlowMOT"
    checkpoint = ROOT.parents[3] / "yolo26x.pt"
    config = json.loads((ROOT/"campusflow_next/source_transfer/run/frozen_config.json").read_text())
    if sha256(checkpoint) != config["weights_sha256"]:
        raise ValueError("Unexpected weights")
    model = YOLO(str(checkpoint))
    done = 0
    scores = defaultdict(Counter)
    try:
        for folder,label in CACHES.items():
            names = ({"motorcycle"} if label == "motorcycle" else {"car","motorcycle","bus","truck"})
            classes = {i:name for i,name in model.names.items() if name in names}
            sources = defaultdict(dict)
            for line in (OUTPUT/f"{folder}_premerge.jsonl").read_text(encoding="utf8").splitlines():
                frame = json.loads(line)
                sequence,index = frame["frame"].rsplit("_",1)
                sources[sequence][int(index)] = frame
            for sequence,frames in sources.items():
                candidates = {}
                for index in frames:
                    path = (local/"helmet_dataset/yangon_sample"/sequence/f"{index:03d}.jpg"
                            if label == "motorcycle" else local/"vietnam_tracking_public/frames_10fps"/f"vn_{index:06d}.png")
                    image = cv2.imread(str(path))
                    if image is None:
                        raise ValueError(f"Cannot read {path}")
                    candidates[index] = infer(model,image,classes,exact=True)
                    done += 1
                    if done % 20 == 0:
                        progress("Running 10 FPS exact tile cadence",done,467,"cadence.")
                for index, frame in frames.items():
                    base = frame["predictions"]
                    accumulate(frame["truth"],base,scores[folder,"baseline",0])
                    actual = candidates[index]
                    alternating = actual if index % 2 == 0 else []
                    synthetic = (alternating if index % 2 == 0 else
                                 interpolate(candidates.get(index-1,[]),candidates.get(index+1,[])))
                    for variant, pool in (("every",actual),("even",alternating),("even_interpolated",synthetic)):
                        mask = overlaps(pool,base).max(axis=1, initial=0) < .35
                        for threshold in (.25,.35,.50):
                            extra = suppress_by_class(
                                [b for b,ok in zip(pool,mask,strict=True) if ok and b["conf"] >= threshold], .35)
                            accumulate(frame["truth"],base+extra,scores[folder,variant,threshold])
        if done != 467:
            raise ValueError(f"Unexpected temporal coverage {done}")
        rows = [dict(row_from_counts(g,CACHES[g],c),variant=v,threshold=t)
                for (g,v,t),c in sorted(scores.items())]
        (OUTPUT/"dev_tile_cadence_scores.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
        progress("Complete 10 FPS exact tile cadence",done,467,"cadence.")
    except Exception:
        progress("Failed 10 FPS exact tile cadence",done,467,"cadence.")
        raise


if __name__ == "__main__":
    main()
