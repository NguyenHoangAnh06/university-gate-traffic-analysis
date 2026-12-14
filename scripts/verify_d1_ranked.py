"""Verify D1 ranked outputs preserve the locked 0.25 operating point."""
import argparse
import json
from collections import Counter

from inventory_campusflow_test import OUT


def box_key(box):
    return box["class_id"], box["conf"], tuple(box["xyxy"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="*")
    args = parser.parse_args()
    folder = OUT/"d1_far_crop_all11"
    a0 = OUT/"campusflow_final_predictions/a0_960_exploratory"
    lock = json.loads((OUT/"campusflow_test_lock.json").read_text())
    counts = {v["video"]:v["frames"] for v in lock["videos"]}
    result = {}
    for video in args.videos or counts:
        frames = kept = below = 0
        with (a0/f"{video}.jsonl").open(encoding="utf-8") as baselines, \
                (folder/f"{video}.jsonl").open(encoding="utf-8") as earlier, \
                (folder/"ranked"/f"{video}.jsonl").open(encoding="utf-8") as reruns:
            for a,b,c in zip(baselines,earlier,reruns,strict=True):
                baseline,old,new = map(json.loads,(a,b,c))
                frame = old["frame_idx"]
                if frame != baseline["frame_idx"] or frame != new["frame_idx"] or new["video_id"] != video:
                    raise ValueError(f"Frame alignment mismatch {video}/{frame}")
                expected = Counter(map(box_key,baseline["operating_detections"]+old["added"]))
                actual = Counter(box_key(d) for d in new["detections"] if d["conf"] >= .25)
                if expected != actual:
                    raise ValueError(f"Operating boxes differ {video}/{frame}: "
                                     f"missing={sum((expected-actual).values())}, "
                                     f"extra={sum((actual-expected).values())}")
                frames += 1
                kept += actual.total()
                below += len(new["detections"])-actual.total()
        if frames != counts[video]:
            raise ValueError(f"Expected {counts[video]} frames in {video}, found {frames}")
        result[video] = dict(frames=frames,operating_boxes=kept,below_025=below)
        print(video,result[video],flush=True)
    (folder/"ranked"/"operating_point_audit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
