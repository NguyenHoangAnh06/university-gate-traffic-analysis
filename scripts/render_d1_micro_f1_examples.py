"""Render examples of D1 1280 recoveries versus the paired D1 reference."""
import json

import numpy as np

import analyze_yolo_errors as visual
from probe_d1_micro_f1_thresholds import REPORT
from score_frozen_campusflow import box_size


def main():
    run = REPORT / "campusflow_1280"
    visual.OUT = run
    (run / "examples").mkdir(exist_ok=True)
    clips = json.loads((run / "per_video.json").read_text())
    evaluated = REPORT.parent / "d1_far_crop_all11" / "ranked"
    examples = []
    for clip in clips:
        video = clip["video"]
        used = set()
        with (visual.benchmark.DATASET / "labels/roi" / f"{video}.jsonl").open(encoding="utf-8") as refs, (
            evaluated / f"{video}.jsonl"
        ).open(encoding="utf-8") as old, (run / f"{video}.jsonl").open(encoding="utf-8") as new:
            for r, a, b in zip(refs, old, new, strict=True):
                ref, prior, candidate = map(json.loads, (r, a, b))
                index = ref["frame_idx"]
                if not index == prior["frame_idx"] == candidate["frame_idx"]:
                    raise ValueError(f"Frame mismatch for {video}/{index}")
                if index % 25:
                    continue
                for label in ("person", "motorcycle"):
                    if label in used:
                        continue
                    gt = [d for d in ref["detections"] if d["class"] == label and box_size(d) == "medium"]
                    old_boxes = [d for d in prior["detections"] if d["class"] == label and d["conf"] >= .25]
                    new_boxes = [d for d in candidate["detections"] if d["class"] == label]
                    available = visual.overlaps(gt, old_boxes).max(axis=1, initial=0)
                    scores = visual.overlaps(gt, new_boxes)
                    hits = np.argwhere((available[:, None] < .5) & (scores >= .65))
                    if not hits.size:
                        continue
                    i, j = hits[0]
                    name = visual.save_example("D1_1280", video, index, f"recovered_{label}", gt[i], new_boxes[j])
                    examples.append(dict(video=video, frame=index, label=label,
                                         iou=float(scores[i, j]), image=f"examples/{name}"))
                    used.add(label)
                if len(used) == 2:
                    break
    if len({row["image"] for row in examples}) != len(examples):
        raise ValueError("Example image naming collision")
    (run / "examples.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
