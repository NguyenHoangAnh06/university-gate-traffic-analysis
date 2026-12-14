"""Score AP on the final retained detector boxes, pooled and per benchmark clip."""
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from benchmark_tracking import CLASSES, digest, write
from inventory_campusflow_test import DATA, OUT
from score_reviewed25_sparse import evaluate_class


def ap(predictions, truth):
    result = evaluate_class(predictions, truth)
    return {key: result[key] for key in ("ap50", "ap50_95")}


def mean_ap(classes):
    return {metric: sum(values[key] for values in classes.values()) / len(classes)
            for metric, key in (("map50", "ap50"), ("map50_95", "ap50_95"))}


def main():
    root = Path(__file__).resolve().parents[1] / "reports/tracking"
    cache = root / "detect_final"
    lock = json.loads((root / "baselines/inputs.lock.json").read_bytes())
    benchmark = OUT / "campusflow_test_lock.json"
    if digest(benchmark) != lock["benchmark"] or digest(cache / "frozen_config.json") != lock["detector_config"]:
        raise ValueError("Frozen detector or benchmark configuration mismatch")
    clips = json.loads(benchmark.read_bytes())["videos"]
    if len(clips) != 11 or {clip["video"] for clip in clips} != set(lock["clips"]):
        raise ValueError("Expected the 11 frozen benchmark clips")
    for clip in clips:
        name = clip["video"]
        if digest(cache / f"{name}.jsonl") != lock["clips"][name] or digest(DATA / "labels/roi" / f"{name}.jsonl") != clip["label_sha256"]:
            raise ValueError(f"Frozen input mismatch: {name}")
    per_clip = {clip["video"]: {} for clip in clips}
    pooled = {}
    progress = root / "FINAL_DETECT_AP_PROGRESS.md"
    for idx, cls in enumerate(CLASSES, 1):
        progress.write_text(f"# Detection AP\n\nRunning {cls} ({idx - 1}/{len(CLASSES)} classes complete) · "
                            f"{datetime.now().astimezone().isoformat()}\n\n[Log](final_detect_ap.log)\n", encoding="utf-8")
        combined_pred, combined_truth = [], {}
        for clip in clips:
            name = clip["video"]
            predictions, truth = [], defaultdict(list)
            with (
                (cache / f"{name}.jsonl").open(encoding="utf-8") as pred,
                (DATA / "labels/roi" / f"{name}.jsonl").open(encoding="utf-8") as ref,
            ):
                for frame, (p, r) in enumerate(zip(pred, ref, strict=True)):
                    p, r = json.loads(p), json.loads(r)
                    if p["frame_idx"] != frame or r["frame_idx"] != frame:
                        raise ValueError(f"Frame mismatch at {name}/{frame}")
                    key = (name, frame)
                    predictions.extend((box["conf"], key, box["xyxy"]) for box in p["detections"] if box["class"] == cls)
                    for box in r["detections"]:
                        if box["class"] == cls:
                            truth[key].append(box["xyxy"])
            if truth:
                per_clip[name][cls] = ap(predictions, truth)
            combined_pred.extend(predictions)
            combined_truth.update(truth)
        pooled[cls] = ap(combined_pred, combined_truth)
        print(cls, pooled[cls], flush=True)
    write(cache / "final_retained_ap.json", {
        "scope": "AP computed only over retained final detector boxes; pooled over benchmark clips",
        "all": mean_ap(pooled), "by_class": pooled,
        "by_clip": {clip: {**mean_ap(classes), "supported_classes": len(classes)} for clip, classes in per_clip.items()},
    })
    progress.write_text(f"# Detection AP\n\nComplete · {len(CLASSES)}/{len(CLASSES)} classes · "
                        f"{datetime.now().astimezone().isoformat()}\n\n[Result](detect_final/final_retained_ap.json)\n", encoding="utf-8")


if __name__ == "__main__":
    main()
