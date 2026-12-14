"""Apply frozen truck post-processing to V2 and score the final detector."""
import argparse
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image

from inventory_campusflow_test import DATA, OUT
from predict_frozen_campusflow import sha256
from probe_campusflow_truck_corner import candidates, suppressed
from probe_campusflow_truck_track_score import select_truck_indices, tracks
from score_frozen_campusflow import accumulate, row_from_counts

V2_CONFIG = OUT / "micro_f1/v2/campusflow_context_run/frozen_config.json"
FINAL_CONFIG = OUT / "micro_f1/v2/DETECT_FINAL.json"
LOCK = OUT / "campusflow_test_lock.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_clip(input_dir, clip):
    name = clip["video"]
    labels = DATA / "labels/roi" / f"{name}.jsonl"
    if sha256(labels) != clip["label_sha256"]:
        raise ValueError(f"Annotation hash mismatch: {name}")
    with (input_dir / f"{name}.jsonl").open(encoding="utf-8") as a, labels.open(encoding="utf-8") as b:
        records = []
        for i, (prediction, label) in enumerate(zip(a, b, strict=True)):
            prediction, label = json.loads(prediction), json.loads(label)
            if prediction["frame_idx"] != i or label["frame_idx"] != i:
                raise ValueError(f"Frame mismatch: {name}/{i}")
            records.append((prediction["detections"], label["detections"]))
    if len(records) != clip["frames"]:
        raise ValueError(f"Incomplete clip: {name}")
    return zip(*records, strict=True)


def run(input_dir, output):
    config = read(input_dir / "frozen_config.json")
    if config != read(V2_CONFIG):
        raise ValueError("Input predictions must use the checked-in V2 configuration")
    if sha256(LOCK) != config["test_lock_sha256"] or sha256(DATA / "roi_config.json") != config["roi_sha256"]:
        raise ValueError("Benchmark lock or ROI hash mismatch")
    final = read(FINAL_CONFIG)
    params = final["parameters"]
    clips = read(LOCK)["videos"]
    output.mkdir(parents=True, exist_ok=False)
    (output / "frozen_config.json").write_text(json.dumps(
        dict(v2=config, postprocessing=params), indent=2), encoding="utf-8")
    totals = {label: Counter() for label in final["by_class"]}
    report = []
    for index, clip in enumerate(clips, 1):
        name = clip["video"]
        with Image.open(DATA / "frames" / name / "000000.jpg") as im:
            w, h = im.size
        frames, truth = load_clip(input_dir, clip)
        trucks = [[b for b in boxes if b["class"] == "truck" and b["conf"] >= .25]
                  for boxes in frames]
        rejected = suppressed(candidates(trucks, w, h),
                              (params["corner_iou"], params["corner_min_hits"]))
        retained = select_truck_indices(tracks(trucks),
                                        (params["track_median_weight"], params["score_floor"]), rejected)
        counts = {label: Counter() for label in totals}
        with (output / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for i, (boxes, ref) in enumerate(zip(frames, truth, strict=True)):
                selected = [b for b in boxes if b["class"] != "truck"]
                selected.extend(trucks[i][j] for j in retained[i])
                for label, stats in counts.items():
                    accumulate([b for b in ref if b["class"] == label],
                               [b for b in selected if b["class"] == label], stats)
                stream.write(json.dumps(dict(frame_idx=i, detections=selected)) + "\n")
        for label, stats in counts.items():
            totals[label].update(stats)
        report.append(dict(video=name, frames=len(frames), lighting=clip["lighting"],
                           metrics=row_from_counts(name, "all", sum(counts.values(), Counter())),
                           per_class=[row_from_counts(name, label, stats)
                                      for label, stats in counts.items()]))
        now = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec="seconds")
        (output / "PROGRESS.md").write_text(f"# Final detector\n\n{index}/{len(clips)} clips · {now}\n",
                                            encoding="utf-8")
    result = dict(all=row_from_counts("all", "all", sum(totals.values(), Counter())),
                  by_class={label: row_from_counts("all", label, stats) for label, stats in totals.items()})
    (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output / "per_video.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(result["all"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v2_predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.v2_predictions, args.output)
