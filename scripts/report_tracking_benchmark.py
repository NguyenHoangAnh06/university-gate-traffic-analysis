"""Export baseline metrics and replayable examples of ID switches and short tracks."""
import argparse
import csv
import json
from collections import Counter, defaultdict
import sys
from pathlib import Path

import cv2
import numpy as np

from benchmark_tracking import CLASSES, iou, matches, ratio, write


def audit(reference, predictions, method, clip):
    previous = {}
    lengths = Counter()
    first = {}
    events = []
    for idx, (ref, pred) in enumerate(zip(reference, predictions, strict=True)):
        for cls in CLASSES:
            target = [box for box in ref["detections"] if box["class"] == cls and box.get("track_id") is not None
                      and box["track_id"] >= 0]
            boxes = [box for box in pred["detections"] if box["class"] == cls]
            for box in boxes:
                key = cls, box["track_id"]
                lengths[key] += 1
                first.setdefault(key, idx)
            for a, b in matches(iou(target, boxes), .5):
                key = cls, target[a]["track_id"]
                tracker_id = boxes[b]["track_id"]
                if key in previous:
                    prior_frame, prior_id = previous[key]
                    gap = idx-prior_frame-1
                    if tracker_id != prior_id or gap:
                        events.append([method, clip, cls, "changed_id" if tracker_id != prior_id else "recovered",
                                       idx, gap, key[1], prior_id, tracker_id])
                previous[key] = idx, tracker_id
    for (cls, track_id), number in lengths.items():
        if track_id >= 0 and number <= 5:
            events.append([method, clip, cls, "short_track", first[cls, track_id], 0, "", "", track_id])
    return events


def load(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def overlay(dataset, prediction, clip, frame, output):
    sample = sorted(set(range(max(0, frame-20), min(len(prediction), frame+21))))
    video = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 10, (960, 540))
    if not video.isOpened():
        raise RuntimeError("Could not open overlay video writer")
    try:
        for idx in sample:
            path = dataset / "frames" / clip / f"{idx:06d}.jpg"
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Could not decode {path}")
            sx, sy = 960/image.shape[1], 540/image.shape[0]
            image = cv2.resize(image, (960, 540))
            for row in prediction[idx]["detections"]:
                idx_id = row["track_id"]
                x1, y1, x2, y2 = (round(v*s) for v, s in zip(row["xyxy"], (sx, sy, sx, sy)))
                color = tuple(80+abs(idx_id)*k % 175 for k in (37, 73, 113))
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
                cv2.putText(image, str(idx_id) if idx_id >= 0 else "?", (x1, max(10, y1-2)),
                            cv2.FONT_HERSHEY_SIMPLEX, .34, color, 1)
            cv2.putText(image, f"{clip} | frame {idx}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .65, (255,255,255), 2)
            video.write(image)
    finally:
        video.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--examples", action="store_true")
    parser.add_argument("--trackeval", type=Path)
    args = parser.parse_args()
    if args.trackeval:
        sys.path.insert(0, str(args.trackeval.resolve()))
        from trackeval.metrics import HOTA
        hota = HOTA()
    dataset = Path(__file__).resolve().parents[1] / "data/final_v268_truck_bus_reviewed_25"
    run = args.run
    events, metrics = [], []
    support = defaultdict(Counter)
    rendered = set()
    hota_groups = defaultdict(dict)
    for report in sorted(run.glob("*/*.metrics.json")):
        method, clip = report.parent.name, report.name.split(".")[0]
        data = json.loads(report.read_bytes())
        predictions = load(report.parent / f"{clip}.jsonl")
        reference = load(dataset / "labels/roi" / f"{clip}.jsonl")
        found = audit(reference, predictions, method, clip)
        events.extend(found)
        for cls, row in data["classes"].items():
            counts = {key: row[key] for key in ("IDTP", "IDFN", "IDFP")}
            group = dict(method=method, clip=clip, lighting=data["lighting"], category=cls)
            metrics.append(dict(**group, **counts, **ratio(counts), IDSW=row["CLEAR"]["IDSW"],
                                fragments=row["CLEAR"]["Frag"], MOTA=row["CLEAR"]["MOTA"],
                                HOTA=np.mean(row["HOTA"]["HOTA"]) if row["HOTA"] else "",
                                AssA=np.mean(row["HOTA"]["AssA"]) if row["HOTA"] else "",
                                DetA=np.mean(row["HOTA"]["DetA"]) if row["HOTA"] else "",
                                ignored=row["ignored"], tracker_fps=data["frames"]/data["seconds_tracking"]))
            for subset in ("all", data["lighting"]):
                if row["HOTA"] is not None:
                    hota_groups[method, subset, cls][clip] = {
                        key: np.asarray(val) if isinstance(val, list) else val for key, val in row["HOTA"].items()
                    }
                for category in ("all", cls):
                    support[method, subset, category].update(counts)
        example = max((e for e in found if e[3] == "changed_id"), key=lambda e: e[5], default=None)
        if args.examples and example and (method, data["lighting"]) not in rendered:
            overlay(dataset, predictions, clip, example[4], run / f"{method}_{clip}_example.mp4")
            rendered.add((method, data["lighting"]))
    if not metrics:
        raise ValueError("No completed run metrics found")
    with (run / "metrics_by_clip_class.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    with (run / "failure_events.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "clip", "class", "event", "frame", "gap_frames", "reference_id",
                         "previous_id", "current_id"])
        writer.writerows(events)
    if args.trackeval:
        combined = defaultdict(dict)
        hota_rows = []
        for (method, lighting, category), sequences in sorted(hota_groups.items()):
            values = hota.combine_sequences(sequences)
            combined[method, lighting][category] = values
            hota_rows.append(dict(method=method, lighting=lighting, category=category,
                                  clips=len(sequences), HOTA=float(np.mean(values["HOTA"])),
                                  DetA=float(np.mean(values["DetA"])), AssA=float(np.mean(values["AssA"]))))
        for (method, lighting), classes in sorted(combined.items()):
            values = hota.combine_classes_class_averaged(classes, ignore_empty_classes=True)
            hota_rows.append(dict(method=method, lighting=lighting, category="macro",
                                  classes=len(classes), HOTA=float(np.mean(values["HOTA"])),
                                  DetA=float(np.mean(values["DetA"])), AssA=float(np.mean(values["AssA"]))))
        write(run / "grouped_hota.json", hota_rows)
    write(run / "grouped_identity.json", [dict(method=m, lighting=l, category=c, **stats, **ratio(stats))
                                          for (m, l, c), stats in sorted(support.items())])


if __name__ == "__main__":
    main()

