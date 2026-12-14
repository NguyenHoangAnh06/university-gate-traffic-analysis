"""Sweep class confidence and optional extra NMS on saved ROI detections."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

import analyze_yolo_errors as errors
import evaluate_yolo_default_families as benchmark

OUT = benchmark.PROJECT / "reports/yolo_reviewed25_5class"
PREDS = benchmark.PROJECT / "predictions/default_yolo_v8_v11_v26_m_20261207"
CLASSES = {key: name for key, name in benchmark.CLASSES.items() if name != "bicycle"}
NMS = (None, .30, .40, .50, .60, .70, .80)
MATCH_IOU = .50
SCORE_SCALE = 1_000_000


def match(indices, scores):
    used = set()
    for j in indices:
        for i in scores[j]:
            if i not in used:
                used.add(i)
                yield j
                break


def main():
    videos = json.loads((benchmark.DATASET / "dataset_manifest.json").read_text(encoding="utf-8"))["videos_included"]
    baseline = {r["model"]: r["per_class"] for r in json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))}
    rows = []
    for model, _ in benchmark.MODEL_SPECS:
        totals = np.zeros((len(NMS), len(CLASSES), 2, SCORE_SCALE + 1), dtype=np.int32)
        ref_counts = np.zeros(len(CLASSES), dtype=np.int64)
        for video in videos:
            with (benchmark.DATASET / "labels/roi" / f"{video}.jsonl").open(encoding="utf-8") as gt, (PREDS/model/f"{video}.jsonl").open(encoding="utf-8") as predictions:
                for line_gt, line_pred in zip(gt, predictions, strict=True):
                    a, b = json.loads(line_gt), json.loads(line_pred)
                    assert a["frame_idx"] == b["frame_idx"] and b["video_id"] == video
                    for c, (class_id, name) in enumerate(CLASSES.items()):
                        refs = [d for d in a["detections"] if d["class"] == name]
                        ds = sorted((d for d in b["detections"] if d["class_id"] == class_id), key=lambda d: d["conf"], reverse=True)
                        ref_counts[c] += len(refs)
                        if not ds:
                            continue
                        conf = [d["conf"] for d in ds]
                        keys = np.rint(np.asarray(conf)*SCORE_SCALE).astype(np.int32)
                        overlaps = errors.overlaps(refs, ds).T
                        # With equal IoU, the benchmark prefers the later reference.
                        candidates = []
                        for values in overlaps:
                            ids = np.flatnonzero(values >= MATCH_IOU)
                            candidates.append(sorted(ids, key=lambda i: (values[i], i), reverse=True))
                        boxes = [[x1,y1,x2-x1,y2-y1] for x1,y1,x2,y2 in (d["xyxy"] for d in ds)]
                        for n, cutoff in enumerate(NMS):
                            if cutoff is None:
                                keep = list(range(len(ds)))
                            else:
                                keep = sorted(map(int, cv2.dnn.NMSBoxes(boxes, conf, 0.0, cutoff)))
                            hits = list(match(keep, candidates))
                            np.add.at(totals[n,c,0], keys[keep], 1)
                            np.add.at(totals[n,c,1], keys[hits], 1)
            print(model, video, flush=True)
        for c, (_, name) in enumerate(CLASSES.items()):
            ref = int(ref_counts[c])
            old = baseline[model][name]
            assert ref == old["gt"]
            for n, cutoff in enumerate(NMS):
                count, hit = totals[n,c,:,::-1].cumsum(axis=1)
                i = SCORE_SCALE-250000
                if cutoff is None:
                    assert hit[i] == old["tp_at_iou50_conf_0_25"] and count[i] == old["pred_at_conf_0_25"]
                occupied = np.flatnonzero(totals[n,c,0,::-1])
                scores = 2*hit[occupied]/np.maximum(ref+count[occupied],1)
                best = int(occupied[int(scores.argmax())])
                tp, pred = int(hit[best]), int(count[best])
                rows.append(dict(model=model, detection_class=name, extra_nms_iou=cutoff if cutoff is not None else "off",
                                 matching_iou=MATCH_IOU, conf=(SCORE_SCALE-best)/SCORE_SCALE,
                                 tp=tp, fp=pred-tp, fn=ref-tp, precision=tp/pred, recall=tp/ref,
                                 f1=2*tp/(ref+pred), baseline_f1=old["f1_at_iou50_conf_0_25"]))
        with (OUT/"tuned_confidence_and_extra_nms.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
