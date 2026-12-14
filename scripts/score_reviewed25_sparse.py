"""Fast equivalent scorer for the reviewed ROI benchmark."""
import numpy as np
from collections import defaultdict
import evaluate_yolo_default_families as m

def evaluate_class(predictions, ground_truth):
    n = sum(map(len, ground_truth.values()))
    groups = defaultdict(list)
    for i, (_, frame, box) in enumerate(predictions):
        if frame in ground_truth:
            groups[frame].append((i, box))
    candidates = {}
    for frame, group in groups.items():
        b = np.asarray([box for _, box in group], float)
        g = np.asarray(ground_truth[frame], float)
        dims = np.maximum(0, np.minimum(b[:, None, 2:], g[:, 2:]) - np.maximum(b[:, None, :2], g[:, :2]))
        inter = dims[:, :, 0] * dims[:, :, 1]
        ba = np.prod(np.maximum(0, b[:, 2:] - b[:, :2]), axis=1)
        ga = np.prod(np.maximum(0, g[:, 2:] - g[:, :2]), axis=1)
        scores = inter / np.maximum(ba[:, None] + ga - inter, 1e-12)
        for j in np.flatnonzero(np.any(scores >= .5, axis=1)):
            pairs = [(float(scores[j, k]), int(k)) for k in np.flatnonzero(scores[j] >= .5)]
            candidates[group[j][0]] = (frame, sorted(pairs, reverse=True))
    order = sorted(range(len(predictions)), key=lambda i: predictions[i][0], reverse=True)
    eligible = [(rank, *candidates[i]) for rank,i in enumerate(order) if i in candidates]
    p = sum(score >= m.DEFAULT_CONF for score,_,_ in predictions)
    ap = {}
    for threshold in m.IOU_THRESHOLDS:
        used = defaultdict(set)
        flags = np.zeros(len(order), dtype=np.int8)
        for rank, frame, pairs in eligible:
            seen = used[frame]
            for iou, k in pairs:
                if iou < threshold:
                    break
                if k not in seen:
                    seen.add(k)
                    flags[rank] = 1
                    break
        ap[f"{threshold:.2f}"] = m.average_precision_from_sorted_tp(flags.tolist(), n)
        if threshold == .5:
            tp = int(flags[:p].sum())
            if order:
                scores = np.asarray([predictions[i][0] for i in order])
                endpoints = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
                hits = flags.cumsum()[endpoints]
                f1 = 2 * hits / (n + endpoints + 1)
                best = int(f1.argmax())
                at = int(endpoints[best])
                t = int(hits[best])
                tuning = dict(conf=float(scores[at]), tp=t, fp=at+1-t, fn=n-t,
                              precision=t/(at+1), recall=t/n if n else 0, f1=float(f1[best]))
            else:
                tuning = dict(conf=None, tp=0, fp=0, fn=n, precision=0, recall=0, f1=0)
    fp, fn = p-tp, n-tp
    return dict(gt=n, pred_at_conf_0_25=p, tp_at_iou50_conf_0_25=tp, fp_at_iou50_conf_0_25=fp, fn_at_iou50_conf_0_25=fn,
                precision_at_iou50_conf_0_25=tp/p if p else 0, recall_at_iou50_conf_0_25=tp/n if n else 0,
                f1_at_iou50_conf_0_25=2*tp/(p+n) if p+n else 0, ap50=ap['0.50'], ap50_95=sum(ap.values())/len(ap), ap_by_iou=ap, tuned_confidence=tuning)

