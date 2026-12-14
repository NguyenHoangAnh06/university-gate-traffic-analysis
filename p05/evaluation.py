"""Five-class AP with project-specific Ignore protection and COCO-style interpolation."""

import numpy as np

from detection_data.sources import CLASSES

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
AREA_RANGES = ((0, float("inf")), (0, 32**2), (32**2, 96**2), (96**2, float("inf")))


def area(boxes):
    return np.maximum(boxes[..., 2:] - boxes[..., :2], 0).prod(axis=-1)


def iou(predictions, gt):
    low = np.maximum(predictions[:, None, :2], gt[None, :, :2])
    high = np.minimum(predictions[:, None, 2:], gt[None, :, 2:])
    intersection = np.maximum(high - low, 0).prod(axis=-1)
    union = area(predictions)[:, None] + area(gt)[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def union_ioa(box, regions):
    """Area of the intersection with a rectangular union, divided by prediction area."""
    if area(box) == 0:
        return 0.0
    low = np.maximum(box[:2], regions[:, :2])
    high = np.minimum(box[2:], regions[:, 2:])
    valid = (high > low).all(axis=1)
    low, high = low[valid], high[valid]
    edges = np.unique(np.concatenate((low[:, 0], high[:, 0])))
    covered = 0.0
    for left, right in zip(edges, edges[1:]):
        active = (low[:, 0] <= left) & (high[:, 0] >= right)
        length, end = 0.0, -float("inf")
        for top, bottom in sorted(zip(low[active, 1], high[active, 1])):
            length += max(0.0, bottom - max(top, end))
            end = max(end, bottom)
        covered += (right - left) * length
    return covered / area(box)


def image_record(prediction, boxes, labels, regions, max_detections):
    """Convert one CPU prediction and its source-coordinate GT to cached match inputs."""
    regions = np.asarray(regions, dtype=np.float64).reshape(-1, 4)
    regions = regions[(regions[:, 2:] > regions[:, :2]).all(axis=1)]
    p_box = np.asarray(prediction["boxes"], dtype=np.float64).reshape(-1, 4)
    p_cls = np.asarray(prediction["labels"], dtype=np.int64)
    p_score = np.asarray(prediction["scores"], dtype=np.float64)
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    labels = np.asarray(labels, dtype=np.int64)
    if not ((0 <= labels).all() and (labels < len(CLASSES)).all() and
            (0 <= p_cls).all() and (p_cls < len(CLASSES)).all()):
        raise ValueError("Evaluator labels must be in 0–4")
    order = np.argsort(-p_score, kind="stable")[:max_detections]
    p_box, p_cls, p_score = p_box[order], p_cls[order], p_score[order]
    overlaps = iou(p_box, boxes)
    maximum = overlaps.max(axis=1, initial=0)
    covered = np.array([len(regions) > 0 and union_ioa(box, regions) >= 0.5 for box in p_box], dtype=bool)
    return {"has_ignore": bool(len(regions)), "classes": [
        (p_score[p_cls == cls], area(p_box[p_cls == cls]), area(boxes[labels == cls]),
         overlaps[np.ix_(p_cls == cls, labels == cls)], maximum[p_cls == cls], covered[p_cls == cls])
        for cls in range(len(CLASSES))]}


def match_image(prepared, threshold, limits):
    scores, p_area, g_area, overlaps, any_iou, covered = prepared
    low, high = limits
    valid_gt = (g_area >= low) & (g_area < high)
    detected = np.zeros(len(g_area), dtype=bool)
    neutral = (covered & (any_iou < threshold)) | (p_area < low) | (p_area >= high)
    labels = -neutral.astype(np.int8)
    hits = overlaps >= threshold
    for index in np.flatnonzero(hits.any(axis=1)):
        candidates = overlaps[index]
        eligible = np.flatnonzero(hits[index] & ~detected)
        if eligible.size:
            in_range = eligible[valid_gt[eligible]]
            choices = in_range if in_range.size else eligible
            # Last equal-IoU candidate in GT order reproduces COCO's stable match loop.
            best = choices[len(choices) - 1 - candidates[choices[::-1]].argmax()]
            detected[best] = True
            labels[index] = 1 if valid_gt[best] else -1
    return scores, labels, int(valid_gt.sum())


def interpolated_ap(scores, labels, ground_truth):
    if ground_truth == 0:
        return None
    labels = labels[np.argsort(-scores, kind="stable")]
    labels = labels[labels >= 0]
    true_positive = (labels == 1).cumsum()
    recall = true_positive / ground_truth
    precision = true_positive / np.arange(1, len(labels) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, np.linspace(0, 1, 101))
    return float(np.append(envelope, 0)[indices].mean())


def evaluate_subset(records, operating_score):
    results = {}
    per_class = {}
    totals = np.zeros(3, dtype=np.int64)  # TP, FP, GT at IoU 0.5
    for area_index, limits in enumerate(AREA_RANGES):
        matrix = np.full((len(CLASSES), len(IOU_THRESHOLDS)), np.nan)
        for cls, name in enumerate(CLASSES):
            for step, threshold in enumerate(IOU_THRESHOLDS):
                if not records:
                    continue
                scored, matched, counts = zip(*(match_image(row["classes"][cls], threshold, limits) for row in records))
                scores, labels = np.concatenate(scored), np.concatenate(matched)
                ground_truth = sum(counts)
                ap = interpolated_ap(scores, labels, ground_truth)
                if ap is not None:
                    matrix[cls, step] = ap
                if area_index == 0 and step == 0:
                    above = scores >= operating_score
                    totals += ((above & (labels == 1)).sum(), (above & (labels == 0)).sum(), ground_truth)
            if area_index == 0:
                per_class[name] = mean_valid(matrix[cls])
        key = ("mAP50_95", "AP_small", "AP_medium", "AP_large")[area_index]
        results[key] = mean_valid(matrix)
        if area_index == 0:
            results.update(mAP50=mean_valid(matrix[:, 0]), AP75=mean_valid(matrix[:, 5]))
    tp, fp, gt = map(int, totals)
    return dict(results, AP_by_class=per_class, precision=tp / (tp + fp) if tp + fp else 0.0,
                recall=tp / gt if gt else None, TP=tp, FP=fp, FN=gt - tp, images=len(records))


def mean_valid(values):
    keep = values[~np.isnan(values)]
    return float(keep.mean()) if keep.size else None


def evaluate(records, operating_score, *, report_ignore_subsets=True):
    ordered = [records[key] for key in sorted(records)]
    results = {"all": evaluate_subset(ordered, operating_score)}
    if report_ignore_subsets:
        results.update(with_ignore=evaluate_subset([row for row in ordered if row["has_ignore"]], operating_score),
                       without_ignore=evaluate_subset([row for row in ordered if not row["has_ignore"]], operating_score))
    return results
