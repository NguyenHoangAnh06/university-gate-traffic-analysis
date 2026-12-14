"""Memory-bounded HOTA equivalent to TrackEval on the frozen frame matches."""
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix


def sparse_hota(metric, data):
    if not data["num_gt_dets"] or not data["num_tracker_dets"]:
        return metric.eval_sequence(data)
    gt_count = np.bincount(np.concatenate(data["gt_ids"]), minlength=data["num_gt_ids"])
    pred_count = np.bincount(np.concatenate(data["tracker_ids"]), minlength=data["num_tracker_ids"])
    frames = list(zip(data["gt_ids"], data["tracker_ids"], data["similarity_scores"], strict=True))
    pi, pj, pv = [], [], []
    eps = np.finfo(float).eps
    for gt, pred, sim in frames:
        a, b = np.nonzero(sim)
        den = sim.sum(axis=0)[b] + sim.sum(axis=1)[a] - sim[a, b]
        keep = den > eps
        pi.extend(gt[a[keep]])
        pj.extend(pred[b[keep]])
        pv.extend(sim[a[keep], b[keep]] / den[keep])
    alignment = coo_matrix((pv, (pi, pj)), shape=(len(gt_count), len(pred_count))).tocsr().tocoo()
    alignment.data /= gt_count[alignment.row] + pred_count[alignment.col] - alignment.data
    alignment = alignment.tocsr()
    levels = metric.array_labels
    result = {field: np.zeros(len(levels)) for field in metric.integer_array_fields + metric.float_array_fields}
    result.update({field: 0.0 for field in metric.float_fields})
    pair_hist = defaultdict(lambda: np.zeros(len(levels), dtype=int))
    counts_by_level = np.zeros(len(levels))
    similarity_by_level = np.zeros(len(levels))
    for gt, pred, sim in frames:
        if not len(gt) or not len(pred):
            continue
        weights = alignment[gt][:, pred].toarray() * sim
        a, b = linear_sum_assignment(-weights)
        matched = sim[a, b]
        bins = np.searchsorted(levels - eps, matched, side="right") - 1
        for left, right, score, level in zip(gt[a], pred[b], matched, bins, strict=True):
            if level >= 0:
                pair_hist[left, right][level] += 1
                counts_by_level[level] += 1
                similarity_by_level[level] += score
    result["HOTA_TP"] = np.cumsum(counts_by_level[::-1])[::-1]
    result["LocA"] = np.cumsum(similarity_by_level[::-1])[::-1]
    result["HOTA_FN"] = data["num_gt_dets"] - result["HOTA_TP"]
    result["HOTA_FP"] = data["num_tracker_dets"] - result["HOTA_TP"]
    if pair_hist:
        a, b = zip(*pair_hist)
        n = np.cumsum(np.asarray(list(pair_hist.values()), dtype=float)[:, ::-1], axis=1)[:, ::-1]
        gt, pred = gt_count[list(a), None], pred_count[list(b), None]
        tp = result["HOTA_TP"].clip(min=1)
        result["AssA"] = np.sum(n*n/(gt+pred-n), axis=0)/tp
        result["AssRe"] = np.sum(n*n/gt, axis=0)/tp
        result["AssPr"] = np.sum(n*n/pred, axis=0)/tp
    result["LocA"] = result["LocA"].clip(min=1e-10) / result["HOTA_TP"].clip(min=1e-10)
    return metric._compute_final_fields(result)

