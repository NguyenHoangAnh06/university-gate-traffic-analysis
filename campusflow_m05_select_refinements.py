"""Compare cached confidence sweeps and temporal truck variants at IoU 0.25."""

import json

import numpy as np

from campusflow_m04_ablation import CLASSES
from campusflow_m05_truck_tracks import params_dict
from campusflow_relabel_eval import DESTINATION, class_and_micro
from kaggle_baselines.runtime import write_json


OUT = DESTINATION / "f1_refinement_025"
TRUCK = CLASSES.index("truck")
KEYS = ("TP", "FP", "FN")


def rate(counts):
    tp, fp, fn = np.moveaxis(counts, -1, 0)
    denom = 2*tp+fp+fn
    return np.divide(2*tp, denom, out=np.zeros(tp.shape), where=denom>0)


def select(aggregate, fixed, *, require_truck_gain):
    choices = []
    options = aggregate
    allowed = np.arange(len(options[2]))
    if require_truck_gain:
        initial = options[2][0]
        good = ((options[2][:, 0] >= initial[0]) & (rate(options[2]) >= rate(initial)))
        allowed = np.flatnonzero(good)
    candidates = (np.arange(len(options[0])), np.arange(len(options[1])), allowed)
    result = .70
    for _ in range(30):
        choices = []
        for rows, allowed_rows in zip(options, candidates, strict=True):
            tp, fp, fn = rows[allowed_rows].T
            utility = 2*tp - result*(2*tp+fp+fn)
            choices.append(int(allowed_rows[utility.argmax()]))
        observed = float(rate(fixed + sum(rows[i] for rows, i in zip(options, choices, strict=True))))
        if abs(observed - result) < 1e-13:
            break
        result = observed
    return tuple(choices)


def class_counts(fixed, tables, parameters):
    counts = fixed.copy()
    for cid, rows, i in zip((0, 1, TRUCK), tables, parameters, strict=True):
        counts[cid] = rows[i]
    return counts


def main():
    patch = json.loads((DESTINATION/"frame_audit/review_xe_tai/ket_qua_cham_lai.json").read_text())
    scores_path = DESTINATION/"score_refinement_025"
    curve = json.loads((scores_path/"summary.json").read_text())
    with np.load(DESTINATION/"truck_temporal/grid_counts.npz", allow_pickle=False) as grid:
        assert grid["ious"][0] == .25
        parameters = grid["params"]
        temporal = {key: grid[key][0] for key in grid.files if key not in ("params","ious")}
    ids = sorted(temporal)
    assert set(ids) == set(curve["per_video_counts"])
    settings = patch["profiles"]["0.25"]["settings"]
    reference_classes = patch["profiles"]["0.25"]["after"]["by_class"]
    reference = np.asarray([[reference_classes[c][m] for m in KEYS] for c in CLASSES])
    threshold_lists = curve["thresholds"]
    class_policies = [[{"confidence": value} for value in group] for group in threshold_lists]
    scores = {v: list(map(np.asarray, values)) for v,values in curve["per_video_counts"].items()}
    lower = scores_path/"low_confidence_full.json"
    if lower.exists():
        low = json.loads(lower.read_text())
        assert low["frames"] == patch["frames"] and low["signature"]["labels_sha256"] == patch["patched_labels_sha256"]
        levels = low["signature"]["confidence"]
        cutoff = levels.index(.020)
        for v in ids:
            extra = np.asarray(low["by_video"][v]["counts"])
            np.testing.assert_array_equal(extra[cutoff], scores[v][0][0])
            scores[v][0] = np.concatenate((extra[:cutoff],scores[v][0]),axis=0)
        threshold_lists[0] = levels[:cutoff]+threshold_lists[0]
        class_policies[0] = [{"confidence": value} for value in levels[:cutoff]] + class_policies[0]
    base_points = (threshold_lists[0].index(.05), threshold_lists[1].index(.11), 0)
    adjacent_path = scores_path/"neighbor_support.json"
    if adjacent_path.exists():
        adjacent = json.loads(adjacent_path.read_text())
        assert adjacent["frames"] == patch["frames"] and adjacent["iou"] == .25
        assert adjacent["labels_sha256"] == patch["patched_labels_sha256"]
        for cid in range(2):
            # Confidence-only settings already appear in the original sweep.
            extra_indices = [i for i,row in enumerate(adjacent["grid"][cid]) if row["support_frames"]]
            class_policies[cid].extend(adjacent["grid"][cid][i] for i in extra_indices)
            for v in ids:
                extra = np.asarray(adjacent["per_video_counts"][v][cid])
                np.testing.assert_array_equal(extra[0], scores[v][cid][base_points[cid]])
                scores[v][cid] = np.concatenate((scores[v][cid],extra[extra_indices]),axis=0)
    tables = {v: (*scores[v], temporal[v]) for v in ids}
    fixed = {}
    for v in ids:
        with np.load(DESTINATION/f"class_thresholds/cache/{v}.npz", allow_pickle=False) as scored:
            old = scored["counts"][0].copy()
        deltas = patch["profiles"]["0.25"]["count_delta_by_video"]
        if v in deltas:
            old += np.array([[deltas[v][name][key] for key in KEYS] for name in CLASSES])
        checks = class_counts(old,tables[v],base_points)
        np.testing.assert_array_equal(checks,old)
        old[[0,1,TRUCK]] = 0
        fixed[v] = old

    def combine(videos):
        f = np.stack([fixed[v] for v in videos]).sum(axis=0)
        h = tuple(np.stack([tables[v][k] for v in videos]).sum(axis=0) for k in range(3))
        return f,h

    def describe(choices):
        return {"pedestrian": class_policies[0][choices[0]],
                "motorcycle": class_policies[1][choices[1]],
                "truck_temporal": params_dict(parameters[choices[2]])}

    constant, records = combine(ids)
    np.testing.assert_array_equal(class_counts(constant,records,base_points), reference)
    unrestricted = select(records, constant.sum(axis=0), require_truck_gain=False)
    joint = select(records, constant.sum(axis=0), require_truck_gain=True)
    # Separate operating point for robust truck gains, evaluated on the same test.
    truck_f1 = rate(records[2])
    eligible = np.flatnonzero(records[2][:,0] >= records[2][0,0])
    best_truck = int(eligible[np.argmax(truck_f1[eligible])])
    only_truck = list(records)
    only_truck[2] = records[2][best_truck:best_truck+1]
    person,motor,_ = select(only_truck, constant.sum(axis=0), require_truck_gain=False)
    truck_focused = person,motor,best_truck
    held = {}
    robust_held = {}
    selected = {}
    robust_selected = {}
    for site in sorted({v.split("_")[0] for v in ids}):
        train = [v for v in ids if v.split("_")[0] != site]
        validation = [v for v in ids if v not in train]
        rest, evidence = combine(train)
        h = select(evidence, rest.sum(axis=0), require_truck_gain=True)
        selected[site] = describe(h)
        # Admit a change only if its contribution to micro F1 is nonnegative
        # in every calibration campus relative to the existing baseline.
        neighborhood = sorted({v.split("_")[0] for v in train})
        folds = [combine([v for v in train if v.startswith(group+"_")])[1] for group in neighborhood]
        robust = []
        for k, initial in enumerate(base_points):
            field = np.stack([per_site[k] for per_site in folds])
            increment = field - field[:, initial:initial+1, :]
            d_tp, d_fp, d_fn = np.moveaxis(increment, -1, 0)
            utility = 2*d_tp - float(rate(reference.sum(axis=0)))*(2*d_tp+d_fp+d_fn)
            good = (utility >= 0).all(axis=0)
            if k == 2:
                good &= d_tp.sum(axis=0) >= 0
            possible = np.flatnonzero(good)
            robust.append(int(possible[utility[:, possible].sum(axis=0).argmax()]))
        robust_selected[site] = describe(robust)
        for v in validation:
            held[v] = class_counts(fixed[v],tables[v],h)
            robust_held[v] = class_counts(fixed[v],tables[v],robust)
    result = {
        "iou": .25, "labels_sha256": patch["patched_labels_sha256"], "frames": patch["frames"],
        "original_per_class_thresholds": settings, "baseline": class_and_micro(reference),
        "candidate_count_by_branch": {"pedestrian": len(records[0]), "motorcycle": len(records[1]),
                                      "truck_temporal": len(records[2])},
        "max_micro_on_same_test": {"settings": describe(unrestricted),
                                   **class_and_micro(class_counts(constant,records,unrestricted))},
        "max_micro_with_truck_gain_on_same_test": {"settings": describe(joint),
                                                  **class_and_micro(class_counts(constant,records,joint))},
        "best_truck_f1_on_same_test": {"settings": describe(truck_focused),
                                       **class_and_micro(class_counts(constant,records,truck_focused))},
        "held_campus": {"settings": selected, **class_and_micro(np.stack(list(held.values())).sum(axis=0))},
        "robust_held_campus": {"settings": robust_selected,
                               **class_and_micro(np.stack(list(robust_held.values())).sum(axis=0))},
        "per_video": {v: {"baseline": class_and_micro(class_counts(fixed[v],tables[v],base_points)),
                          "max_micro_on_same_test": class_and_micro(class_counts(fixed[v],tables[v],unrestricted)),
                          "robust_held_campus": class_and_micro(robust_held[v])} for v in ids},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT/"summary.json", result)
    for key in ("baseline","held_campus","robust_held_campus","max_micro_on_same_test","max_micro_with_truck_gain_on_same_test",
                "best_truck_f1_on_same_test"):
        row=result[key]
        print(key, f"Micro {row['f1']:.8f}", row["by_class"]["truck"], row.get("settings"), flush=True)


if __name__ == "__main__":
    main()
