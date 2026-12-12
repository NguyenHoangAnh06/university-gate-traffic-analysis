"""Compare the original M05 profiles with the new five-class operating points."""

import argparse
import json

import numpy as np

from campusflow_m04_ablation import CLASSES
from campusflow_m05_score_tiles import EVAL_IOU, utility
from campusflow_m05_select_refinements import rate, select
from campusflow_m05_tiled_inference import OUT
from campusflow_relabel_eval import class_and_micro
from kaggle_baselines.runtime import write_json


KEYS = ("TP", "FP", "FN")


def unpack(result):
    return np.asarray([[result["by_class"][name][key] for key in KEYS] for name in CLASSES])


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def read_experiment(name, reference, *, tile_rules=None, include_holdout=True):
    report = load(name + ".json")
    assert report["frames"] == reference["frames"] and report["labels_sha256"] == reference["labels_sha256"]
    assert tuple(report["evaluation_ious"]) == EVAL_IOU
    policy = [dict(experiment=name, parameters=row) for row in report["parameters"]]
    counts = {video: np.asarray(rows) for video, rows in report["per_video"].items()}
    if tile_rules is not None:
        policy = [[{**p, "tile_fusion": tile_rules[cid]} for p in policy] for cid in range(2)]
    else:
        policy = [policy, policy]
    if "verification" in report:
        policy = [[{**p, "verification": report["verification"][cid]} for p in policy[cid]] for cid in range(2)]
    return counts, policy, include_holdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("cached", "full"))
    args = parser.parse_args()
    baseline = load("../f1_refinement_025/summary.json")
    strict = load("../f1_refinement_025/strict_050.json")["refined"]
    old = baseline["max_micro_on_same_test"]
    old_truck = baseline["best_truck_f1_on_same_test"]
    votes = load("truck_votes.json")
    assert votes["frames"] == baseline["frames"] and votes["labels_sha256"] == baseline["labels_sha256"]
    vote_video = {video: np.asarray(results) for video, results in votes["per_video"].items()}
    votes_total = np.sum(list(vote_video.values()), axis=0)
    np.testing.assert_array_equal(votes_total[:, 1], np.stack((unpack(old)[4], unpack(strict)[4])))
    np.testing.assert_array_equal(votes_total[0, 2], unpack(old_truck)[4])
    videos = tuple(sorted(vote_video))
    fixed_video = {v: unpack(baseline["per_video"][v]["max_micro_on_same_test"]) for v in videos}
    for v in videos:
        np.testing.assert_array_equal(fixed_video[v][4], vote_video[v][0, 1])
        fixed_video[v][[0, 1, 4]] = 0
    fixed_all = np.stack((unpack(old), unpack(strict)))
    fixed_all[:, [0, 1, 4]] = 0
    np.testing.assert_array_equal(fixed_all[0], np.sum(list(fixed_video.values()), axis=0))
    arms = [read_experiment("gap_whole", baseline)]
    if args.phase == "full":
        tiles = load("tiles_full.json")
        chosen = [tiles["parameters"][i] for i in tiles["best"]]
        arms.append(read_experiment("tiles_full", baseline))
        for name in ("tile_verification_full", "gap_tiled", "gap_verified"):
            if (OUT / (name + ".json")).is_file():
                arms.append(read_experiment(name, baseline, tile_rules=chosen, include_holdout=False))
    for counts, _, _ in arms:
        assert set(counts) == set(videos)
    candidate_counts = [len(p[0]) for _, p, _ in arms]
    global_counts = tuple(np.concatenate([np.sum([d[v][:, cid] for v in videos], axis=0)
                                          for d, _, _ in arms], axis=1) for cid in range(2)) + (votes_total,)
    policies = tuple(sum([p[cid] for _, p, _ in arms], []) for cid in range(2)) + (votes["policies"],)

    def report(chosen_indices):
        a, b, c = chosen_indices
        now = fixed_all.copy()
        now[:, 0] = global_counts[0][:, a]
        now[:, 1] = global_counts[1][:, b]
        now[:, 4] = votes_total[:, c]
        by_video = {}
        for v in videos:
            one = fixed_video[v].copy()
            for cid, index in enumerate((a, b)):
                one[cid] = np.concatenate([d[v][0, cid] for d, _, _ in arms])[index]
            one[4] = vote_video[v][0, c]
            by_video[v] = one
        np.testing.assert_array_equal(np.sum(list(by_video.values()), axis=0), now[0])
        return {"settings": {CLASSES[cid]: policies[k][int(i)] for k, (cid, i) in
                             enumerate(zip((0, 1, 4), chosen_indices, strict=True))},
                "by_evaluation_iou": {str(iou): class_and_micro(now[k]) for k, iou in enumerate(EVAL_IOU)},
                "by_video_iou_025": {v: class_and_micro(d) for v, d in by_video.items()}}

    options = tuple(x[0] for x in global_counts)
    best = select(options, fixed_all[0].sum(axis=0), require_truck_gain=False)
    truck_index = int(rate(options[2]).argmax())
    a, b, _ = select((*options[:2], options[2][truck_index:truck_index + 1]), fixed_all[0].sum(axis=0),
                     require_truck_gain=False)
    alternatives = {}
    pos = 0
    for (_, configs, _), count in zip(arms, candidate_counts, strict=True):
        c = pos + count
        a_arm, b_arm, truck_arm = select((options[0][pos:c], options[1][pos:c], options[2]),
                                        fixed_all[0].sum(axis=0), require_truck_gain=False)
        alternatives[configs[0][0]["experiment"]] = report((pos + a_arm, pos + b_arm, truck_arm))
        pos = c

    # Only direct variants that do not depend on test-selected fusion are eligible here.
    held_arms = [(d, p) for d, p, eligible in arms if eligible]
    held = {}
    held_conservative = {}
    held_rate_guard = {}
    guarded_truck = {}
    for v, rows in vote_video.items():
        predicted = rows[0, :, :2].sum(axis=1)
        reference = predicted[1]
        floor = .05 * votes["frames_by_video"][v]
        over_budget = predicted > max(reference * 1.75, reference + floor)
        guarded_truck[v] = np.where(over_budget[:, None], rows[0, 1], rows[0])
    sites = sorted({video.split("_")[0] for video in videos})
    for site in sites:
        test = [v for v in videos if v.startswith(site + "_")]
        train = [v for v in videos if v not in test]

        def candidate_table(group, cid):
            return np.concatenate([np.sum([d[v][0, cid] for v in group], axis=0) for d, _ in held_arms])

        partial_fix = np.sum([fixed_video[v] for v in train], axis=0).sum(axis=0)
        truck_train = np.sum([vote_video[v][0] for v in train], axis=0)
        indices = select((candidate_table(train, 0), candidate_table(train, 1), truck_train), partial_fix,
                         require_truck_gain=False)
        conservative = []
        for cid in (0, 1, 4):
            groups = [[v for v in train if v.startswith(s + "_")] for s in sites if s != site]
            if cid == 4:
                counts = np.stack([np.sum([vote_video[v][0] for v in g], axis=0) for g in groups])
                origin = 1
            else:
                counts = np.stack([candidate_table(g, cid) for g in groups])
                origin = 0
            gain = utility(counts - counts[:, origin:origin + 1])
            permitted = np.flatnonzero((gain >= 0).all(axis=0))
            conservative.append(int(permitted[gain[:, permitted].sum(axis=0).argmax()]))

        def evaluate_held(indices, truck_tables=None):
            pred = np.sum([fixed_video[v] for v in test], axis=0)
            pred[0] = candidate_table(test, 0)[indices[0]]
            pred[1] = candidate_table(test, 1)[indices[1]]
            if truck_tables is None:
                pred[4] = np.sum([vote_video[v][0, indices[2]] for v in test], axis=0)
            else:
                pred[4] = np.sum([truck_tables[v][indices[2]] for v in test], axis=0)
            policies = [sum([p[cid] for _, p in held_arms], []) for cid in (0, 1)]
            return {"classes": pred.tolist(), "result": class_and_micro(pred),
                    "policies": [policies[0][indices[0]], policies[1][indices[1]], votes["policies"][indices[2]]]}

        held[site] = evaluate_held(indices)
        held_conservative[site] = evaluate_held(conservative)
        g_truck = np.sum([guarded_truck[v] for v in train], axis=0)
        guarded_index = select((candidate_table(train, 0), candidate_table(train, 1), g_truck), partial_fix,
                               require_truck_gain=False)
        held_rate_guard[site] = evaluate_held(guarded_index, guarded_truck)

    def aggregate_held(records):
        return {"aggregate": class_and_micro(np.sum([d["classes"] for d in records.values()], axis=0)),
                "by_site": records}

    result = {"frames": baseline["frames"], "labels_sha256": baseline["labels_sha256"],
              "checkpoint_sha256": votes["checkpoint_sha256"], "selection_iou": .25,
              "whole_frame_settings": baseline["original_per_class_thresholds"],
              "whole_frame_temporal_settings": old["settings"],
              "old_max_micro": {"0.25": class_and_micro(unpack(old)), "0.5": strict},
              "old_truck_focused": class_and_micro(unpack(old_truck)),
              "new_max_micro": report(best), "new_truck_focused": report((a, b, truck_index)),
              "alternatives": alternatives, "candidate_count_by_class": dict(zip(("pedestrian", "motorcycle", "truck"),
                                                                                 map(len, options), strict=True)),
              "held_campus": aggregate_held(held), "held_campus_conservative": aggregate_held(held_conservative),
              "held_campus_with_truck_rate_guard": aggregate_held(held_rate_guard),
              "truck_rate_guard": "Fallback to the whole-frame temporal profile when predicted truck boxes exceed both 1.75 times the previous count and the previous count plus 5 per 100 frames.",
              "held_scope": "Only new policies exclude the held campus during selection. Shared whole-frame baseline was tuned on the full test set."}
    write_json(OUT / ("summary.json" if args.phase == "full" else "cached_summary.json"), result)
    for name in ("new_max_micro", "new_truck_focused"):
        profile = result[name]["by_evaluation_iou"]["0.25"]
        print(name, "micro", profile["f1"], "truck", profile["by_class"]["truck"]["f1"], result[name]["settings"], flush=True)


if __name__ == "__main__":
    main()
