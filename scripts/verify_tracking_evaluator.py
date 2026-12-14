"""Regression fixtures for the frozen CampusFlow Identity and HOTA evaluator."""
import argparse
import sys
from pathlib import Path

import numpy as np

from benchmark_tracking import identity, ratio, score_input, smoke, write
from tracking_sparse_hota import sparse_hota


def box(track_id, left=0):
    return {"track_id": track_id, "xyxy": [left, 0, left + 10, 10]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trackeval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.trackeval.resolve()))
    from trackeval.metrics import HOTA

    metric = HOTA()
    smoke(metric)
    outcomes = {}

    def check(name, reference, predictions, expected, ignored=0):
        data, removed = score_input(reference, predictions)
        counts = identity(data)
        if (counts["IDTP"], counts["IDFP"], counts["IDFN"], removed) != (*expected, ignored):
            raise AssertionError((name, counts, removed))
        dense = metric.eval_sequence(data)
        sparse = sparse_hota(metric, data)
        for field in dense:
            np.testing.assert_allclose(sparse[field], dense[field], atol=1e-12, err_msg=f"{name}/{field}")
        outcomes[name] = {**counts, **ratio(counts), "ignored": removed,
                          "HOTA": float(np.mean(sparse["HOTA"])), "AssA": float(np.mean(sparse["AssA"]))}
        return sparse

    one, other = box(1), box(2, 20)
    gold = [[one, other], [box(1, 9), box(2, 11)], [box(1, 20), box(2, 0)]]
    perfect = check("crossing_self_match", gold, gold, (6, 0, 0))
    swapped = check("crossing_ids_swapped", gold, [gold[0], gold[1], [box(2, 20), box(1, 0)]], (4, 2, 2))
    np.testing.assert_allclose(perfect["HOTA"], 1)
    if not np.all(swapped["AssA"] < perfect["AssA"]):
        raise AssertionError("A crossing ID swap must reduce AssA")
    check("middle_detection_missing", [[one], [one], [one]], [[one], [], [one]], (2, 0, 1))
    check("roi_transition_empty_frame", [[one], [], [one]], [[one], [], [one]], (2, 0, 0))
    check("known_id_has_priority", [[one, box(None)]], [[one]], (1, 0, 0))
    check("only_one_prediction_ignored", [[box(None)]], [[one, box(2)]], (0, 1, 0), ignored=1)
    check("no_reference_or_predictions", [[], []], [[], []], (0, 0, 0))
    check("class_absent_from_reference", [[]], [[one]], (0, 1, 0))
    check("reset_clip_a", [[one], [one]], [[box(9)], [box(9)]], (2, 0, 0))
    check("reset_clip_b", [[other], [other]], [[box(9, 20)], [box(9, 20)]], (2, 0, 0))
    try:
        score_input([[one]], [[one, box(1, 20)]])
    except ValueError as error:
        if "Duplicate identity" not in str(error):
            raise
        outcomes["duplicate_prediction_id_rejected"] = True
    else:
        raise AssertionError("Duplicate predicted ID in a frame was accepted")

    rng = np.random.default_rng(141)
    for trial in range(100):
        ref, pred = [], []
        for _ in range(8):
            ref.append([box(i, int(rng.integers(0, 30))) for i in range(4) if rng.random() > .25])
            pred.append([box(i, int(rng.integers(0, 30))) for i in range(6) if rng.random() > .30])
        data, _ = score_input(ref, pred)
        dense, sparse = metric.eval_sequence(data), sparse_hota(metric, data)
        for field in dense:
            np.testing.assert_allclose(sparse[field], dense[field], atol=1e-12, err_msg=f"trial {trial}/{field}")
    write(args.output, {"fixtures": outcomes, "seeded_dense_sparse_trials": 100})
    print(f"{len(outcomes)} fixtures and 100 seeded comparisons passed")


if __name__ == "__main__":
    main()
