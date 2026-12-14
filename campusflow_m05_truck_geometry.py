"""Test a truck track calibrator using held-campus labels and box geometry."""

from itertools import product
import json
import zipfile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from campusflow_m04_ablation import ARCHIVE, manifest_and_rois
from campusflow_m05_score_tiles import utility
from campusflow_m05_tiled_inference import OUT
from campusflow_m05_truck_tracks import LABELS, grid_score
from campusflow_m05_truck_votes import VoteTracker, evidence
from campusflow_relabel_eval import metrics
from kaggle_baselines.runtime import write_json


class GeometryTracker(VoteTracker):
    def geometry(self):
        rows = []
        for history in self.tracks:
            boxes = np.stack([box for _, box, _ in history])
            wh = np.maximum(boxes[:, 2:] - boxes[:, :2], 1.)
            aspect = np.log(wh[:, 0] / wh[:, 1])
            ratio = np.quantile(aspect, [.2, .5, .8])
            size = np.quantile(np.log(np.prod(wh, axis=1)), [.2, .5, .8])
            center = (boxes[:, :2] + boxes[:, 2:]) / 2
            displacement = np.abs(np.quantile(center, .85, axis=0) - np.quantile(center, .15, axis=0))
            displacement /= np.median(np.linalg.norm(wh, axis=1))
            rows.append([*ratio, *size, *np.log1p(displacement), np.log1p(len(boxes))])
        return np.asarray(rows, dtype=np.float64)


def truth_by_track(data):
    features, offsets, overlap_offsets, lengths, overlap, _, track_ids, anchors = data
    frame_count = np.zeros(len(features), dtype=np.int64)
    truck_count = np.zeros(len(features), dtype=np.int64)
    for frame, gt_count in enumerate(lengths):
        lo, hi = offsets[frame:frame + 2]
        reps = ~anchors[lo:hi]
        ids = track_ids[lo:hi][reps]
        np.add.at(frame_count, ids, 1)
        if gt_count:
            frame_iou = overlap[overlap_offsets[frame]:overlap_offsets[frame + 1]].reshape(hi - lo, gt_count)
            np.add.at(truck_count, ids, (frame_iou[reps] >= .25).any(axis=1))
    qualified = (frame_count >= 4) & (features[:, 0] >= 5)
    positive = (truck_count >= 3) & (truck_count >= .20 * frame_count)
    return qualified, positive


def main():
    from campusflow_m05_truck_tracks import video_data

    patch = json.loads(LABELS.with_name("ket_qua_cham_lai.json").read_text())
    raw = json.loads((OUT / "truck_votes.json").read_text())
    data = {}
    with zipfile.ZipFile(ARCHIVE) as archive, zipfile.ZipFile(LABELS) as labels:
        manifest, rois = manifest_and_rois(archive)
        for v in sorted(manifest["videos_included"]):
            tracker = GeometryTracker()
            length = manifest["per_video"][v]["frames"]
            points = video_data(v, length, archive, labels, rois, patch, tracker=tracker, evidence=evidence)
            flags, positive = truth_by_track(points)
            signals = points[0].copy()
            signals[:, :2] = np.log1p(signals[:, :2])
            data[v] = (points, signals, tracker.geometry(), flags, positive)
            print(v, "eligible truck tracks", int((flags & positive).sum()), flush=True)

    groups = sorted({v.split("_")[0] for v in data})
    choices = tuple(product((False, True), (.10, .50, 2.0)))
    rules = tuple(product((.45, .65, .8, 1.0), (.40, .55, .70, .80, .90, .95, .98)))

    def design(v, include_geometry):
        _, signals, geometry, _, _ = data[v]
        return np.hstack((signals, geometry)) if include_geometry else signals

    def fit_and_score(train, test, with_geometry, penalty):
        xs = np.concatenate([design(v, with_geometry)[data[v][3]] for v in train])
        ys = np.concatenate([data[v][4][data[v][3]] for v in train])
        model = make_pipeline(StandardScaler(), LogisticRegression(C=penalty, class_weight="balanced", max_iter=300))
        model.fit(xs, ys)
        result = {}
        for v in test:
            features, *rest = data[v][0]
            probability = model.predict_proba(design(v, with_geometry))[:, 1]
            probability[~data[v][3]] = 0.
            combined = np.column_stack((features, probability))
            p = np.array([(.75, 8., .92, 4, .8),
                          *((.75, 8., threshold, features.shape[1], motion) for motion, threshold in rules)])
            result[v] = np.stack([grid_score(p, combined, *rest, iou) for iou in (.25, .50)])
        return result

    predictions = {}
    for site in groups:
        train = [v for v in data if not v.startswith(site + "_")]
        test = [v for v in data if v.startswith(site + "_")]
        predictions[site] = {}
        for choice in choices:
            calibration = []
            for validate in groups:
                if validate == site:
                    continue
                fit = [v for v in train if not v.startswith(validate + "_")]
                inner = [v for v in train if v.startswith(validate + "_")]
                calibration.extend(fit_and_score(fit, inner, *choice).values())
            held = fit_and_score(train, test, *choice)
            predictions[site][choice] = np.sum(calibration, axis=0), held

    profiles = {}
    for name, allowed in (("detector_scores_only", [case for case in choices if not case[0]]),
                          ("including_box_geometry", [case for case in choices if case[0]])):
        by_site = {}
        for site in groups:
            options = predictions[site]
            best_choice = max(allowed, key=lambda item: utility(options[item][0][0]).max())
            cal, held = options[best_choice]
            idx = int(utility(cal[0]).argmax())
            counts = {v: values[:, idx].tolist() for v, values in held.items()}
            for v, values in held.items():
                np.testing.assert_array_equal(values[:, 0], np.asarray(raw["per_video"][v])[:, 1])
            by_site[site] = {"C": best_choice[1], "rule": rules[idx - 1] if idx else "control", "by_video": counts}
        total = np.sum([counts for site in by_site.values() for counts in site["by_video"].values()], axis=0)
        profiles[name] = {"iou_025": metrics(total[0]), "iou_050": metrics(total[1]), "by_site": by_site}
        print(name, profiles[name]["iou_025"], flush=True)
    write_json(OUT / "truck_geometry_holdout.json", {"frames": patch["frames"], "labels_sha256": patch["patched_labels_sha256"],
               "method": "Nested leave-one-campus-out, with track label and rule selection using only other campuses.",
               "profiles": profiles})


if __name__ == "__main__":
    main()
