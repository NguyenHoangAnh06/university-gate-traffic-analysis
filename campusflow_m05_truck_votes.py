"""Compare truck evidence with competing vehicle scores across each track."""

from hashlib import file_digest
from itertools import product
import json
import time
import zipfile

import numpy as np

from campusflow_m04_ablation import ARCHIVE, manifest_and_rois
from campusflow_m05_tiled_inference import OUT
from campusflow_m05_truck_tracks import (BASE, LABELS, SUPPORT_RANKS, Tracker, TRUCK,
                                        grid_score, video_data)
from kaggle_baselines.runtime import write_json


FEATURES = (
    "margin_fourth", "margin_sixth", "mean_top_four_margins", "mean_top_six_margins",
    "fraction_truck_wins", "fraction_strong_truck_wins", "mean_top_four_relative_scores",
    "mean_clear_frame_evidence", "mean_top_four_truck_scores", "mean_large_frame_margin",
    "margin_third", "mean_top_three_margins",
    "mean_largest_four_margin", "mean_largest_six_margin", "mean_largest_15_percent_margin",
    "mean_largest_35_percent_margin",
)


def evidence(vehicles, truck, group):
    competing = np.zeros(len(truck), dtype=np.float64)
    others = vehicles[:, 5] != TRUCK
    np.maximum.at(competing, group[others], vehicles[others, 4])
    return np.column_stack((truck, competing))


class VoteTracker(Tracker):
    def features(self):
        values = np.zeros((len(self.tracks), 2 + len(SUPPORT_RANKS) + len(FEATURES)))
        for i, history in enumerate(self.tracks):
            boxes = np.stack([item[1] for item in history])
            size = np.linalg.norm(boxes[:, 2:] - boxes[:, :2], axis=1)
            centers = (boxes[:, :2] + boxes[:, 2:]) / 2
            movement = np.linalg.norm(np.ptp(np.quantile(centers, [.15, .85], axis=0), axis=0))
            values[i, :2] = len(history), movement / max(np.median(size), 1)
            truck, other = np.stack([item[2] for item in history]).T
            raw = np.sort(truck)[::-1]
            for j, rank in enumerate(SUPPORT_RANKS, 2):
                if len(raw) >= rank:
                    values[i, j] = raw[rank - 1]
            # Ignore tiny positive margins when both classes are weak.
            margin = np.where(truck >= .30, truck - other, -1.)
            order = np.argsort(-margin, kind="stable")
            sorted_margin = np.pad(margin[order], (0, max(0, 6 - len(margin))), constant_values=-1.)
            relative = np.where(truck >= .30, truck / np.maximum(truck + other, .01), 0.)
            relative = np.pad(np.sort(relative)[::-1], (0, max(0, 4 - len(relative))))
            big = np.argsort(-size, kind="stable")[:max(4, int(np.ceil(len(size) * .25)))]
            largest = np.argsort(-size, kind="stable")
            raw = np.pad(raw, (0, max(0, 4 - len(raw))))
            votes = [sorted_margin[3], sorted_margin[5], sorted_margin[:4].mean(), sorted_margin[:6].mean(),
                     ((truck >= .55) & (truck > other)).mean(), ((truck >= .75) & (margin >= .15)).mean(),
                     relative[:4].mean(), np.average(np.maximum(margin, 0), weights=np.maximum(size, 1)),
                     raw[:4].mean(), margin[big].mean() if len(big) >= 4 else -1.,
                     sorted_margin[2], sorted_margin[:3].mean()]
            for n in (4, 6, max(4, int(np.ceil(len(size) * .15))), max(4, int(np.ceil(len(size) * .35)))):
                votes.append(margin[largest[:n]].mean() if len(largest) >= n else -1.)
            values[i, 2 + len(SUPPORT_RANKS):] = votes
        return values


def candidates():
    policies = [dict(kind="baseline_no_tracking"),
                dict(kind="old_micro", motion=.8, static=.75, static_min_frames=8,
                     feature="truck_score_rank_4", threshold=.92),
                dict(kind="old_truck", motion=.8, static=.75, static_min_frames=8,
                     feature="truck_score_rank_6", threshold=.85)]
    numeric = [(*BASE, 0., -1.), (.75, 8., .92, 4, .8, 0., -1.), (.75, 8., .85, 5, .8, 0., -1.)]
    for i, feature in enumerate(FEATURES):
        if feature == "mean_top_four_relative_scores":
            thresholds = (.60, .70, .80, .90, .95)
        elif feature == "mean_top_four_truck_scores":
            thresholds = (.70, .78, .84, .88, .92, .96)
        else:
            thresholds = (.06, .12, .20, .30, .45, .60, .75)
        for static, minimum, motion, signal in product((.55, .75, .90), (8, 16),
                                                       (.45, .65, .8, 1.05), thresholds):
            numeric.append((static, minimum, signal, i + 2 + len(SUPPORT_RANKS), motion, 0., -1.))
            policies.append(dict(kind="track_vote", motion=motion, static=static,
                                 static_min_frames=minimum, feature=feature, threshold=signal))
    seen = set(numeric)
    for feature in ("mean_large_frame_margin", *FEATURES[-4:]):
        for signal, motion, (floor, margin) in product((.20, .225, .25, .275, .30, .325, .35, .40, .45),
                                                       (.70, .80, .90, 1.),
                                                       ((0., -1.), (0., -.65), (0., -.40), (.10, -.65),
                                                        (.20, -.65), (.30, -.65))):
            row = (.75, 8., signal, FEATURES.index(feature) + 2 + len(SUPPORT_RANKS), motion, floor, margin)
            if row in seen:
                continue
            seen.add(row)
            numeric.append(row)
            policies.append(dict(kind="track_vote", motion=motion, static=.75, static_min_frames=8,
                                 feature=feature, threshold=signal, local_truck_floor=floor,
                                 local_truck_minus_rival_floor=margin))
    numeric = [(*row, 0., 0., 0.) for row in numeric]
    for feature, signal, motion, (other_column, other_signal, other_name), mode in product(
            ("mean_large_frame_margin", "mean_largest_six_margin", "mean_largest_15_percent_margin"),
            (.25, .30, .40, .50, .60), (.60, .75, .90, 1.05),
            ((4, .80, "truck_score_rank_4"), (4, .92, "truck_score_rank_4"),
             (5, .85, "truck_score_rank_6"), (6, .80, "truck_score_rank_8")), (1, 2)):
        numeric.append((.75, 8., signal, FEATURES.index(feature) + 2 + len(SUPPORT_RANKS), motion,
                        0., -1., other_column, other_signal, mode))
        policies.append(dict(kind="joint_track_vote", motion=motion, static=.75, static_min_frames=8,
                             feature=feature, threshold=signal, extra_feature=other_name,
                             extra_threshold=other_signal, operator="and" if mode == 1 else "or"))
    return np.array(numeric), policies


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    patch = json.loads(LABELS.with_name("ket_qua_cham_lai.json").read_text())
    with LABELS.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == patch["patched_labels_sha256"]
    params, policies = candidates()
    signature = {"checkpoint_sha256": patch["checkpoint_sha256"], "labels_sha256": patch["patched_labels_sha256"],
                 "evaluation_ious": [.25, .50], "policies": policies}
    start = time.perf_counter()
    per_video = {}
    previous = OUT.parent / "truck_temporal/grid_counts.npz"
    with zipfile.ZipFile(ARCHIVE) as archive, zipfile.ZipFile(LABELS) as labels, np.load(previous) as old:
        manifest, regions = manifest_and_rois(archive)
        for video in sorted(manifest["videos_included"]):
            length = manifest["per_video"][video]["frames"]
            *data, local = video_data(video, length, archive, labels, regions, patch, tracker=VoteTracker(),
                                      evidence=evidence, return_local_evidence=True)
            by_iou = np.stack([grid_score(params, *data, iou, local) for iou in signature["evaluation_ious"]])
            indices = [np.flatnonzero(np.all(old["params"] == row, axis=1))[0] for row in params[:3, :5]]
            np.testing.assert_array_equal(by_iou[:, :3], old[video][:, indices])
            per_video[video] = by_iou.tolist()
            print(f"{video}: {length} | {time.perf_counter() - start:.1f}s", flush=True)
    write_json(OUT / "truck_votes.json", {**signature, "frames": patch["frames"], "per_video": per_video,
               "frames_by_video": {v: manifest["per_video"][v]["frames"] for v in per_video}})


if __name__ == "__main__":
    main()
