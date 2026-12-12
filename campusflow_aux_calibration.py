"""Test whether cross-campus candidate calibration improves deterministic COCO V2 recovery."""

import argparse
from itertools import product
import json
import zipfile

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from campusflow_coco_refined_baseline import EVAL_IOUS
from campusflow_hybrid_verify import save_frame_boxes, source_configs
from campusflow_joint_micro import (OUT, add_grid, add_indices, count_boxes, frame_support, sum_videos, video_data)
from campusflow_m04_ablation import ARCHIVE, CLASSES, manifest_and_rois
from campusflow_m04_ablation_score import label_arrays, match_indices, overlaps_xyxy
from campusflow_m05_tiled_inference import DETAIL_OUT
from campusflow_m05_truck_tracks import LABELS
from campusflow_report_transfer import describe, paired_delta, select_micro
from campusflow_track_refine import score_saved
from kaggle_baselines.runtime import write_json


PROBABILITY_RULES = [(weight, threshold, agreement) for weight, threshold, agreement in
                     product((.55, .80, 1.), (.28, .35, .40, .45, .50, .55, .60, .65, .72, .80), (.25, .35, .45, .55))]


def candidate_features(support, before, width, height):
    boxes = support.boxes
    if before is support.base:
        nearest = support.sim.max(axis=0, initial=0.)
    else:
        nearest = overlaps_xyxy(boxes, before).max(axis=1, initial=0.)
    # Exclude near-certain duplicates from the learning problem.
    selected = (nearest < .65) & (support.conf >= .08)
    boxes = boxes[selected]
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    features = np.column_stack((support.conf[selected], nearest[selected], support.evidence[selected], support.votes[selected],
                               np.full(len(boxes), support.direct), np.log1p(w), np.log1p(h),
                               w / np.maximum(h, 1.), (boxes[:, 0] + boxes[:, 2]) / (2 * width),
                               (boxes[:, 1] + boxes[:, 3]) / (2 * height), np.full(len(boxes), len(before))))
    return selected, features.astype(np.float32)


def video_candidates(video, length, phase, source, patch, baseline, labels, rois, policies):
    original, auxiliary, raw, broad, signature = video_data(video, length, phase, source, patch, baseline)
    data = [[] for _ in CLASSES]
    with labels.open(f'labels/roi/{video}.jsonl') as lines:
        for frame, line in enumerate(lines):
            label = json.loads(line)
            assert label['frame_idx'] == frame
            truth, cid_array, _ = label_arrays(label)
            roi = rois(frame)
            for cid, (transform, rule) in enumerate(policies.values()):
                support, lifespan = frame_support(frame, cid, original[cid], auxiliary, raw, broad, roi)
                before = support.baseline(transform, lifespan)
                gt = truth[cid_array == cid]
                selected, features = candidate_features(support, before, label['width'], label['height'])
                boxes = support.boxes[selected]
                gt_iou = overlaps_xyxy(before, gt)
                used = match_indices(gt_iou, EVAL_IOUS)[0]
                free = np.ones(len(gt), dtype=bool)
                free[used[used >= 0]] = False
                hits = overlaps_xyxy(boxes, gt[free]).max(axis=1, initial=0.) >= EVAL_IOUS[0]
                deterministic = add_indices(np.asarray(rule), *support.args(before))
                control = np.concatenate((before, support.boxes[deterministic]))
                data[cid].append((before, gt, boxes, features, hits, control))
    return data, signature


def cross_campus_scores(prepared):
    output, models = {}, {}
    campuses = sorted({v.split('_')[0] for v in prepared})
    for campus in campuses:
        for cid, name in enumerate(CLASSES):
            training = [row for v, values in prepared.items() if not v.startswith(campus + '_') for row in values[cid]]
            x = np.concatenate([row[3] for row in training])
            y = np.concatenate([row[4] for row in training])
            rng = np.random.default_rng(123 + cid)
            if len(y) > 230_000:
                chosen = rng.choice(len(y), 230_000, replace=False)
                x, y = x[chosen], y[chosen]
            model = None
            if len(y) and min(np.bincount(y, minlength=2)) >= 20:
                model = HistGradientBoostingClassifier(max_iter=110, max_leaf_nodes=15, learning_rate=.08,
                                                        min_samples_leaf=30, l2_regularization=1.5, random_state=19)
                model.fit(x, y)
            models[campus, cid] = model
            for video, values in prepared.items():
                if not video.startswith(campus + '_'):
                    continue
                features = [row[3] for row in values[cid]]
                pooled = np.concatenate(features)
                scores = model.predict_proba(pooled)[:, 1] if model is not None and len(pooled) else np.zeros(len(pooled))
                output[video, cid] = np.split(scores, np.cumsum([len(row) for row in features])[:-1])
            print(f'Fit outside {campus}: {name}, {int(y.sum())}/{len(y)} positive', flush=True)
    return output, models


def parameter_grid(parameters):
    return {weight: np.asarray([(threshold, agreement, 0, 0., 0, threshold, agreement)
                               for w, threshold, agreement in parameters if w == weight])
            for weight in sorted({p[0] for p in parameters})}


def search(prepared, probabilities, parameters):
    grids = [parameter_grid(rows) for rows in parameters]
    totals = {}
    for video, values in prepared.items():
        totals[video] = [sum(score_stream(record, probability, grids[cid]) for record, probability in
                             zip(frames, probabilities[video, cid], strict=True)) for cid, frames in enumerate(values)]
        print(f'Calibration scored: {video}', flush=True)
    return totals, grids, pick(sum_videos(totals, totals))


def local_parameters(picks):
    def around(center, offsets):
        return sorted({round(float(np.clip(center + delta, .10, 1.)), 3) for delta in offsets})

    refined = []
    for idx in picks:
        if idx == 0:
            refined.append([])
            continue
        weight, threshold, agreement = PROBABILITY_RULES[idx - 1]
        refined.append(list(product(around(weight, (-.12, -.06, 0, .06, .12)),
                                    around(threshold, (-.06, -.03, 0, .03, .06)),
                                    around(agreement, (-.10, -.05, 0, .05, .10)))))
    return refined


def score_stream(record, calibrated, grids, selected=None):
    before, gt, proposals, features, _, control = record
    if selected == 0:
        return control
    truth = overlaps_xyxy(before, gt)
    scores = features[:, 0]
    reference = np.zeros(len(proposals))
    votes = np.zeros(len(proposals), dtype=np.int8)
    counts = [count_boxes(control, gt)[None]]
    i = 1
    for weight, rules in grids.items():
        if selected is not None and not i <= selected < i + len(rules):
            i += len(rules)
            continue
        combined = weight * calibrated + (1 - weight) * scores
        order = np.argsort(-combined, kind='stable')
        boxes = proposals[order]
        nearest = features[order, 1]
        args = combined[order], True, votes, reference, reference, nearest, overlaps_xyxy(boxes, boxes)
        if selected is not None:
            return np.concatenate((before, boxes[add_indices(rules[selected - i], *args)]))
        counts.append(add_grid(rules, truth, overlaps_xyxy(boxes, gt), *args))
    return np.concatenate(counts)


def pick(counts):
    return list(map(int, select_micro([{str(i): row for i, row in enumerate(array)} for array in counts])))


def stack(counts, choices):
    return np.stack([rows[i] for rows, i in zip(counts, choices, strict=True)], axis=1)


def report_phase(phase, stage, baseline, manifest, rois, annotations, source, patch):
    root = OUT / phase
    parent = json.loads((root / f'{stage}.json').read_text())
    policies = parent['selected_policies']
    videos = sorted(manifest['videos_included'])
    prepared, lineage = {}, {}
    for video in videos:
        length = manifest['per_video'][video]['frames']
        prepared[video], lineage[video] = video_candidates(video, length, phase, source, patch, baseline, annotations,
                                                            rois[video], policies)
        print(f'{phase} calibration features: {video}', flush=True)
    with threadpool_limits(limits=4):
        probabilities, models = cross_campus_scores(prepared)
    broad, _, broad_choice = search(prepared, probabilities, [PROBABILITY_RULES] * len(CLASSES))
    parameters = local_parameters(broad_choice)
    totals, grids, choice = search(prepared, probabilities, parameters)
    control = {v: stack(totals[v], [0] * 5) for v in videos}
    assert describe(sum(control.values())) == parent['by_iou']
    chosen = {v: stack(totals[v], choice) for v in videos}
    metrics = describe(sum(chosen.values()))
    rules = {name: [None, *params][i] for name, params, i in zip(CLASSES, parameters, choice, strict=True)}
    report = dict(frames=parent['frames'], labels_sha256=patch['patched_labels_sha256'], by_iou=metrics,
                  original=parent['by_iou'], policies=rules, base_policies=policies, stage=stage,
                  coarse=describe(stack(sum_videos(broad, videos), broad_choice)),
                  local_trials={cid: len(params) for cid, params in zip(CLASSES, parameters, strict=True)},
                  evaluation='candidate classifiers trained outside the evaluated campus; global threshold selection',
                  by_video={v: describe(m) for v, m in chosen.items()}, delta_ci95=paired_delta(control, chosen))
    write_json(root / 'calibrated.json', report)
    if metrics['0.25']['f1'] > parent['by_iou']['0.25']['f1']:
        output = root / 'predictions_calibrated'
        output.mkdir(exist_ok=True)
        model_path = root / 'cross_campus_models.joblib'
        joblib.dump({campus: {CLASSES[cid]: models[campus, cid] for cid, option in enumerate(choice) if option}
                     for campus, _ in models}, model_path, compress=3)
        for video, values in prepared.items():
            selected = [list(zip(frames, probabilities[video, cid], strict=True)) for cid, frames in enumerate(values)]
            rows = []
            for frame_rows in zip(*selected, strict=True):
                boxes = [score_stream(record, probability, grids[cid], selected=choice[cid])
                         for cid, (record, probability) in enumerate(frame_rows)]
                rows.append(np.concatenate([np.column_stack((box, np.full(len(box), cid))) for cid, box in enumerate(boxes)]))
            path = output / f'{video}.npz'
            frames = np.arange(len(rows))
            save_frame_boxes(path, frames, rows, json.dumps(dict(parent=json.loads(lineage[video]), base_policies=policies,
                                                                  calibration=rules, cross_campus=True), sort_keys=True))
            np.testing.assert_array_equal(score_saved(path, frames, video, annotations), chosen[video])
        write_json(root / 'verified_calibrated.json', dict(**report, predictions=str(output), models=str(model_path)))
    print({k: v['f1'] for k, v in metrics.items()}, rules, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('sparse', 'dense'))
    parser.add_argument('--stage', choices=('grid', 'joint', 'refine'), default='refine')
    args = parser.parse_args()
    decision = json.loads((DETAIL_OUT / 'summary.json').read_text())
    base = (DETAIL_OUT.parent / decision['experiments'][decision['winner']]['report']).parent / 'predictions'
    source, _, patch, _ = source_configs()
    with zipfile.ZipFile(ARCHIVE) as images, zipfile.ZipFile(LABELS) as annotations:
        manifest, rois = manifest_and_rois(images)
        report_phase(args.phase, args.stage, base, manifest, rois, annotations, source, patch)


if __name__ == '__main__':
    main()
