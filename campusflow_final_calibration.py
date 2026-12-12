"""Test whether independent-campus re-scoring can remove final CampusFlow false positives."""

import argparse
import json
from pathlib import Path
import zipfile

import joblib
from numba import njit
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from campusflow_coco_refined_baseline import EVAL_IOUS
from campusflow_hybrid_verify import load_frame_boxes, save_frame_boxes, source_configs
from campusflow_joint_micro import OUT, sum_videos, video_data
from campusflow_m04_ablation import ARCHIVE, CLASSES, manifest_and_rois
from campusflow_m04_ablation_score import label_arrays, match_indices, overlaps_xyxy
from campusflow_m05_tiled_inference import DETAIL_OUT
from campusflow_m05_truck_tracks import LABELS
from campusflow_report_transfer import describe, paired_delta, select_micro
from campusflow_track_refine import score_saved
from kaggle_baselines.runtime import write_json


LEVELS = np.r_[0., .05, .10, .15, .18, .20, np.arange(.225, .501, .025), .55, .60, .65]
EMPTY = np.empty((0, 4), dtype=np.float64), np.empty(0)


def source_features(boxes, coords, scores):
    matrix = overlaps_xyxy(boxes, coords)
    return [matrix.max(axis=1, initial=0.), *(matrix[:, scores >= value].max(axis=1, initial=0.) for value in (.15, .45, .75))]


def features(boxes, frame, prior, dense, raw, crop, original, width, height):
    x1, y1, x2, y2 = boxes.T
    w, h = x2 - x1, y2 - y1
    data = [np.log1p(w), np.log1p(h), w / np.maximum(h, 1.), (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)]
    data.extend(source_features(boxes, *raw))
    data.extend(source_features(boxes, *crop))
    (coords, confidence), direct = dense[frame] if dense else (EMPTY, False)
    data.extend(source_features(boxes, coords, confidence))
    data.extend([np.full(len(boxes), direct), overlaps_xyxy(boxes, original).max(axis=1, initial=0.)])
    overlap = overlaps_xyxy(boxes, boxes)
    np.fill_diagonal(overlap, 0.)
    data.extend([overlap.max(axis=1, initial=0.), (overlap >= .30).sum(axis=1)])
    for off in (-3, -2, -1, 1, 2, 3):
        j = frame + off
        neighbor = prior[j] if 0 <= j < len(prior) else EMPTY[0]
        data.append(overlaps_xyxy(boxes, neighbor).max(axis=1, initial=0.))
    return np.column_stack(data).astype(np.float32)


def prepare(video, length, phase, source, patch, original, base, annotations):
    anchors, auxiliary, raw, broad, _ = video_data(video, length, phase, source, patch, original)
    rows, offsets, signature = load_frame_boxes(base / f'{video}.npz', np.arange(length))
    frames = [rows[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
    prior = [[row[row[:, 4] == cid, :4] for row in frames] for cid in range(5)]
    data = [[] for _ in CLASSES]
    with annotations.open(f'labels/roi/{video}.jsonl') as lines:
        for i, line in enumerate(lines):
            label = json.loads(line)
            assert label['frame_idx'] == i
            gt, classes, _ = label_arrays(label)
            for cid in range(5):
                boxes = prior[cid][i]
                x = features(boxes, i, prior[cid], auxiliary.get(cid), raw[cid][i], broad[cid].get(i, EMPTY) if cid < 2 else EMPTY,
                             anchors[cid][i], label['width'], label['height'])
                overlap = overlaps_xyxy(boxes, gt[classes == cid])
                target = match_indices(overlap, EVAL_IOUS)[0] >= 0
                data[cid].append((boxes, x, overlap, target))
    return data, signature


def out_of_campus(data):
    predictions, models = {}, {}
    campuses = sorted({v.split('_')[0] for v in data})
    with threadpool_limits(limits=4):
        for campus in campuses:
            for cid in range(5):
                training = [row for v, values in data.items() if not v.startswith(campus + '_') for row in values[cid]]
                labels = np.concatenate([record[3] for record in training])
                x = np.concatenate([row[1] for row in training])
                if len(labels) > 240_000:
                    keep = np.random.default_rng(72 + cid).choice(len(labels), 240_000, replace=False)
                    x, labels = x[keep], labels[keep]
                model = None
                if len(labels) and min(np.bincount(labels, minlength=2)) >= 30:
                    model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=19, min_samples_leaf=45,
                                                            learning_rate=.075, l2_regularization=2., random_state=41)
                    model.fit(x, labels)
                models[campus, cid] = model
                for video, values in data.items():
                    if not video.startswith(campus + '_'):
                        continue
                    rows = [row[1] for row in values[cid]]
                    x = np.concatenate(rows)
                    probability = model.predict_proba(x)[:, 1] if model is not None and len(x) else np.ones(len(x))
                    predictions[video, cid] = np.split(probability, np.cumsum([len(row) for row in rows])[:-1])
                print(f'Final-box calibration held {campus}: {CLASSES[cid]}', flush=True)
    return predictions, models


@njit(cache=True)
def grid_counts(matrix, probability, small, rules):
    result = np.zeros((len(rules), 2, 3), dtype=np.int64)
    for idx, (threshold, delta) in enumerate(rules):
        overlap = matrix[probability >= threshold + small * delta]
        matches = match_indices(overlap, EVAL_IOUS)
        for ev in range(2):
            tp = (matches[ev] >= 0).sum()
            result[idx, ev, 0] = tp
            result[idx, ev, 1] = len(overlap) - tp
            result[idx, ev, 2] = matrix.shape[1] - tp
    return result


def stack(counts, picks):
    return np.stack([rows[idx] for rows, idx in zip(counts, picks, strict=True)], axis=1)


def small_boxes(boxes):
    return boxes[:, 3] - boxes[:, 1] <= 60.


def search(data, predictions, rules):
    totals = {
        video: [sum(grid_counts(row[2], score, small_boxes(row[0]), rules[cid])
                    for row, score in zip(boxes, predictions[video, cid], strict=True)) for cid, boxes in enumerate(values)]
        for video, values in data.items()
    }
    aggregate = sum_videos(totals, totals)
    selected = list(map(int, select_micro([{str(i): row for i, row in enumerate(cls)} for cls in aggregate])))
    return totals, selected


def run(phase, style, manifest, rois, annotations, source, patch, original):
    root = OUT / phase
    parent = json.loads((root / f'verified{style}.json').read_text())
    base = Path(parent['predictions'])
    data, lineage = {}, {}
    for video in sorted(manifest['videos_included']):
        length = manifest['per_video'][video]['frames']
        data[video], lineage[video] = prepare(video, length, phase, source, patch, original, base, annotations)
        print(f'{phase} final-box features: {video}', flush=True)
    predictions, models = out_of_campus(data)
    coarse_rules = np.column_stack((LEVELS, np.zeros(len(LEVELS))))
    coarse_totals, coarse_choice = search(data, predictions, [coarse_rules] * len(CLASSES))
    print(f'{phase} final-box coarse grid complete', flush=True)
    rules = []
    for i in coarse_choice:
        center = float(LEVELS[i])
        levels = sorted({center, *(round(max(.005, center + delta), 3) for delta in (-.030, -.020, -.010, -.005, .005, .010, .020, .030))})
        around = [(threshold, delta) for threshold in levels for delta in (0., -.06, -.03, .03, .06)
                  if 0 <= threshold + delta <= 1 and (threshold or delta)]
        rules.append(np.asarray([(0., 0.), *around]))
    totals, selected = search(data, predictions, rules)
    control = {v: stack(m, [0] * 5) for v, m in totals.items()}
    assert describe(sum(control.values())) == parent['by_iou']
    result = {v: stack(m, selected) for v, m in totals.items()}
    thresholds = {name: dict(confidence=float(rule[i, 0]), small_delta=float(rule[i, 1]))
                  for name, rule, i in zip(CLASSES, rules, selected, strict=True)}
    summary = dict(frames=parent['frames'], labels_sha256=patch['patched_labels_sha256'], base=parent['by_iou'],
                   by_iou=describe(sum(result.values())), by_video={v: describe(m) for v, m in result.items()},
                   coarse=describe(stack(sum_videos(coarse_totals, coarse_totals), coarse_choice)), thresholds=thresholds,
                   delta_ci95=paired_delta(control, result), parent_file=f'verified{style}.json')
    write_json(root / 'final_calibration.json', summary)
    if not any(selected):
        return
    out = root / 'predictions_final_calibrated'
    out.mkdir(exist_ok=True)
    path = root / 'final_box_models.joblib'
    joblib.dump({campus: {CLASSES[cid]: model for (name, cid), model in models.items() if name == campus and selected[cid]}
                 for campus, _ in models}, path, compress=3)
    for video, values in data.items():
        frames = []
        for i, views in enumerate(zip(*values, strict=True)):
            frame = []
            for cid, (boxes, _, _, _) in enumerate(views):
                threshold, delta = rules[cid][selected[cid]]
                keep = predictions[video, cid][i] >= threshold + small_boxes(boxes) * delta
                frame.append(np.column_stack((boxes[keep], np.full(keep.sum(), cid))))
            frames.append(np.concatenate(frame))
        target = out / f'{video}.npz'
        indices = np.arange(len(frames))
        save_frame_boxes(target, indices, frames, json.dumps(dict(parent=json.loads(lineage[video]),
                                                                   final_calibration=summary['thresholds']), sort_keys=True))
        np.testing.assert_array_equal(score_saved(target, indices, video, annotations), result[video])
    if 'configuration' in parent:
        inherited = parent['configuration']
    else:
        inherited = parent.get('base_policies', parent.get('selected_policies'))
    configuration = {cid: dict(parent=inherited[cid], parent_calibration=parent.get('policies', {}).get(cid),
                               final_box_threshold=thresholds[cid]) for cid in CLASSES}
    write_json(root / 'verified_final_calibrated.json', dict(**summary, configuration=configuration, predictions=str(out), models=str(path)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('sparse', 'dense'))
    args = parser.parse_args()
    root = OUT / args.phase
    style = '_calibrated' if (root / 'verified_calibrated.json').exists() else ''
    decision = json.loads((DETAIL_OUT / 'summary.json').read_text())
    original = (DETAIL_OUT.parent / decision['experiments'][decision['winner']]['report']).parent / 'predictions'
    source, _, patch, _ = source_configs()
    with zipfile.ZipFile(ARCHIVE) as images, zipfile.ZipFile(LABELS) as annotations:
        manifest, rois = manifest_and_rois(images)
        run(args.phase, style, manifest, rois, annotations, source, patch, original)


if __name__ == '__main__':
    main()
