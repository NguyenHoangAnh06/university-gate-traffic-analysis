"""Score AP for the 20 verified operating outputs with a reproducible score reconstruction."""

import argparse
import json
import time
import zipfile

from numba import njit
import numpy as np

import campusflow_coco_refine as coco
import campusflow_hybrid_fusion as fusion
import campusflow_joint_micro as joint
from campusflow_coco_baselines import AP_DTYPE, AP_THRESHOLDS
from campusflow_coco_refined_baseline import EVAL_IOUS, NMS, load_predictions
from campusflow_detail_refine import source_tiles
from campusflow_hybrid_verify import load_frame_boxes, source_configs
from campusflow_m04_ablation import ARCHIVE, CLASSES, interpolated_ap, manifest_and_rois, saved
from campusflow_m04_ablation_score import label_arrays, match_indices, overlaps_xyxy
from campusflow_m05_gap_refinement import bridge
from campusflow_m05_score_tiles import baseline_boxes, fused_boxes, per_class, read_tiles, select_additions
from campusflow_m05_tile_verification import covered, keep_verified
from campusflow_m05_tiled_inference import DETAIL_OUT
from campusflow_m05_truck_tracks import LABELS, cached_batches, select_frame_boxes, video_data
from campusflow_m05_truck_votes import VoteTracker, candidates, evidence
from campusflow_relabel_eval import DESTINATION
from kaggle_baselines.runtime import write_json


ROOT = DESTINATION
OUT = ROOT / 'stage_metrics_19'
EMPTY = np.empty((0, 4)), np.empty(0)
KEYS = ('TP', 'FP', 'FN')


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def protocol(source):
    anchor = read('hybrid_track_detail_025/summary.json')
    dense = joint.OUT / 'dense'
    stages = [(None, source['coco'][name]['by_iou']) for name in
              ('stock_025_070', 'best_per_class', 'temporal', 'tiles_add', 'tiles_verify', 'tiles_gap')]
    stages.append((ROOT / 'hybrid_coco_m05_025/predictions', read('hybrid_coco_m05_025/summary.json')['by_iou']))
    summary = read('hybrid_box_fusion_025/summary.json')
    stages.extend((None, summary['stages'][name]) for name in ('additive', 'prune'))
    stages.append((fusion.OUT / 'predictions', summary['stages']['blend']))
    for folder, name in (('dedup', 'track_priority_dedup'), ('recover_single', 'one_box_per_gap'),
                         ('calibration_recover_single', 'confidence_calibration'),
                         ('candidate_calibration_recover_single', 'calibrated_candidate_recovery'),
                         ('smooth_candidate_calibration_recover_single', 'track_smoothing')):
        stages.append((DETAIL_OUT / folder / 'predictions', anchor['experiments'][name]['by_iou']))
    report = anchor['experiments'][anchor['winner']]['report']
    stages.append(((ROOT / report).parent / 'predictions', anchor['experiments'][anchor['winner']]['by_iou']))
    best = read('joint_micro_optimization/best/verified.json')
    stages.extend(((None, best['history']['dense']['grid']), (dense / 'predictions', best['history']['dense']['refine']),
                   (dense / 'predictions_calibrated', best['history']['dense']['calibrated']),
                   (joint.OUT / 'best/predictions', best['by_iou'])))
    assert len(stages) == 20
    return stages


def unpack(path, frames):
    rows, offsets, _ = load_frame_boxes(path, frames)
    return [rows[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)]


def whole_stream(rows, offsets, cid, nms):
    n = NMS.tolist().index(nms)
    return [per_class(rows[a:b], cid) for a, b in offsets[:, n:n + 2]]


def switch_trucks(video, frames, raw, offsets, labels, archive, rois, source):
    config = source['coco']['temporal']['settings']['truck_track_policy']
    options, names = candidates()
    rule = options[names.index({k: v for k, v in config.items() if k not in ('nms', 'anchor_confidence')})]
    i = NMS.tolist().index(config['nms'])
    blocks = [raw[a:b] for a, b in offsets[:, i:i+2]]
    positions = np.r_[0, np.cumsum([len(box) for box in blocks])]
    batches = [(np.concatenate(blocks), positions, frames)]
    data = video_data(video, len(frames), archive, labels, rois, source, tracker=VoteTracker(), evidence=evidence,
                      batches=batches, return_local_evidence=True,
                      anchor_confidence=float(np.float32(config['anchor_confidence'])))
    features, offsets, _, _, _, boxes, tracks, anchors, local = data
    indices = np.empty(int(np.diff(offsets).max()), dtype=np.int64)
    result = []
    for a, b in zip(offsets[:-1], offsets[1:], strict=True):
        n = select_frame_boxes(rule, features, boxes, tracks, anchors, a, b, indices, local)
        result.append(boxes[indices[:n]])
    return result


def shape_like(rows, cid):
    return rows[rows[:, 4] == cid, :4]


def sorted_filtered(stream, frame, floor, roi):
    boxes, scores = stream[frame]
    keep = (scores >= float(np.float32(floor))) & saved.in_roi(boxes, roi)
    return boxes[keep], scores[keep]


def evidence_rank(boxes, streams):
    # Geometry and detector scores are independent of the reference annotations.
    confidence = np.zeros(len(boxes), dtype=np.float64)
    for coords, scores in streams:
        iou = overlaps_xyxy(boxes, coords)
        support = np.where(iou >= .30, iou * scores[None], 0.).max(axis=1, initial=0.)
        confidence = np.maximum(confidence, support)
    return confidence


def early_crops(boxes, score, full, tile, initial, verify, gap, frame, roi, width, height):
    added = fused_boxes(boxes, frame, full, tile, initial)
    coords, scores = tile[frame]
    overlap = overlaps_xyxy(coords[scores >= verify[2]], boxes).max(axis=0, initial=0.)
    mask = keep_verified(verify, score, boxes[:, 3] - boxes[:, 1], covered(boxes, roi, width, height), overlap)
    checked = fused_boxes(boxes[mask], frame, full, tile, initial)
    coords, scores, votes = bridge(frame, full, roi)
    take = select_additions(gap, scores, coords[:, 3] - coords[:, 1], votes,
                            overlaps_xyxy(coords, checked).max(axis=1, initial=0.), overlaps_xyxy(coords, coords))
    interpolated = np.concatenate((checked, coords[take]))
    return added, checked, interpolated


@njit(cache=True)
def score_order(overlap, thresholds):
    return match_indices(overlap, thresholds)


def check_one(pred, truth):
    matches = score_order(overlaps_xyxy(pred, truth), EVAL_IOUS)
    tp = (matches >= 0).sum(axis=1)
    return np.column_stack((tp, len(pred) - tp, len(truth) - tp))


def score_ap_frame(pred, confidence, truth, cid):
    order = np.argsort(-confidence, kind='stable')
    values = np.empty(len(pred), dtype=AP_DTYPE)
    values['label'] = cid
    values['score'] = confidence[order]
    values['matched'] = score_order(overlaps_xyxy(pred[order], truth), AP_THRESHOLDS).T >= 0
    return values


def process_video(video, frames, stages, archive, labels, rois, source, patch, dense_rules):
    length = len(frames)
    raw, offsets = load_predictions(video, length, source['checkpoint_sha256'])
    settings = [source['coco'][name]['settings'] for name in ('stock_025_070', 'best_per_class', 'temporal')]
    whole = {nms: {cid: whole_stream(raw, offsets, cid, nms) for cid in range(5)}
             for nms in (.10, .20, .30, .70)}
    person_moto = [whole[settings[2][name]['nms']][cid] for cid, name in enumerate(CLASSES[:2])]
    coco_tiles = coco.read_tiles(video, frames, 'full', coco.report('baseline'))
    m05_tiles = read_tiles('full', video, frames, patch)
    crop_rules = [[np.asarray(source['coco'][k]['settings'][cid]) for k in ('tiles_add', 'tiles_verify', 'tiles_gap')]
                  for cid in range(2)]
    trucks = switch_trucks(video, frames, raw, offsets, labels, archive, rois, source)
    cached = {i: unpack(folder / f'{video}.npz', frames) for i, (folder, _) in enumerate(stages) if folder is not None}
    ancestor, auxiliary, m05_main, broad, _ = joint.video_data(video, length, 'dense', source, patch, stages[15][0])
    detail = source_tiles('coco', 'full_stride2', video, frames[::2], source['checkpoint_sha256'], patch['original_labels_sha256'])
    # Step 17 onward builds on step 15, while step 16 records the coarse-grid operating output.
    fusion_rules = fusion.read_rules()[1]
    config = read('hybrid_box_fusion_025/summary.json')['configuration']
    saved_fusion = fusion.read_evidence(video, length, json.dumps(config['source'], sort_keys=True))
    merged = [[fusion.fused_frame(saved_fusion[cid], j, *fusion_rules[cid]) for j in frames] for cid in range(2)]
    m05_raw = {cid: [] for cid in range(5)}
    for rows, pos, _ in cached_batches(video, length, patch):
        for a, b in zip(pos[:-1], pos[1:], strict=True):
            for cid in range(5):
                m05_raw[cid].append(per_class(rows[a:b], cid))
    all_counts = np.zeros((20, 2, 5, 3), dtype=np.int64)
    ap = [[] for _ in stages]
    direct = np.zeros((20, 5), dtype=np.int64)
    with labels.open(f'labels/roi/{video}.jsonl') as lines:
        for frame, line in enumerate(lines):
            record = json.loads(line)
            assert record['frame_idx'] == frame
            gt, gt_cls, _ = label_arrays(record)
            roi = rois[video](frame)
            for cid, name in enumerate(CLASSES):
                truth = gt[gt_cls == cid]
                base = [sorted_filtered(whole[config[name]['nms']][cid], frame, config[name]['confidence'], roi)
                        for config in settings[:2]]
                if cid < 2:
                    observations = person_moto[cid]
                    temporal, scores = baseline_boxes(frame, observations, roi, settings[2][f'{name}_rule'], with_scores=True)
                    crops = early_crops(temporal, scores, observations, coco_tiles[cid], *crop_rules[cid],
                                        frame, roi, record['width'], record['height'])
                    additive = merged[cid][frame]
                    prune = fusion.filter_boxes(additive, fusion.refined_tracks(merged[cid], frame),
                                                config['prune'][cid])
                    stage78 = (additive[:, :4], additive[prune, :4])
                else:
                    temporal = trucks[frame] if cid == 4 else base[1][0]
                    crops = (temporal,) * 3
                    stage78 = (shape_like(cached[6][frame], cid),) * 2
                support, lifespan = joint.frame_support(frame, cid, ancestor[cid], auxiliary, m05_main, broad, roi)
                transform, rule = dense_rules[name]
                boxes = support.baseline(transform, lifespan)
                keep = joint.add_indices(np.asarray(rule), *support.args(boxes))
                coarse = np.concatenate((boxes, support.boxes[keep]))
                output = {0: base[0][0], 1: base[1][0], 2: temporal, **dict(zip((3, 4, 5), crops)),
                          7: stage78[0], 8: stage78[1], 16: coarse}
                output.update((step, shape_like(arrays[frame], cid)) for step, arrays in cached.items())

                native = whole[.20 if cid == 4 else settings[2][name]['nms']][cid][frame]
                large = coco_tiles[cid].get(frame, EMPTY) if cid < 2 else EMPTY
                m05_crop = m05_tiles[cid].get(frame, EMPTY) if cid < 2 else EMPTY
                small = detail[cid].get(frame, EMPTY) if cid < 2 else EMPTY
                ranked_sources = {2: (native,), 3: (native, large), 6: (native, large, m05_raw[cid][frame], m05_crop),
                                  15: (native, large, m05_raw[cid][frame], m05_crop, small),
                                  16: (native, large, m05_raw[cid][frame], m05_crop, small, auxiliary[cid][frame][0])}
                rank_key = 2
                for step in range(20):
                    pred = output[step]
                    all_counts[step, :, cid] += check_one(pred, truth)
                    if step < 2:
                        confidence = base[step][1]
                    else:
                        if step in ranked_sources:
                            rank_key = step
                        confidence = evidence_rank(pred, ranked_sources[rank_key])
                    direct[step, cid] += np.count_nonzero(confidence)
                    ap[step].append(score_ap_frame(pred, confidence, truth, cid))
    return all_counts, [np.concatenate(rows) for rows in ap], direct


def summarize(rows, totals, positive):
    result = {}
    for cid, name in enumerate(CLASSES):
        cls = rows[rows['label'] == cid]
        values = [interpolated_ap(cls['score'], matched, totals[cid]) for matched in cls['matched'].T]
        assert all(v is not None for v in values)
        result[name] = dict(AP50=values[0], AP50_95=float(np.mean(values)), supported=int(positive[cid]), total=len(cls))
    return dict(mAP50=float(np.mean([x['AP50'] for x in result.values()])),
                mAP50_95=float(np.mean([x['AP50_95'] for x in result.values()])), by_class=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', action='append')
    args = parser.parse_args()
    source, _, patch, _ = source_configs()
    stages = protocol(source)
    grid = read('joint_micro_optimization/dense/grid.json')['selected_policies']
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / 'ap_videos'
    cache.mkdir(exist_ok=True)
    total, signals, predictions = [], [], []
    start = time.perf_counter()
    with zipfile.ZipFile(LABELS) as labels, zipfile.ZipFile(ARCHIVE) as archive:
        manifest, rois = manifest_and_rois(archive)
        for vid in sorted(args.video or manifest['videos_included']):
            target = cache / f'{vid}.npz'
            length = manifest['per_video'][vid]['frames']
            if target.exists():
                with np.load(target, allow_pickle=False) as data:
                    assert data['labels'].item() == patch['patched_labels_sha256']
                    counts, score, support = data['counts'], [data[f'step{i}'] for i in range(20)], data['support']
            else:
                counts, score, support = process_video(vid, np.arange(length), stages, archive, labels, rois, source, patch, grid)
                staged = target.with_suffix('.part')
                with staged.open('wb') as file:
                    np.savez_compressed(file, counts=counts, labels=patch['patched_labels_sha256'], support=support,
                                       **{f'step{i}': a for i, a in enumerate(score)})
                staged.replace(target)
            total.append(counts)
            signals.append(support)
            predictions.append(score)
            print(f'{vid}: recovered operating outputs and scored AP | {time.perf_counter() - start:.1f}s', flush=True)
    if args.video:
        return
    total = sum(total)
    expected = np.asarray([[[[p[str(iou)]['by_class'][name][key] for key in KEYS] for name in CLASSES]
                            for iou in EVAL_IOUS] for _, p in stages])
    np.testing.assert_array_equal(total, expected)
    support = sum(signals)
    reports = []
    for i in range(20):
        cls = summarize(np.concatenate([p[i] for p in predictions]), total[i, 0, :, 0] + total[i, 0, :, 2], support[i])
        reports.append(dict(stage=i, **cls, by_iou=stages[i][1]))
    write_json(OUT / 'output_ap.json', dict(frames=manifest['frames_total'], labels_sha256=patch['patched_labels_sha256'],
        scope='AP of the retained operating outputs. Native detector confidence for stages 0 and 1; reconstructed detector support scores thereafter.',
        ranking='maximum same-class detector score times IoU for matching raw boxes at IoU >= 0.30; only detector inputs introduced by that stage; unsupported boxes get zero; stable tie order',
        ious=AP_THRESHOLDS.tolist(), stages=reports))
    print('Verified all published TP, FP, and FN before AP score ordering', flush=True)


if __name__ == '__main__':
    main()
