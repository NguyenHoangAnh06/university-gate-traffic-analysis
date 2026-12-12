"""Evaluate confidence, crop validation, NMS, and spatial proposals on CampusFlow."""

import argparse
import json
from collections import Counter
import zipfile

from numba import njit
import numpy as np
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights

import campusflow_coco_refine as coco
from campusflow_coco_refined_baseline import EVAL_IOUS, NMS, load_predictions
from campusflow_detail_refine import interpolate_tiles, source_tiles
from campusflow_hybrid_verify import load_frame_boxes, save_frame_boxes, source_configs
from campusflow_m04_ablation import ARCHIVE, CLASSES, manifest_and_rois, saved
from campusflow_m04_ablation_score import label_arrays, match_indices, overlaps_xyxy
from campusflow_m05_frame_predictions import CHUNK, PREDICTIONS
from campusflow_m05_score_tiles import per_class, read_tiles
from campusflow_m05_tiled_inference import DETAIL_OUT, detail_regions, regions
from campusflow_m05_truck_tracks import LABELS
from campusflow_relabel_eval import class_and_micro
from campusflow_report_transfer_inference import OUT, report_crops, sample_frames
from campusflow_track_refine import score_saved
from kaggle_baselines.runtime import write_json


ROLE = ('coco', 'm05', 'm05', 'coco', 'm05')
EMPTY = np.empty((0, 4)), np.empty(0)
IOU_KEYS = tuple(map(str, EVAL_IOUS))


def source_rows(video, frames, coco_summary, patch):
    whole = coco_summary['coco']['temporal']['settings']
    rows, offsets = load_predictions(video, len(frames), coco_summary['checkpoint_sha256'])
    coco_boxes = {}
    for cid in (0, 3):
        n = NMS.tolist().index(whole[CLASSES[cid]]['nms'])
        coco_boxes[cid] = [per_class(rows[a:b], cid) for a, b in offsets[:, n:n + 2]]
    m05_boxes = {cid: [] for cid in (1, 2, 4)}
    for lo in range(0, len(frames), CHUNK):
        path = PREDICTIONS / f'{video}_{lo:06d}.npz'
        data, bounds, signature = load_frame_boxes(path, frames[lo:lo + CHUNK])
        assert json.loads(signature) == {'checkpoint_sha256': patch['checkpoint_sha256'],
                                         'labels_sha256': patch['original_labels_sha256'], 'nms': .20}
        for a, b in zip(bounds[:-1], bounds[1:], strict=True):
            for cid in m05_boxes:
                m05_boxes[cid].append(per_class(data[a:b], cid))
    broad_coco, _ = coco.read_tiles(video, frames, 'full', coco.report('baseline'))
    _, broad_m05 = read_tiles('full', video, frames, patch)
    detail = source_tiles('coco', 'full_stride2', video, frames[::2], coco_summary['checkpoint_sha256'],
                          patch['original_labels_sha256'])
    return {**coco_boxes, **m05_boxes}, (broad_coco, broad_m05), detail


def spatial_rows(video, frames, phase, patch, coco_summary):
    streams = {}
    v2_url = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1.url
    v2_hash_prefix = v2_url.rsplit('-', 1)[1].split('.')[0]
    for model, checkpoint in (('coco', coco_summary['checkpoint_sha256']), ('m05', patch['checkpoint_sha256']),
                              ('coco_v2', v2_hash_prefix)):
        for source in ('native', 'highres', 'crop'):
            directory = OUT / phase / model
            first = directory / f'{source}_{video}_000000.npz'
            if not first.exists():
                continue
            with np.load(first, allow_pickle=False) as cache:
                stride = json.loads(cache['signature'].item()).get('stride', 1)
            sampled = frames[::stride]
            data = {}
            for lo in range(0, len(sampled), 200):
                rows, offsets, signature = load_frame_boxes(directory / f'{source}_{video}_{lo:06d}.npz', sampled[lo:lo + 200])
                signature = json.loads(signature)
                assert signature['checkpoint'].startswith(checkpoint) and signature['source'] == source
                assert signature['roi'] == patch['original_labels_sha256']
                assert signature.get('stride', 1) == stride
                data.update((frame, rows[a:b]) for frame, a, b in zip(sampled[lo:lo + 200], offsets[:-1], offsets[1:], strict=True))
            streams[model, source] = data
            if model == 'coco_v2' and source == 'native' and stride > 1:
                streams[model, 'bridged'] = {
                    cid: interpolate_tiles({int(i): per_class(rows, cid) for i, rows in data.items()}, frames, stride)
                    for cid in (0, 3)
                }
    return streams


def concatenate(a, b):
    return np.concatenate((a[0], b[0])), np.concatenate((a[1], b[1]))


def covered(boxes, tiles, margin=16):
    keep = np.zeros(len(boxes), dtype=bool)
    for x, y, right, bottom in tiles:
        keep |= ((boxes[:, 0] >= x + margin) & (boxes[:, 1] >= y + margin)
                 & (boxes[:, 2] <= right - margin) & (boxes[:, 3] <= bottom - margin))
    return keep


def provenance(boxes, full, crop):
    """Attribute geometry to a source only for near-identical, unambiguous boxes."""
    scores = np.full(len(boxes), np.nan)
    kind = np.full(len(boxes), -1)
    best = []
    for coords, conf in (full, crop):
        matrix = overlaps_xyxy(boxes, coords)
        if len(coords):
            idx = matrix.argmax(axis=1)
            best.append((matrix[np.arange(len(boxes)), idx], conf[idx]))
        else:
            best.append((np.zeros(len(boxes)), np.zeros(len(boxes))))
    for source, ((iou, conf), (other, _)) in enumerate((best, best[::-1])):
        found = (iou >= .98) & ((other < .98) | (iou > other + .005))
        scores[found] = conf[found]
        kind[found] = source
    return kind, scores


def inherited_geometry(pred, smoothed, original):
    """Follow the order preserved by smoothing and the final detail-add pass."""
    assert len(smoothed) == len(original) <= len(pred)
    np.testing.assert_array_equal(pred[:len(smoothed)], smoothed)
    return np.concatenate((original, pred[len(original):]))


@njit(cache=True)
def suppress(overlap, order, selected, limit):
    keep = selected.copy()
    for pos, idx in enumerate(order):
        if keep[idx]:
            for other in order[pos + 1:]:
                if overlap[idx, other] >= limit:
                    keep[other] = False
    return keep


def rulebook(cid, spatial):
    rules = {'baseline': ('baseline', ())}

    def add(group, values):
        for params in values:
            name = group + '/' + '/'.join(map(str, params))
            rules[name] = (group, params)

    if cid < 2:
        add('floors', ((.10, .50), (.08, .24), (.10, .24), (.12, .35), (.15, .35)))
        add('confirm', ((.10, .15, .08, .50), (.05, .12, .08, .50), (.05, .18, .08, .50),
                        (.08, .20, .12, .50), (.08, .20, .10, .60)))
    if cid >= 3:
        add('heavy', ((.25,), (.35,), (.45,), (.55,), (.65,), (.79,), (.85,), (.90,)))
    add('nms', ((.55,), (.45,), (.65,), (.75,), (.85,)))
    add('nms_rank', ((.55,), (.45,), (.65,), (.75,), (.85,)))
    if spatial:
        add('spatial_native', ((.10,), (.25,), (.50,), (.70,)))
        add('spatial_highres', ((.10,), (.25,), (.50,), (.70,)))
        add('add_native', ((.25, .35), (.50, .35), (.70, .45)))
        add('add_highres', ((.25, .35), (.50, .35), (.70, .45)))
        if cid in (0, 3):
            add('spatial_v2', ((.10,), (.25,), (.50,), (.70,)))
            add('add_v2', ((.25, .35), (.50, .35), (.70, .45), (.60, .35), (.80, .35), (.90, .35)))
            add('add_v2bridge', ((.25, .35), (.50, .35), (.70, .45), (.60, .35), (.80, .35), (.90, .35)))
            add('v2verified', ((.50, .35, .05, .30), (.50, .35, .10, .35), (.70, .35, .10, .35)))
            if cid == 0:
                add('v2small', ((.50, .35), (.60, .35), (.70, .35)))
        if cid < 2:
            add('add_crop', ((.50, .45), (.35, .45), (.24, .35), (.16, .35)))
            add('confirm_report_crop', ((.10, .15, .08, .50), (.05, .18, .08, .50)))
    return rules


class FrameClass:
    def __init__(self, before, truth, identity_boxes, full, crop, coverage, spatial, report_coverage):
        self.before = before
        self.truth = truth
        self.kind, self.scores = provenance(identity_boxes, full, crop)
        self.order = np.argsort(-np.nan_to_num(self.scores, nan=-1.), kind='stable')
        self.order = self.order[self.kind[self.order] >= 0]
        self.overlap_between = overlaps_xyxy(before, before)
        self.truth_overlap = overlaps_xyxy(before, truth)
        self.full, self.crop, self.coverage = full, crop, coverage
        self.spatial, self.report_coverage = spatial, report_coverage
        self.area = np.prod(before[:, 2:] - before[:, :2], axis=1)

    def apply(self, rule):
        group, parameters = rule
        keep = np.ones(len(self.before), dtype=bool)
        new = np.empty((0, 4))
        if group == 'floors':
            for source, threshold in enumerate(parameters):
                keep &= (self.kind != source) | (self.scores >= threshold)
        elif group == 'heavy':
            keep = (self.kind != 0) | (self.scores >= parameters[0])
        elif group in ('confirm', 'confirm_report_crop'):
            low, high, evidence_floor, agreement = parameters
            crop, coverage = (self.crop, self.coverage) if group == 'confirm' else (self.spatial['crop'], self.report_coverage)
            eligible = (self.kind == 0) & (self.scores >= low) & (self.scores < high) & (self.area <= 96 ** 2) & coverage
            if eligible.any():
                hit = overlaps_xyxy(self.before[eligible], crop[0][crop[1] >= evidence_floor]).max(axis=1, initial=0.)
                keep[eligible] = hit >= agreement
        elif group == 'nms':
            keep = suppress(self.overlap_between, self.order, keep, parameters[0])
        elif group == 'nms_rank':
            keep = suppress(self.overlap_between, np.arange(len(self.before)), keep, parameters[0])
        elif group.startswith('spatial_'):
            boxes, scores = self.spatial[group.removeprefix('spatial_')]
            keep[:] = False
            new = boxes[scores >= parameters[0]]
        elif group.startswith('add_') or group in ('v2verified', 'v2small'):
            cutoff, overlap = parameters[:2]
            source = 'v2' if group in ('v2verified', 'v2small') else group.removeprefix('add_')
            boxes, scores = self.spatial[source]
            ok = scores >= cutoff
            if group == 'v2small':
                ok &= np.prod(boxes[:, 2:] - boxes[:, :2], axis=1) <= 96 ** 2
            if group == 'v2verified':
                evidence_floor, agreement = parameters[2:]
                candidate = boxes[ok]
                support = np.zeros(len(candidate), dtype=bool)
                for coords, conf in (self.full, self.crop):
                    support |= overlaps_xyxy(candidate, coords[conf >= evidence_floor]).max(axis=1, initial=0.) >= agreement
                ok[ok] = support
            boxes, scores = boxes[ok], scores[ok]
            # Use the current pipeline as anti-duplicate anchors, even after recovery and smoothing.
            ok = overlaps_xyxy(boxes, self.before).max(axis=1, initial=0.) < overlap
            order = np.argsort(-scores, kind='stable')
            new = boxes[order[suppress(overlaps_xyxy(boxes, boxes), order, ok, overlap)[order]]]
        return keep, new

    def counts(self, mask, new):
        overlap = self.truth_overlap[mask]
        if len(new):
            overlap = np.concatenate((overlap, overlaps_xyxy(new, self.truth)))
        tp = (match_indices(overlap, EVAL_IOUS) >= 0).sum(axis=1)
        return np.column_stack((tp, len(overlap) - tp, len(self.truth) - tp))


def select(counts):
    # Maximize per-class F1 at the primary IoU, then use stricter IoU.
    def quality(pair):
        name, score = pair
        f1 = 2 * score[:, 0] / np.maximum(1, 2 * score[:, 0] + score[:, 1] + score[:, 2])
        return *f1, name == 'baseline'
    return max(counts.items(), key=quality)[0]


def select_micro(pool):
    """Optimize the ratio of summed counts over the finite per-class choices."""
    ratio = 0.
    previous = None
    while True:
        choices = []
        for options in pool:
            def quality(pair):
                name, values = pair
                tp, fp, fn = values[0]
                return 2 * tp - ratio * (2 * tp + fp + fn), name == 'baseline'
            choices.append(max(options.items(), key=quality)[0])
        if choices == previous:
            return choices
        tp, fp, fn = sum(pool[cid][name][0] for cid, name in enumerate(choices))
        updated = 2 * tp / max(1, 2 * tp + fp + fn)
        if abs(updated - ratio) < 1e-13:
            return choices
        ratio, previous = updated, choices


def measure_class(cid, frame, pred, gt, identity_boxes, raw, broad, detail, coverage, report_coverage, spatial, roi):
    crops = broad[cid].get(frame, EMPTY) if cid < 2 else EMPTY
    if cid < 2:
        crops = concatenate(crops, detail[cid].get(frame, EMPTY))
    streams = {name: per_class(data[frame], cid) for (model, name), data in spatial.items() if model == ROLE[cid]}
    if cid in (0, 3) and ('coco_v2', 'native') in spatial:
        rows = spatial['coco_v2', 'native'].get(frame)
        streams['v2'] = per_class(rows, cid) if rows is not None else EMPTY
        if ('coco_v2', 'bridged') in spatial:
            boxes, scores = spatial['coco_v2', 'bridged'][cid].get(frame, EMPTY)
            inside = saved.in_roi(boxes, roi)
            streams['v2bridge'] = boxes[inside], scores[inside]
    return FrameClass(pred, gt, identity_boxes, raw[cid][frame], crops, coverage, streams, report_coverage)


def run_video(video, length, roi_for, annotations, base_dir, phase, coco_summary, patch, choice=None, unseen=None):
    frames = np.arange(length)
    wanted = sample_frames(length) if phase == 'pilot' else frames
    predictions, offsets, signature = load_frame_boxes(base_dir / f'{video}.npz', frames)
    parent = json.loads((base_dir.parent / 'summary.json').read_text())['source_baseline']
    # The winning run appends detail boxes after the smoothed predictions in each class.
    smoothed_dir = DETAIL_OUT / parent.replace('\\', '/').split('/')[-1]
    original_dir = DETAIL_OUT / smoothed_dir.name.removeprefix('smooth_')
    smoothed, smooth_offsets, _ = load_frame_boxes(smoothed_dir / 'predictions' / f'{video}.npz', frames)
    original, original_offsets, _ = load_frame_boxes(original_dir / 'predictions' / f'{video}.npz', frames)
    raw, broad, detail = source_rows(video, frames, coco_summary, patch)
    spatial = spatial_rows(video, wanted, phase, patch, coco_summary) if phase in ('pilot', 'full') else {}
    rules = [rulebook(cid, bool(spatial)) for cid in range(5)]
    if spatial:
        for cid, stream in enumerate(rules):
            available = {source for model, source in spatial if model == ROLE[cid]}
            if cid in (0, 3) and ('coco_v2', 'native') in spatial:
                available.add('v2')
            if cid in (0, 3) and ('coco_v2', 'bridged') in spatial:
                available.add('v2bridge')
                rules[cid] = {name: rule for name, rule in rules[cid].items() if rule[0] != 'spatial_v2'}
            rules[cid] = {name: rule for name, rule in stream.items()
                          if rule[0].split('_')[0] not in ('spatial', 'add') or rule[0].split('_')[-1] in available}
            if 'crop' not in available:
                rules[cid] = {name: rule for name, rule in rules[cid].items() if rule[0] != 'confirm_report_crop'}
            if 'v2' not in available:
                rules[cid] = {name: rule for name, rule in rules[cid].items() if rule[0] not in ('v2verified', 'v2small')}
    if choice:
        rules = [{name: rules[cid][name]} for cid, name in enumerate(choice)]
    totals = [{name: np.zeros((2, 3), dtype=np.int64) for name in stream} for stream in rules]
    unseen_totals = [{name: np.zeros((2, 3), dtype=np.int64) for name in names if name in rules[cid]}
                     for cid, names in enumerate(unseen or [])]
    pilot_frames = set(sample_frames(length)) if unseen else set()
    sources = [Counter() for _ in range(5)]
    outputs = []
    wanted_set = set(wanted)
    with annotations.open(f'labels/roi/{video}.jsonl') as reader:
        for frame, line in enumerate(reader):
            if frame not in wanted_set:
                continue
            label = json.loads(line)
            assert label['frame_idx'] == frame and label['video_id'] == video
            truth, gt_classes, _ = label_arrays(label)
            current = predictions[offsets[frame]:offsets[frame + 1]]
            smooth_frame = smoothed[smooth_offsets[frame]:smooth_offsets[frame + 1]]
            original_frame = original[original_offsets[frame]:original_offsets[frame + 1]]
            roi = roi_for(frame)
            width, height = label['width'], label['height']
            layouts = regions(roi, width, height)
            if frame % 2 == 0:
                layouts += detail_regions(roi, width, height)
            updated = []
            for cid, stream in enumerate(rules):
                pred = current[current[:, 4] == cid, :4]
                identity_boxes = pred
                if cid < 2:
                    identity_boxes = inherited_geometry(pred, smooth_frame[smooth_frame[:, 4] == cid, :4],
                                                        original_frame[original_frame[:, 4] == cid, :4])
                measure = measure_class(cid, frame, pred, truth[gt_classes == cid], identity_boxes, raw, broad, detail,
                                        covered(pred, layouts), covered(pred, report_crops(width, height)), spatial, roi)
                sources[cid].update(map(int, measure.kind))
                for name, rule in stream.items():
                    keep, new = measure.apply(rule)
                    counts = measure.counts(keep, new)
                    totals[cid][name] += counts
                    if unseen_totals and frame not in pilot_frames and name in unseen_totals[cid]:
                        unseen_totals[cid][name] += counts
                if choice:
                    boxes = np.concatenate((pred[keep], new))
                    updated.append(np.column_stack((boxes, np.full(len(boxes), cid))))
            if choice:
                outputs.append(np.concatenate(updated))
    if choice:
        return np.stack([next(iter(row.values())) for row in totals], axis=1), outputs, signature
    return totals, sources, unseen_totals


def describe(matrix):
    return {key: class_and_micro(matrix[i]) for i, key in enumerate(IOU_KEYS)}


def v2_protocol(root, phase, videos):
    paths = [root / phase / 'coco_v2' / f'native_{v}_000000.npz' for v in sorted(videos)]
    signatures = []
    for path in paths:
        if not path.is_file():
            if phase == 'full':
                raise FileNotFoundError(f'Missing COCO V2 cache: {path}')
            continue
        with np.load(path, allow_pickle=False) as cached:
            signatures.append(json.loads(cached['signature'].item()))
    if not signatures:
        return None
    assert all(record == signatures[0] for record in signatures)
    return signatures[0]


def paired_delta(before, after):
    """Resample whole videos and use the same draws for the two pipelines."""
    names = sorted(before)
    draws = np.random.default_rng(263).integers(0, len(names), size=(4000, len(names)))

    def f1(draw_counts):
        tp, fp, fn = np.moveaxis(draw_counts, -1, 0)
        return 2 * tp / np.maximum(1, 2 * tp + fp + fn)

    start = np.stack([before[v].sum(axis=1) for v in names])
    end = np.stack([after[v].sum(axis=1) for v in names])
    differences = f1(end[draws].sum(axis=1)) - f1(start[draws].sum(axis=1))
    intervals = np.quantile(differences, [.025, .975], axis=0).T
    return dict(zip(IOU_KEYS, intervals.tolist(), strict=True))


def process(root, annotations, manifest, rois, base_dir, phase, source, patch):
    per_video, unseen_by_video = {}, {}
    provenance_counts = [Counter() for _ in range(5)]
    unseen, fixed_runs = None, {}
    model_protocol = v2_protocol(root, phase, manifest['videos_included'])
    if phase == 'full':
        pilot = json.loads((root / 'pilot.json').read_text())
        pilot_rules = pilot['experiments']['add_v2']['tuned_rules']
        fixed_runs = {'pilot_locked_v2': [pilot_rules[name] for name in CLASSES]}
        fixed_runs['pilot_locked_v2_interpolated'] = [rule.replace('add_v2/', 'add_v2bridge/')
                                                     for rule in fixed_runs['pilot_locked_v2']]
        unseen = [{'baseline', *(rules[cid] for rules in fixed_runs.values())} for cid in range(5)]
    for video in sorted(manifest['videos_included']):
        length = manifest['per_video'][video]['frames']
        per_video[video], counts, unseen_by_video[video] = run_video(video, length, rois[video], annotations, base_dir,
                                                                    phase, source, patch, unseen=unseen)
        for aggregate, counter in zip(provenance_counts, counts, strict=True):
            aggregate.update(counter)
        print(f'{phase} scored {video}', flush=True)

    def stack(videos, choice, values=per_video):
        return np.sum([np.stack([values[v][cid][name] for cid, name in enumerate(choice)], axis=1)
                       for v in videos], axis=0)

    def aggregate(videos, groups=None):
        return [{name: sum(per_video[v][cid][name] for v in videos) for name, (group, _) in
                 rulebook(cid, phase != 'cached').items() if (groups is None or group in groups)
                 and all(name in per_video[v][cid] for v in per_video)} for cid in range(5)]

    baseline = ['baseline'] * 5
    reference = stack(per_video, baseline)
    baseline_video = {v: stack([v], baseline) for v in per_video}
    campuses = sorted({v.split('_')[0] for v in per_video})
    groups = ('floors', 'confirm', 'heavy', 'nms', 'nms_rank', 'spatial_native', 'spatial_highres', 'add_native', 'add_highres',
              'add_crop', 'confirm_report_crop', 'spatial_v2', 'add_v2', 'add_v2bridge', 'v2verified', 'v2small', 'all')
    summary = {'phase': phase, 'frames': sum(manifest['per_video'][v]['frames'] if phase != 'pilot' else
                                             len(sample_frames(manifest['per_video'][v]['frames'])) for v in per_video),
               'labels_sha256': patch['patched_labels_sha256'], 'baseline': describe(reference),
               'auxiliary_model_protocol': model_protocol,
               'baseline_by_video': {v: describe(counts) for v, counts in baseline_video.items()},
               'sources': dict(zip(CLASSES, provenance_counts, strict=True)), 'experiments': {}}
    if phase != 'pilot':
        baseline_summary = json.loads((base_dir.parent / 'summary.json').read_text())['by_iou']
        for i, key in enumerate(IOU_KEYS):
            expected = [[baseline_summary[key]['by_class'][cid][metric] for metric in ('TP', 'FP', 'FN')] for cid in CLASSES]
            np.testing.assert_array_equal(reference[i], expected)
    if phase == 'full':
        unseen_baseline = {v: stack([v], baseline, unseen_by_video) for v in per_video}
        summary['outside_pilot_frames'] = summary['frames'] - pilot['frames']
        summary['outside_pilot_baseline'] = describe(sum(unseen_baseline.values()))
        summary['locked'] = {}
        for key, choice in fixed_runs.items():
            if not all(name in per_video[next(iter(per_video))][cid] for cid, name in enumerate(choice)):
                continue
            by_video = {v: stack([v], choice) for v in per_video}
            holdback = {v: stack([v], choice, unseen_by_video) for v in per_video}
            summary['locked'][key] = dict(rules=dict(zip(CLASSES, choice, strict=True)), by_iou=describe(stack(per_video, choice)),
                                          by_video={v: describe(counts) for v, counts in by_video.items()},
                                          outside_pilot=describe(sum(holdback.values())),
                                          delta_f1_ci95_clip_bootstrap=paired_delta(baseline_video, by_video))
    for group in groups:
        allowed = None if group == 'all' else {'baseline', group}
        pool = aggregate(per_video, allowed)
        if all(len(options) == 1 for options in pool):
            continue
        picks = select_micro(pool)
        macro = [select(options) for options in pool]
        fixed = [next((name for name in options if name != 'baseline'), 'baseline') for options in pool]
        held = {}
        for campus in campuses:
            train = [v for v in per_video if not v.startswith(campus + '_')]
            held[campus] = select_micro(aggregate(train, allowed))
        results = {v: stack([v], held[v.split('_')[0]]) for v in per_video}
        summary['experiments'][group] = dict(tuned_rules=dict(zip(CLASSES, picks, strict=True)), tuned=describe(stack(per_video, picks)),
                                             class_f1_rules=dict(zip(CLASSES, macro, strict=True)), class_f1=describe(stack(per_video, macro)),
                                             fixed_rules=dict(zip(CLASSES, fixed, strict=True)), fixed=describe(stack(per_video, fixed)),
                                             held_rules={campus: dict(zip(CLASSES, values, strict=True)) for campus, values in held.items()},
                                             held=describe(sum(results.values())), held_by_video={v: describe(m) for v, m in results.items()},
                                             held_delta_f1_ci95_clip_bootstrap=paired_delta(baseline_video, results),
                                             candidates={cid: {name: [para.tolist() for para in counts] for name, counts in options.items()}
                                                         for cid, options in zip(CLASSES, pool, strict=True)})
    write_json(root / f'{phase}.json', summary)
    return summary


def export(root, annotations, manifest, rois, base_dir, source, patch, phase, variant):
    summary = json.loads((root / f'{phase}.json').read_text())
    if variant in summary.get('locked', {}):
        experiment = summary['locked'][variant]
        expected = experiment['by_video']
        choices = dict.fromkeys({v.split('_')[0] for v in manifest['videos_included']}, experiment['rules'])
    else:
        experiment = summary['experiments'][variant]
        expected = experiment['held_by_video']
        choices = experiment['held_rules']
    output = root / f'predictions_{variant}'
    output.mkdir(exist_ok=True)
    totals = {}
    for video in sorted(manifest['videos_included']):
        length = manifest['per_video'][video]['frames']
        rules = choices[video.split('_')[0]]
        counts, rows, lineage = run_video(video, length, rois[video], annotations, base_dir, phase, source, patch,
                                          choice=[rules[name] for name in CLASSES])
        frames = np.arange(length)
        target = output / f'{video}.npz'
        save_frame_boxes(target, frames, rows, json.dumps(dict(parent=json.loads(lineage), rules=rules,
                                                               auxiliary_model_protocol=summary.get('auxiliary_model_protocol')),
                                                        sort_keys=True))
        totals[video] = score_saved(target, frames, video, annotations)
        np.testing.assert_array_equal(totals[video], counts)
        assert describe(counts) == expected[video]
        print(f'Verified saved predictions {video}', flush=True)
    write_json(root / f'verified_{variant}.json', dict(frames=summary['frames'], labels_sha256=summary['labels_sha256'],
                                                     by_iou=describe(sum(totals.values())), by_video={v: describe(m) for v, m in totals.items()},
                                                     rules=choices, parent=str(base_dir), output=str(output),
                                                     auxiliary_model_protocol=summary.get('auxiliary_model_protocol')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('cached', 'pilot', 'full', 'export'))
    parser.add_argument('--phase', choices=('cached', 'full'), default='full', help='Source phase for export')
    parser.add_argument('--variant', default='pilot_locked_v2', help='Experiment or locked recipe to export')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    winner = json.loads((DETAIL_OUT / 'summary.json').read_text())
    base_dir = DETAIL_OUT.parent / winner['experiments'][winner['winner']]['report']
    base_dir = base_dir.parent / 'predictions'
    source, _, patch, _ = source_configs()
    with zipfile.ZipFile(ARCHIVE) as images, zipfile.ZipFile(LABELS) as annotations:
        manifest, rois = manifest_and_rois(images)
        if args.stage == 'export':
            export(OUT, annotations, manifest, rois, base_dir, source, patch, args.phase, args.variant)
        else:
            process(OUT, annotations, manifest, rois, base_dir, args.stage, source, patch)


if __name__ == '__main__':
    main()
