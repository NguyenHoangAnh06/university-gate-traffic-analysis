"""Optimize class-wise geometry and auxiliary detection rules for CampusFlow micro-F1."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import time
import zipfile

from numba import njit
import numpy as np

from campusflow_coco_refined_baseline import EVAL_IOUS
from campusflow_hybrid_verify import load_frame_boxes, save_frame_boxes, source_configs
from campusflow_m04_ablation import ARCHIVE, CLASSES, manifest_and_rois, saved
from campusflow_m04_ablation_score import label_arrays, match_indices, overlaps_xyxy
from campusflow_m05_score_tiles import per_class
from campusflow_m05_tiled_inference import DETAIL_OUT
from campusflow_m05_truck_tracks import LABELS
from campusflow_relabel_eval import DESTINATION
from campusflow_report_transfer import describe, paired_delta, select_micro, source_rows, spatial_rows, suppress
from campusflow_track_refine import score_saved
from kaggle_baselines.runtime import write_json


OUT = DESTINATION / 'joint_micro_optimization'
EMPTY_BOXES = np.empty((0, 4), dtype=np.float64)
EMPTY = EMPTY_BOXES, np.empty(0, dtype=np.float64)
BASE = ('identity',)
DISABLED = (1.1, .35, 0, 0., 0, 1.1, 0.)
ADDITION_FIELDS = ('confidence_direct', 'max_baseline_overlap', 'min_temporal_votes', 'min_other_source_overlap',
                   'height_gate', 'confidence_interpolated', 'auxiliary_nms_iou', 'small_box_confidence_delta',
                   'confidence_discount_with_other_source', 'confidence_discount_with_two_temporal_votes')


def add_rules():
    # Confidence, overlap with baseline, temporal votes, raw-model evidence, size gate,
    # interpolated confidence and auxiliary-to-auxiliary duplicate overlap.
    rules = [DISABLED, (.50, .35, 0, 0., 0, 1.1, .35), (.70, .45, 0, 0., 0, 1.1, .45),
             (.80, .35, 0, 0., 0, .80, .35)]
    for conf, anchor, votes in product((.12, .22, .35, .45, .50, .60, .70, .80, .90), (.20, .35, .45, .55), (0, 1, 2)):
        rules.append((conf, anchor, votes, 0., 0, conf, anchor))
        rules.append((conf, anchor, votes, 0., 0, 1.1, anchor))
    for conf, support, gate in product((.22, .35, .45, .60, .75), (0., .28, .45), (0, 1, 2)):
        if support or gate:
            rules.append((conf, .35, 0, support, gate, max(.35, conf), .35))
    return np.asarray(list(dict.fromkeys(rules)), dtype=np.float64)


def transforms():
    return [BASE, *(('nms', limit) for limit in (.30, .40, .45, .50, .55, .65, .75)),
            *(('blend', conf, agreement, weight) for conf, agreement, weight in
              product((.30, .60), (.30, .50, .70), (.30, .60, 1.))),
            *(('prune', conf, agreement, evidence) for conf, agreement, evidence in
              product((.10, .25, .50), (.20, .35), (0, 1)))]


@njit(cache=True, nogil=True)
def add_indices(rule, conf, direct, votes, evidence, heights, nearest, overlap):
    n = len(conf)
    chosen = np.empty(n, dtype=np.int64)
    count = 0
    for idx in range(n):
        floor = rule[0] if direct else rule[5]
        if len(rule) > 7 and floor <= 1.:
            if heights[idx] <= 60:
                floor += rule[7]
            if evidence[idx] >= .35:
                floor -= rule[8]
            if votes[idx] >= 2:
                floor -= rule[9]
        if conf[idx] < floor or nearest[idx] >= rule[1]:
            continue
        if votes[idx] < rule[2] or evidence[idx] < rule[3]:
            continue
        if (rule[4] == 1 and heights[idx] > 60) or (rule[4] == 2 and heights[idx] <= 60):
            continue
        for previous in chosen[:count]:
            if overlap[idx, previous] >= rule[6]:
                break
        else:
            chosen[count] = idx
            count += 1
    return chosen[:count]


@njit(cache=True, nogil=True)
def add_grid(rules, truth_iou, proposal_iou, conf, direct, votes, evidence, heights, nearest, overlap):
    counts = np.zeros((len(rules), 2, 3), dtype=np.int64)
    fixed_hits = match_indices(truth_iou, EVAL_IOUS)
    n_before, n_gt = truth_iou.shape
    already = np.zeros((2, n_gt), dtype=np.bool_)
    baseline_tp = np.zeros(2, dtype=np.int64)
    for ev in range(2):
        for match in fixed_hits[ev]:
            if match >= 0:
                already[ev, match] = True
                baseline_tp[ev] += 1
    for pos, rule in enumerate(rules):
        chosen = add_indices(rule, conf, direct, votes, evidence, heights, nearest, overlap)
        for ev, threshold in enumerate(EVAL_IOUS):
            used = already[ev].copy()
            tp = baseline_tp[ev]
            for idx in chosen:
                best_score, best_match = threshold, -1
                for target in range(n_gt):
                    score = proposal_iou[idx, target]
                    if not used[target] and score >= best_score:
                        best_score, best_match = score, target
                if best_match >= 0:
                    used[best_match] = True
                    tp += 1
            counts[pos, ev, 0] = tp
            counts[pos, ev, 1] = n_before + len(chosen) - tp
            counts[pos, ev, 2] = n_gt - tp
    return counts


def aux_video(video, frames, phase, patch, source):
    if phase == 'sparse':
        cache = spatial_rows(video, frames, 'full', patch, source)
        real = cache['coco_v2', 'native']
        bridged = cache['coco_v2', 'bridged']
        return {cid: [(bridged[cid].get(i, EMPTY), i in real) for i in frames] for cid in bridged}, 3
    data = {cid: [] for cid in range(5)}
    for lo in range(0, len(frames), 200):
        path = OUT / 'dense_v2' / f'native_{video}_{lo:06d}.npz'
        rows, offsets, signature = load_frame_boxes(path, frames[lo:lo + 200])
        signature = json.loads(signature)
        assert signature['checkpoint'].startswith('dd69338a') and signature['stride'] == 1
        assert signature['roi'] == patch['original_labels_sha256'] and signature['classes'] == list(range(5))
        for a, b in zip(offsets[:-1], offsets[1:], strict=True):
            for cid in data:
                data[cid].append((per_class(rows[a:b], cid), True))
    return data, 1


class Support:
    def __init__(self, boxes, conf, baseline, raw, broad, direct, temporal, roi):
        self.boxes, self.conf, self.base, self.roi = boxes, conf, baseline, roi
        self.direct = direct
        self.heights = boxes[:, 3] - boxes[:, 1]
        self.votes = np.zeros(len(boxes), dtype=np.int8)
        for neighbor, scores in temporal:
            self.votes += overlaps_xyxy(boxes, neighbor[scores >= .15]).max(axis=1, initial=0.) >= .35
        self.evidence = np.maximum(*(overlaps_xyxy(boxes, coords[scores >= .07]).max(axis=1, initial=0.)
                                     for coords, scores in (raw, broad)))
        self.sim = overlaps_xyxy(baseline, boxes)
        self.aux_iou = overlaps_xyxy(boxes, boxes)
        self.base_iou = overlaps_xyxy(baseline, baseline)
        self.raw_near = overlaps_xyxy(baseline, raw[0][raw[1] >= .35]).max(axis=1, initial=0.)

    def baseline(self, option, lifespan):
        name, *params = option
        if name == 'identity':
            return self.base
        if name == 'nms':
            return self.base[suppress(self.base_iou, np.arange(len(self.base)), np.ones(len(self.base), dtype=bool), params[0])]
        if not len(self.boxes) or not len(self.base):
            return self.base
        confidence, agreement, control = params
        valid = self.conf >= confidence
        value = np.where(valid, self.sim, 0.)
        support = value.max(axis=1, initial=0.)
        if name == 'prune':
            # Only prune when the auxiliary actually observed this frame.
            if not self.direct:
                return self.base
            return self.base[(support >= agreement) | (self.raw_near >= .55) | (lifespan > control)]
        right = value.argmax(axis=1)
        left = value.argmax(axis=0)
        change = (left[right] == np.arange(len(self.base))) & (support >= agreement)
        refined = (1 - control) * self.base[change] + control * self.boxes[right[change]]
        inside = saved.in_roi(refined, self.roi)
        result = self.base.copy()
        result[np.flatnonzero(change)[inside]] = refined[inside]
        return result

    def args(self, before):
        similarity = self.sim if before is self.base else overlaps_xyxy(before, self.boxes)
        return self.conf, self.direct, self.votes, self.evidence, self.heights, similarity.max(axis=0, initial=0.), self.aux_iou


def video_data(video, length, phase, source, patch, baseline_dir):
    frames = np.arange(length)
    rows, offsets, signature = load_frame_boxes(baseline_dir / f'{video}.npz', frames)
    baseline = [rows[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
    before = [[frame[frame[:, 4] == cid, :4] for frame in baseline] for cid in range(5)]
    auxiliary, _ = aux_video(video, frames, phase, patch, source)
    raw, broad, _ = source_rows(video, frames, source, patch)
    return before, auxiliary, raw, broad, signature


def frame_support(i, cid, prior, auxiliary, raw, broad, roi):
    stream = auxiliary.get(cid)
    if stream:
        (boxes, conf), direct = stream[i]
        inside = saved.in_roi(boxes, roi)
        boxes, conf = boxes[inside], conf[inside]
        temporal = [stream[j][0] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < len(stream)]
    else:
        boxes, conf, direct, temporal = *EMPTY, False, []
    nearby = (prior[j] for j in (i - 1, i + 1) if 0 <= j < len(prior))
    lifespan = np.zeros(len(prior[i]), dtype=np.int8)
    for previous in nearby:
        lifespan += overlaps_xyxy(prior[i], previous).max(axis=1, initial=0.) >= .45
    evidence = broad[cid].get(i, EMPTY) if cid < 2 else EMPTY
    return Support(boxes, conf, prior[i], raw[cid][i], evidence, direct, temporal, roi), lifespan


def count_boxes(boxes, gt):
    tp = (match_indices(overlaps_xyxy(boxes, gt), EVAL_IOUS) >= 0).sum(axis=1)
    return np.column_stack((tp, len(boxes) - tp, len(gt) - tp))


def evaluate_video(video, length, phase, source, patch, baseline_dir, labels, roi_for, policies, export=False):
    before, auxiliary, raw, broad, signature = video_data(video, length, phase, source, patch, baseline_dir)
    totals = [np.zeros((sum(len(grid) for _, grid in cfg), 2, 3), dtype=np.int64) for cfg in policies]
    per_frame = []
    with labels.open(f'labels/roi/{video}.jsonl') as lines:
        for frame, line in enumerate(lines):
            label = json.loads(line)
            assert label['frame_idx'] == frame and label['video_id'] == video
            gt, gt_cls, _ = label_arrays(label)
            roi = roi_for(frame)
            updated = []
            for cid, cfg in enumerate(policies):
                support, lifespan = frame_support(frame, cid, before[cid], auxiliary, raw, broad, roi)
                truth = gt[gt_cls == cid]
                aux_truth = overlaps_xyxy(support.boxes, truth)
                offset = 0
                for transform, rules in cfg:
                    current = support.baseline(transform, lifespan)
                    args = support.args(current)
                    if export:
                        assert len(cfg) == len(rules) == 1
                        kept = add_indices(rules[0], *args)
                        boxes = np.concatenate((current, support.boxes[kept]))
                        updated.append(np.column_stack((boxes, np.full(len(boxes), cid))))
                        count = count_boxes(boxes, truth)[None]
                    else:
                        count = add_grid(rules, overlaps_xyxy(current, truth), aux_truth, *args)
                    totals[cid][offset:offset + len(rules)] += count
                    offset += len(rules)
            if export:
                per_frame.append(np.concatenate(updated))
    return totals, per_frame, signature


def grid_policies(phase):
    disabled = np.asarray([DISABLED])
    return [[(BASE, add_rules() if phase == 'dense' or cid in (0, 3) else disabled),
             *((r, disabled) for r in transforms()[1:] if phase == 'dense' or cid in (0, 3) or r[0] == 'nms')]
            for cid in range(5)]


def options(cfg):
    return [[list(transform), list(rule)] for transform, grid in cfg for rule in grid]


def encode(cfg):
    return [[list(transform), grid.tolist()] for transform, grid in cfg]


def readable_policies(policies):
    names = {'identity': (), 'nms': ('iou',), 'blend': ('minimum_confidence', 'minimum_iou', 'auxiliary_weight'),
             'prune': ('auxiliary_confidence', 'agreement_iou', 'protected_temporal_votes')}
    return {cid: {'baseline_transform': {'method': transform[0], **dict(zip(names[transform[0]], transform[1:], strict=True))},
                  'additions': dict(zip(ADDITION_FIELDS[:len(rule)], rule, strict=True))}
            for cid, (transform, rule) in policies.items()}


def decode(rows):
    return [(tuple(transform), np.asarray(grid)) for transform, grid in rows]


def selected(counts):
    pool = [{str(i): row for i, row in enumerate(cls)} for cls in counts]
    return list(map(int, select_micro(pool)))


def stack(counts, choice):
    return np.stack([a[idx] for a, idx in zip(counts, choice, strict=True)], axis=1)


def sum_videos(by_video, videos):
    return [sum(by_video[v][cid] for v in videos) for cid in range(5)]


def combine_policies(grids, by_video):
    all_scores = sum_videos(by_video, by_video)
    recipe = stack(all_scores, selected(all_scores))[0].sum(axis=0)
    tp, fp, fn = recipe
    ratio = 2 * tp / (2 * tp + fp + fn)

    def value(count):
        tp, fp, fn = count[0]
        return 2 * tp - ratio * (2 * tp + fp + fn)

    choices = []
    for cid, grid in enumerate(grids):
        add = grid[0][1]
        add_scores, geometry_scores = all_scores[cid][:len(add)], all_scores[cid][len(add):]
        best_add = sorted(range(1, len(add)), key=lambda i: value(add_scores[i]), reverse=True)
        best_geom = sorted(range(len(geometry_scores)), key=lambda i: value(geometry_scores[i]), reverse=True)
        # Re-evaluate the combinations because geometry can change both duplicate checks and matching.
        joint_add = add[[0, *best_add[:10]]]
        choices.append([(BASE, add), *((grid[i + 1][0], joint_add) for i in best_geom[:8]),
                        *((transform, values) for i, (transform, values) in enumerate(grid[1:]) if i not in best_geom[:8])])
    return choices


def ticks(center, offsets, limit=.98):
    return sorted({round(float(np.clip(center + delta, .02, limit)), 3) for delta in offsets})


def refine_policies(picks):
    result = []
    disabled = np.asarray([DISABLED])
    for parameters in picks.values():
        transform, rule = tuple(parameters[0]), tuple(parameters[1])
        confidence, anchor, votes, independent, size, interp, duplicate = rule
        alternatives = []
        if rule != DISABLED:
            for conf, overlap in product(ticks(confidence, (-.10, -.05, -.025, 0, .025, .05, .10)),
                                        ticks(anchor, (-.10, -.05, -.025, 0, .025, .05, .10))):
                joint_interp = conf if interp == confidence else interp
                joint_dup = overlap if anchor == duplicate else duplicate
                alternatives.append((conf, overlap, votes, independent, size, joint_interp, joint_dup))
            for conf, overlap in product(ticks(confidence, (-.05, 0, .05)), ticks(duplicate, (-.12, -.06, 0, .06, .12))):
                alternatives.append((conf, anchor, votes, independent, size, interp, overlap))
            for votes, support, gate in product((0, 1, 2), sorted({0., independent, .18, .35}), (0, 1, 2)):
                alternatives.append((confidence, anchor, votes, support, gate, interp, duplicate))
        candidates = [(*candidate, 0., 0., 0.) for candidate in dict.fromkeys((rule, *alternatives))]
        if rule != DISABLED:
            # Search thresholds that adapt to object size, independent evidence, or persistence.
            for confidence, small_delta, evidence_discount, temporal_discount in product(
                    ticks(rule[0], (-.06, 0, .06)), (-.15, 0., .15), (0., .15, .30), (0., .12)):
                direct_interp = confidence if rule[5] == rule[0] else rule[5]
                candidates.append((confidence, rule[1], rule[2], rule[3], rule[4], direct_interp, rule[6],
                                   small_delta, evidence_discount, temporal_discount))
        geom = [transform]
        if transform[0] == 'nms':
            geom.extend(('nms', x) for x in ticks(transform[1], (-.06, -.04, -.02, .02, .04, .06)))
        elif transform[0] == 'blend':
            _, conf, iou, weight = transform
            geom.extend(('blend', c, m, w) for c, m, w in product(ticks(conf, (-.12, 0, .12)),
                                                                 ticks(iou, (-.12, 0, .12)), ticks(weight, (-.15, 0, .15), 1.)))
        elif transform[0] == 'prune':
            _, conf, iou, evidence = transform
            geom.extend(('prune', c, m, evidence) for c, m in product(ticks(conf, (-.08, 0, .08)),
                                                                       ticks(iou, (-.08, 0, .08))))
        result.append([(BASE, disabled), (transform, np.asarray(list(dict.fromkeys(candidates)))),
                       *((g, np.asarray([rule])) for g in dict.fromkeys(geom) if g != transform)])
    return result


def await_dense_cache(video, length, pid):
    last = OUT / 'dense_v2' / f'native_{video}_{(length - 1) // 200 * 200:06d}.npz'
    if last.is_file():
        return
    if pid is None:
        raise FileNotFoundError(last)
    from psutil import pid_exists

    while not last.is_file():
        if not pid_exists(pid):
            raise RuntimeError(f'Inference stopped before writing {last}')
        time.sleep(3)


def execute(args, manifest, rois, labels, baseline_dir, source, patch):
    root = OUT / args.phase
    root.mkdir(parents=True, exist_ok=True)
    videos = sorted(manifest['videos_included'])
    if args.action == 'grid':
        policies = grid_policies(args.phase)
    else:
        stage = {'joint': 'grid', 'refine': 'joint', 'export': args.from_stage}[args.action]
        parent = json.loads((root / f'{stage}.json').read_text())
        policies = [decode(cfg) for cfg in parent['policies']]
        if args.action == 'joint':
            history = {v: [np.asarray(m) for m in rows] for v, rows in parent['counts'].items()}
            policies = combine_policies(policies, history)
        elif args.action == 'refine':
            policies = refine_policies(parent['selected_policies'])
        else:
            selected_rules = parent['selected_policies']
            policies = [[(tuple(config[0]), np.asarray([config[1]]))] for config in selected_rules.values()]
            prediction_dir = root / 'predictions'
            prediction_dir.mkdir(exist_ok=True)
    by_video = {}
    start = time.perf_counter()

    def run(video):
        length = manifest['per_video'][video]['frames']
        if args.phase == 'dense':
            await_dense_cache(video, length, args.wait_for_cache_pid)
        totals, frames, signature = evaluate_video(video, length, args.phase, source, patch, baseline_dir, labels,
                                                   rois[video], policies, export=args.action == 'export')
        if args.action == 'export':
            path = prediction_dir / f'{video}.npz'
            save_frame_boxes(path, np.arange(length), frames, json.dumps(dict(parent=json.loads(signature), phase=args.phase,
                                                                                 rules=selected_rules), sort_keys=True))
            expected = stack(totals, [0] * 5)
            np.testing.assert_array_equal(score_saved(path, np.arange(length), video, labels), expected)
            assert describe(expected) == parent['by_video'][video]
        print(f'{args.phase} {args.action}: {video} | {time.perf_counter() - start:.1f}s', flush=True)
        return totals

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        by_video.update(zip(videos, pool.map(run, videos), strict=True))
    total = sum_videos(by_video, videos)
    if args.action == 'export':
        result = describe(stack(total, [0] * 5))
        assert result == parent['by_iou']
        write_json(root / 'verified.json', dict(by_iou=result, selected_policies=selected_rules, by_video=parent['by_video'],
                                               configuration=readable_policies(selected_rules),
                                               frames=parent['frames'], labels_sha256=parent['labels_sha256'],
                                               predictions=str(prediction_dir)))
        return
    choice = selected(total)
    fixed_video = {v: stack(m, choice) for v, m in by_video.items()}
    base_video = {v: stack(m, [0] * 5) for v, m in by_video.items()}
    anchor = json.loads((baseline_dir.parent / 'summary.json').read_text())['by_iou']
    assert describe(sum(base_video.values())) == anchor
    campuses = sorted({v.split('_')[0] for v in videos})
    held = {campus: selected(sum_videos(by_video, [v for v in videos if not v.startswith(campus + '_')]))
            for campus in campuses}
    held_video = {v: stack(m, held[v.split('_')[0]]) for v, m in by_video.items()}
    report = dict(frames=sum(manifest['per_video'][v]['frames'] for v in videos), labels_sha256=patch['patched_labels_sha256'],
                  by_iou=describe(stack(total, choice)), by_video={v: describe(m) for v, m in fixed_video.items()},
                  held=describe(sum(held_video.values())), held_by_video={v: describe(m) for v, m in held_video.items()},
                  threshold_screening='global screen before campus breakdown' if args.action != 'grid' else 'predefined grid',
                  held_delta_ci95=paired_delta(base_video, held_video), baseline=anchor,
                  selected_policies={name: options(cfg)[pos] for name, cfg, pos in zip(CLASSES, policies, choice, strict=True)},
                  held_policies={campus: {name: options(cfg)[pos] for name, cfg, pos in zip(CLASSES, policies, picks, strict=True)}
                                 for campus, picks in held.items()}, policies=[encode(cfg) for cfg in policies],
                  counts={v: [cls.tolist() for cls in matrices] for v, matrices in by_video.items()})
    write_json(root / f'{args.action}.json', report)
    print({k: v['f1'] for k, v in report['by_iou'].items()}, report['selected_policies'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('sparse', 'dense'))
    parser.add_argument('action', choices=('grid', 'joint', 'refine', 'export'))
    parser.add_argument('--from-stage', choices=('grid', 'joint', 'refine'), default='refine')
    parser.add_argument('--wait-for-cache-pid', type=int)
    parser.add_argument('--workers', type=int)
    args = parser.parse_args()
    args.workers = args.workers or (2 if args.phase == 'dense' else 1)
    winner = json.loads((DETAIL_OUT / 'summary.json').read_text())
    root = (DETAIL_OUT.parent / winner['experiments'][winner['winner']]['report']).parent / 'predictions'
    source, _, patch, _ = source_configs()
    with zipfile.ZipFile(ARCHIVE) as images, zipfile.ZipFile(LABELS) as labels:
        manifest, rois = manifest_and_rois(images)
        execute(args, manifest, rois, labels, root, source, patch)


if __name__ == '__main__':
    main()
