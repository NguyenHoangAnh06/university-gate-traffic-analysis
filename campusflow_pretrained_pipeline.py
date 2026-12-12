"""Run the CampusFlow detector ablation with four fixed COCO checkpoints."""

import argparse
from collections import defaultdict
import hashlib
from itertools import islice
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch
from numba import njit
from scipy.optimize import linear_sum_assignment

from campusflow_coco_baselines import load_model, MODEL_NAMES
from campusflow_m04_ablation import ARCHIVE, CLASSES, image_array, manifest_and_rois, save_json, saved, write_csv
from campusflow_m04_ablation_score import label_arrays, match_classes, overlaps_xyxy, count_at_thresholds
from campusflow_relabel_eval import class_and_micro


MODELS = ('M05', 'M04', 'M03', 'M02')
STAGES = ('baseline', 'crop', 'highres', 'merged_nms', 'source_thresholds', 'crop_verify',
          'truck_final', 'truck_corner_only', 'truck_track_only')
OUT = ARCHIVE.parent / 'outputs' / 'campusflow_pretrained_pipeline'
PERSON_AND_MOTORCYCLE = [CLASSES.index(name) for name in ('pedestrian', 'motorcycle')]
BUS, TRUCK = (CLASSES.index(name) for name in ('bus', 'truck'))
MATCH_IOU = np.array([.50])
SCORING_CUTOFF = np.array([0.])


def crop_regions(width, height):
    top, bottom = round(.25 * height), round(.63 * height)
    return [(round(i * .30 * width), top, round((i * .30 + .40) * width), bottom)
            for i in range(3)]


@njit(cache=True)
def greedy_keep(overlaps, classes, threshold):
    keep = np.ones(len(classes), dtype=np.bool_)
    for i in range(len(classes)):
        if keep[i]:
            for j in range(i + 1, len(classes)):
                if classes[i] == classes[j] and overlaps[i, j] >= threshold:
                    keep[j] = False
    return keep


def nms(rows, iou):
    ordered = rows[np.argsort(-rows[:, 4], kind='stable')]
    return ordered[greedy_keep(overlaps_xyxy(ordered[:, :4], ordered[:, :4]), ordered[:, 5], iou)]


def merge(full, evidence, full_floor, crop_floor):
    anchors = full[full[:, 4] >= .25]
    candidates = evidence[evidence[:, 4] >= crop_floor]
    overlap = overlaps_xyxy(candidates[:, :4], anchors[:, :4])
    duplicate = ((overlap >= .45) & (candidates[:, 5, None] == anchors[:, 5])).any(axis=1)
    additions = nms(candidates[~duplicate], .45)
    rows = np.concatenate((full[full[:, 4] >= full_floor], additions))
    from_full = np.arange(len(rows)) < len(rows) - len(additions)
    return rows, from_full


def merged_nms(rows, from_full):
    order = np.argsort(-rows[:, 4], kind='stable')
    rows = rows[order]
    keep = greedy_keep(overlaps_xyxy(rows[:, :4], rows[:, :4]), rows[:, 5], .55)
    return rows[keep], from_full[order][keep]


def verify_crop(rows, from_full, evidence, regions):
    boxes, scores, classes = rows[:, :4], rows[:, 4], rows[:, 5]
    inside = np.zeros(len(rows), dtype=bool)
    for left, top, right, bottom in regions:
        inside |= ((boxes[:, :2] >= (left + 16, top + 16)).all(axis=1)
                   & (boxes[:, 2:] <= (right - 16, bottom - 16)).all(axis=1))
    weak = (from_full & inside & (scores < .15) & np.isin(classes, PERSON_AND_MOTORCYCLE)
            & (np.prod(boxes[:, 2:] - boxes[:, :2], axis=1) <= 96 ** 2))
    overlap = overlaps_xyxy(boxes[weak], evidence[:, :4])
    support = ((overlap >= .50) & (classes[weak, None] == evidence[:, 5])
               & (evidence[:, 4] >= .08)).any(axis=1)
    keep = ~(np.isin(classes, [BUS, TRUCK]) & (scores < .25))
    keep[weak] = support
    return rows[keep]


def truck_masks(frames, sizes):
    """Return the box indices kept by corner suppression and track scoring."""
    corners, tracks, active = defaultdict(list), [], {}
    for frame, (rows, (width, height)) in enumerate(zip(frames, sizes, strict=True)):
        trucks = np.flatnonzero(rows[:, 5] == TRUCK)
        coords = rows[trucks, :4]
        active = {i: item for i, item in active.items() if frame - item[0] <= 2}
        ids = list(active)
        previous = np.array([active[i][2] for i in ids]).reshape(-1, 4)
        overlap = overlaps_xyxy(previous, coords)
        i, j = linear_sum_assignment(np.where(overlap >= .30, -overlap, 1))
        assigned = {b: ids[a] for a, b in zip(i, j) if overlap[a, b] >= .30}
        for col, (index, box) in enumerate(zip(trucks, coords)):
            track = assigned.get(col, len(tracks))
            if track == len(tracks):
                tracks.append([])
            tracks[track].append((frame, index, rows[index, 4]))
            active[track] = (frame, index, box)
            x, y, right, bottom = box
            horizontal = 0 if x <= 4 else 1 if right >= width - 4 else None
            vertical = 0 if y <= 4 else 1 if bottom >= height - 4 else None
            if horizontal is not None and vertical is not None:
                corners[horizontal, vertical].append((frame, index, box))

    rejected = set()
    for group in corners.values():
        if len(group) < 20:
            continue
        boxes = np.array([box for _, _, box in group])
        frame_ids = np.array([frame for frame, _, _ in group])
        for start in range(0, len(boxes), 256):
            block = group[start:start + 256]
            ious = overlaps_xyxy(boxes[start:start + len(block)], boxes)
            for (frame, index, _), matches in zip(block, ious):
                occurrences = np.unique(frame_ids[matches >= .70])
                if len(occurrences) >= 20 and occurrences[-1] - occurrences[0] >= 100:
                    rejected.add((frame, index))
    track_kept = set()
    for track in tracks:
        median = np.median([score for _, _, score in track])
        track_kept.update((frame, i) for frame, i, score in track if .75 * score + .25 * median >= .70)
    return rejected, track_kept


def prediction_rows(result, mapping, roi, region=None, width=None):
    rows = torch.column_stack((result['boxes'], result['scores'], result['labels'])).float().cpu().numpy()
    rows[:, 5] = mapping[rows[:, 5].astype(int)]
    if not np.isfinite(rows).all():
        raise ValueError('Non-finite detector output')
    sizes = rows[:, 2:4] - rows[:, :2]
    valid = (rows[:, 5] >= 0) & (sizes > 0).all(axis=1)
    if region is not None:
        left, top, right, bottom = region
        valid &= np.isin(rows[:, 5], PERSON_AND_MOTORCYCLE) & (np.prod(sizes, axis=1) <= 96 ** 2)
        valid &= (rows[:, 1] > 2) & (rows[:, 3] < bottom - top - 2)
        if left:
            valid &= rows[:, 0] > 2
        if right < width:
            valid &= rows[:, 2] < right - left - 2
        rows[:, :4] += (left, top, left, top)
    rows = rows[valid]
    return rows if roi is None else rows[saved.in_roi(rows[:, :4], roi)]


def score(rows, expected):
    gt, gt_class = expected
    rows = rows[np.argsort(-rows[:, 4], kind='stable')]
    classes = rows[:, 5].astype(np.int64)
    ious = overlaps_xyxy(rows[:, :4], gt)
    matches = match_classes(ious, classes, gt_class, MATCH_IOU)
    return count_at_thresholds(rows[:, 4], classes, matches, gt_class, SCORING_CUTOFF)[0]


@torch.inference_mode()
def run_video(model, mapping, archive, video, roi_at, first_frame, length, native, highres, amp):
    sizes, contexts, labels = [], [], []
    elapsed = defaultdict(float)
    counts = np.zeros((len(STAGES), len(CLASSES), 3), dtype=np.int64)
    refs = saved.json_lines(archive, f'labels/roi/{video}.jsonl')
    for i, ref in enumerate(islice(refs, first_frame, first_frame + length), first_frame):
        if ref['frame_idx'] != i or ref['video_id'] != video:
            raise ValueError(f'Misaligned reference {video}/{i}')
        expected = label_arrays(ref)[:2]
        start = time.perf_counter()
        image = image_array(archive, f'final_v268/frames/{video}/{i:06d}.jpg').cuda().float().div_(255)
        torch.cuda.synchronize()
        elapsed['read'] += time.perf_counter() - start
        height, width = image.shape[-2:]
        if (width, height) != (ref['width'], ref['height']):
            raise ValueError(f'Misaligned image dimensions {video}/{i}')
        roi = roi_at(i)
        regions = crop_regions(width, height)
        start = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            model.transform.min_size, model.transform.max_size = native
            full, = model([image])
            full = prediction_rows(full, mapping, roi)
            elapsed['native'] += time.perf_counter() - start
            start = time.perf_counter()
            tiles = []
            for region in regions:
                x, y, right, bottom = region
                result, = model([image[:, y:bottom, x:right]])
                tiles.append(prediction_rows(result, mapping, None, region, width))
            evidence = np.concatenate(tiles)
            crop = evidence[saved.in_roi(evidence[:, :4], roi)]
            elapsed['crop'] += time.perf_counter() - start
            if highres is None:
                large = full
            else:
                start = time.perf_counter()
                model.transform.min_size, model.transform.max_size = highres
                large, = model([image])
                large = prediction_rows(large, mapping, roi)
                elapsed['highres'] += time.perf_counter() - start

        start = time.perf_counter()
        baseline = full[full[:, 4] >= .25]
        elapsed['baseline_post'] += time.perf_counter() - start
        start = time.perf_counter()
        added, _ = merge(full, crop, .25, .25)
        elapsed['crop_post'] += time.perf_counter() - start
        start = time.perf_counter()
        bigger, full_source = merge(large, crop, .25, .25)
        elapsed['highres_post'] += time.perf_counter() - start
        start = time.perf_counter()
        deduped, _ = merged_nms(bigger, full_source)
        elapsed['nms_post'] += time.perf_counter() - start
        start = time.perf_counter()
        calibrated, full_source = merged_nms(*merge(large, crop, .10, .50))
        elapsed['threshold_post'] += time.perf_counter() - start
        start = time.perf_counter()
        verified = verify_crop(calibrated, full_source, evidence, regions)
        elapsed['verify_post'] += time.perf_counter() - start
        for stage, rows in enumerate((baseline, added, bigger, deduped, calibrated, verified)):
            counts[stage] += score(rows, expected)
        contexts.append(verified)
        sizes.append((width, height))
        labels.append(expected)
        processed = i - first_frame + 1
        if processed % 100 == 0:
            print(f'  {video}: {processed}/{length}', flush=True)

    if len(contexts) != length:
        raise ValueError(f'{video}: expected {length} frames, got {len(contexts)}')
    start = time.perf_counter()
    rejected, tracked = truck_masks(contexts, sizes)
    elapsed['truck_post'] += time.perf_counter() - start
    for frame, (rows, expected) in enumerate(zip(contexts, labels, strict=True)):
        start = time.perf_counter()
        others = rows[:, 5] != TRUCK
        corner = np.array([(frame, j) not in rejected for j in range(len(rows))], dtype=bool)
        track = np.array([(frame, j) in tracked for j in range(len(rows))], dtype=bool)
        final = rows[others | (corner & track)]
        elapsed['truck_post'] += time.perf_counter() - start
        counts[6] += score(final, expected)
        counts[7] += score(rows[corner], expected)
        counts[8] += score(rows[others | track], expected)
    measured_full = elapsed['highres'] if highres is not None else elapsed['native']
    base = elapsed['read'] + elapsed['native']
    crop_base = elapsed['read'] + measured_full + elapsed['crop']
    merged = crop_base + elapsed['highres_post']
    thresholded = crop_base + elapsed['threshold_post']
    verified = thresholded + elapsed['verify_post']
    return dict(frames=length, counts=counts.tolist(), seconds=[
        base + elapsed['baseline_post'], base + elapsed['crop'] + elapsed['crop_post'],
        merged, merged + elapsed['nms_post'], thresholded, verified,
        verified + elapsed['truck_post'], None, None])


def publish(out, reports):
    table = []
    for report in reports:
        videos = report['videos']
        counts = np.asarray([row['counts'] for row in videos.values()]).sum(axis=0)
        frames = sum(row['frames'] for row in videos.values())
        for i, stage in enumerate(STAGES):
            applicable = stage != 'highres' or report['protocol']['highres'] is not None
            measured = [row['seconds'][i] for row in videos.values()]
            stats = class_and_micro(counts[i])
            class_f1 = {f'{name}_f1': row['f1'] for name, row in stats.pop('by_class').items()}
            table.append(dict(model=report['protocol']['name'], stage=stage, applicable=applicable,
                              complete=report['complete'], frames=frames,
                              fps=frames / sum(measured) if applicable and measured[0] else None,
                              **stats, **class_f1))
    write_csv(out / 'summary.csv', table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--max-frames-per-video', type=int)
    parser.add_argument('--start-frame', type=int, default=0)
    parser.add_argument('--video', action='append')
    parser.add_argument('--amp', action='store_true')
    args = parser.parse_args()
    if args.max_frames_per_video is not None and args.max_frames_per_video < 1:
        parser.error('--max-frames-per-video must be positive')
    if args.start_frame < 0 or (args.start_frame and (not args.video or not args.max_frames_per_video)):
        parser.error('--start-frame requires an explicit video selection and frame limit')
    if not torch.cuda.is_available():
        parser.error('A CUDA-enabled PyTorch environment is required')
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    reports = []
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with zipfile.ZipFile(ARCHIVE) as archive:
        manifest, rois = manifest_and_rois(archive)
        videos = sorted(args.video or manifest['videos_included'])
        if len(videos) != len(set(videos)) or set(videos) - set(manifest['videos_included']):
            parser.error('Video selection must contain unique benchmark IDs')
        lengths = {video: manifest['per_video'][video]['frames'] - args.start_frame for video in videos}
        if min(lengths.values()) < 1:
            parser.error('--start-frame is outside a selected video')
        for model_id in MODELS:
            model, classes, checkpoint = load_model(model_id)
            mapping = np.full(91, -1, dtype=np.int64)
            for source, target in classes.items():
                mapping[source] = target
            native = (model.transform.min_size, model.transform.max_size)
            highres = None if model_id == 'M02' else ((round(native[0][-1] * 1.2),), round(native[1] * 1.2))
            protocol = dict(name=MODEL_NAMES[model_id], checkpoint=checkpoint, native=native,
                            highres=highres, amp=args.amp, torch=torch.__version__,
                            label_archive=manifest['labels_archive_sha256'], label_state=manifest['label_state'],
                            code=code_hash, start_frame=args.start_frame,
                            videos={video: min(length, args.max_frames_per_video or length)
                                    for video, length in lengths.items()})
            protocol = json.loads(json.dumps(protocol))
            target = args.output / f'{model_id}.json'
            report = dict(protocol=protocol, videos={}, complete=False)
            if target.exists():
                report = json.loads(target.read_text(encoding='utf-8'))
                if report['protocol'] != protocol:
                    raise ValueError(f'Configuration changed for {target}. Choose a separate output folder.')
            reports.append(report)
            print(f'{model_id} {MODEL_NAMES[model_id]} | native {native} | highres {highres}', flush=True)
            for video, length in protocol['videos'].items():
                if video not in report['videos']:
                    report['videos'][video] = run_video(model, mapping, archive, video, rois[video],
                                                        args.start_frame, length, native, highres, args.amp)
                    report['complete'] = len(report['videos']) == len(videos)
                    save_json(target, report)
                    print(f'  {video}: scored {length} frames', flush=True)
                publish(args.output, reports)
            del model
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
