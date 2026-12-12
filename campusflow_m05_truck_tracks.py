"""Use temporal vehicle tracks to suppress and recover truck detections."""

from itertools import product
import json
import time
import zipfile

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment

from campusflow_m04_ablation import ARCHIVE, CLASSES, manifest_and_rois, saved
from campusflow_m04_ablation_score import label_arrays, overlaps_xyxy
from campusflow_relabel_eval import DESTINATION, class_and_micro, metrics
from kaggle_baselines.runtime import write_json


AUDIT = DESTINATION / "frame_audit"
LABELS = AUDIT / "review_xe_tai/labels_truck_review.zip"
OUT = DESTINATION / "truck_temporal"
TRUCK = CLASSES.index("truck")
CONFIDENCE = .79
MIN_SIGNAL = .10
CHUNK = 200
BASE = (0., 0., 1.1, 2, 0.)
IOU = (.25, .50)
SUPPORT_RANKS = (1, 2, 4, 6, 8, 10)


def vehicle_clusters(rows):
    boxes = rows[:, :4].astype(np.float64)
    pairwise = overlaps_xyxy(boxes, boxes)
    group = np.full(len(rows), -1, dtype=np.int64)
    representatives, truck_signal = [], []
    for i in range(len(rows)):
        if group[i] >= 0:
            continue
        indices = np.flatnonzero((pairwise[i] >= .55) & (group < 0))
        if not len(indices):
            indices = np.array([i])
        group[indices] = len(representatives)
        representatives.append(i)
        truck_signal.append(rows[indices[rows[indices, 5] == TRUCK], 4].max(initial=0.))
    return np.array(representatives, dtype=int), np.array(truck_signal), group


class Tracker:
    def __init__(self, max_gap=4):
        self.tracks = []
        self.live = []
        self.max_gap = max_gap

    def update(self, frame, boxes, scores):
        self.live = [i for i in self.live if frame - self.tracks[i][-1][0] <= self.max_gap]
        track_ids = np.full(len(boxes), -1, dtype=np.int64)
        if len(boxes) and self.live:
            predictions = []
            for i in self.live:
                history = self.tracks[i]
                last, box, _ = history[-1]
                speed = np.zeros(2)
                if len(history) > 1:
                    prev, other, _ = history[-2]
                    speed = ((box[:2] + box[2:]) - (other[:2] + other[2:])) / (2 * (last - prev))
                predictions.append(box + np.tile(speed * (frame - last), 2))
            predicted = np.asarray(predictions)
            iou = overlaps_xyxy(predicted, boxes)
            prior_size = np.maximum(predicted[:, 2:] - predicted[:, :2], 1.)
            now_size = np.maximum(boxes[:, 2:] - boxes[:, :2], 1.)
            scale = np.maximum(prior_size[:, None, :] / now_size[None, :, :],
                               now_size[None, :, :] / prior_size[:, None, :]).max(axis=2)
            centers = (predicted[:, :2] + predicted[:, 2:]) / 2
            current_centers = (boxes[:, :2] + boxes[:, 2:]) / 2
            distance = np.linalg.norm(centers[:, None] - current_centers[None, :], axis=2)
            size = (np.linalg.norm(prior_size, axis=1)[:, None] + np.linalg.norm(now_size, axis=1)[None, :]) / 2
            change = distance / size
            eligible = ((iou >= .12) | (change <= .28)) & (scale <= 2.25)
            left, right = linear_sum_assignment(np.where(eligible, 1.-iou+.25*change, 100.))
            for a, b in zip(left, right, strict=True):
                if eligible[a, b]:
                    track_ids[b] = self.live[a]
        for i, track_id in enumerate(track_ids):
            if track_id < 0:
                track_id = len(self.tracks)
                track_ids[i] = track_id
                self.live.append(track_id)
                self.tracks.append([])
            self.tracks[track_id].append((frame, boxes[i], scores[i]))
        return track_ids

    def features(self):
        # Track length, motion relative to box size, and repeated truck evidence.
        values = np.zeros((len(self.tracks), 2 + len(SUPPORT_RANKS)), dtype=np.float64)
        for i, history in enumerate(self.tracks):
            boxes = np.stack([item[1] for item in history])
            duration = len(boxes)
            center = (boxes[:, :2] + boxes[:, 2:]) / 2
            typical = np.median(np.linalg.norm(boxes[:, 2:] - boxes[:, :2], axis=1))
            movement = np.linalg.norm(np.ptp(np.quantile(center, [.15, .85], axis=0), axis=0)) / max(typical, 1)
            scores = np.sort([item[2] for item in history])[::-1]
            values[i, :2] = duration, movement
            for j, rank in enumerate(SUPPORT_RANKS, 2):
                values[i, j] = scores[rank-1] if duration >= rank else 0.
        return values


@njit(cache=True)
def box_iou(a, b):
    iw = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    area = (a[2]-a[0]) * (a[3]-a[1]) + (b[2]-b[0]) * (b[3]-b[1]) - inter
    return inter / area if area > 0 else 0.


@njit(cache=True)
def select_frame_boxes(params, features, boxes, track_ids, anchors, start, stop, active, local_evidence=None):
    static, common, signal, rank, motion = params[:5]
    n = 0
    for i in range(start, stop):
        if not anchors[i]:
            continue
        track = features[track_ids[i]]
        if static <= 0 or track[0] < common or track[1] >= static:
            active[n] = i
            n += 1
    for i in range(start, stop):
        if anchors[i]:
            continue
        track = features[track_ids[i]]
        if track[1] < motion:
            continue
        vote = track[int(rank)] >= signal
        if len(params) >= 10:
            other_vote = track[int(params[7])] >= params[8]
            if params[9] == 1:
                vote = vote and other_vote
            elif params[9] == 2:
                vote = vote or other_vote
        if not vote:
            continue
        if local_evidence is not None:
            truck, rival = local_evidence[i]
            if truck < params[5] or truck - rival < params[6]:
                continue
        keep = True
        for j in range(n):
            if box_iou(boxes[active[j]], boxes[i]) >= .50:
                keep = False
                break
        if keep:
            active[n] = i
            n += 1
    return n


@njit(cache=True)
def grid_score(params, track_features, offsets, overlap_offsets, gt_lengths, flat_overlap, boxes, track_ids, anchors,
               eval_iou, local_evidence=None):
    result = np.zeros((len(params), 3), dtype=np.int64)
    capacity = int(np.diff(offsets).max())
    max_gt = int(gt_lengths.max())
    active = np.empty(capacity, dtype=np.int64)
    used = np.zeros(max_gt, dtype=np.bool_)
    for k in range(len(params)):
        tp, fp = 0, 0
        for frame in range(len(gt_lengths)):
            start, stop = offsets[frame], offsets[frame+1]
            n = select_frame_boxes(params[k], track_features, boxes, track_ids, anchors, start, stop, active, local_evidence)
            n_gt = gt_lengths[frame]
            used[:n_gt] = False
            for j in range(n):
                i = active[j]
                base = overlap_offsets[frame] + (i-start)*n_gt
                best, best_iou = -1, eval_iou
                for gt in range(n_gt):
                    value = flat_overlap[base+gt]
                    if not used[gt] and value >= best_iou:
                        best, best_iou = gt, value
                if best >= 0:
                    used[best] = True
                    tp += 1
                else:
                    fp += 1
        result[k, 0] = tp
        result[k, 1] = fp
        result[k, 2] = gt_lengths.sum()-tp
    return result


def cached_batches(video, length, signature):
    for start in range(0, length, CHUNK):
        path = AUDIT / "predictions" / f"{video}_{start:06d}.npz"
        with np.load(path, allow_pickle=False) as inp:
            rows, positions, frames = [inp[name] for name in ("rows", "offsets", "frames")]
            info = json.loads(inp["signature"].item())
        assert info["nms"] == .20 and info["labels_sha256"] == signature["original_labels_sha256"]
        assert info["checkpoint_sha256"] == signature["checkpoint_sha256"]
        yield rows, positions, frames


def video_data(video, length, archive, labels, polygons, signature, *, tracker=None, evidence=None,
               return_local_evidence=False, batches=None, anchor_confidence=CONFIDENCE):
    tracker = Tracker() if tracker is None else tracker
    offsets, overlap_offsets = [0], [0]
    gt_lengths, overlaps, boxes, track_ids, anchor_flags = [], [], [], [], []
    local = []
    with labels.open(f"labels/roi/{video}.jsonl") as truth:
        for rows, positions, frames in cached_batches(video, length, signature) if batches is None else batches:
            for i, frame in enumerate(frames):
                frame_detections = rows[positions[i]:positions[i+1]]
                vehicles = frame_detections[(frame_detections[:,5] >= 2)
                                            & (frame_detections[:,4].astype(np.float64) >= MIN_SIGNAL)]
                vehicles = vehicles[np.argsort(-vehicles[:, 4], kind="stable")]
                center_boxes = vehicles[:, :4].astype(np.float64)
                reps, truck_signal, group = vehicle_clusters(vehicles)
                track_evidence = truck_signal if evidence is None else evidence(vehicles, truck_signal, group)
                assigned = tracker.update(frame, center_boxes[reps], track_evidence)
                region = polygons[video](frame)
                in_roi = saved.in_roi(center_boxes, region)
                base = np.flatnonzero(in_roi & (vehicles[:,5] == TRUCK)
                                      & (vehicles[:,4].astype(np.float64)>=anchor_confidence))
                clusters = reps[in_roi[reps]]
                indices = np.r_[base, clusters]
                coords = center_boxes[indices]
                label = json.loads(next(truth))
                assert label["video_id"] == video and label["frame_idx"] == frame
                gt, classes, _ = label_arrays(label)
                gt = gt[classes == TRUCK]
                gt_lengths.append(len(gt))
                overlaps.append(overlaps_xyxy(coords, gt).ravel())
                boxes.append(coords)
                track_ids.append(assigned[group[indices]])
                anchor_flags.append(np.arange(len(indices)) < len(base))
                if return_local_evidence:
                    local.append(track_evidence[group[indices]])
                offsets.append(offsets[-1]+len(indices))
                overlap_offsets.append(overlap_offsets[-1]+len(coords)*len(gt))
        assert next(truth, None) is None
    assert len(gt_lengths) == length
    data = (tracker.features(), np.asarray(offsets), np.asarray(overlap_offsets), np.asarray(gt_lengths),
            np.concatenate(overlaps), np.concatenate(boxes), np.concatenate(track_ids), np.concatenate(anchor_flags))
    return (*data, np.concatenate(local)) if return_local_evidence else data


def candidates():
    # Fallback baseline, static-only cleanup, and motion-supported rescue settings.
    controls = [(s, duration, 1.1, 2, 0.) for s, duration in product((.10, .20, .35, .55), (8., 16., 30.))]
    rescue = [(s, 12., t, rank, motion)
              for s, t, rank, motion in product((0., .15, .30, .50), (.25,.35,.45,.55,.65,.75,.85),
                                                (2, 3, 4, 5), (0.,.20,.45,.80))]
    refined = product((.40, .50, .60, .75, .90), (8., 12., 18.), (.78, .82, .85, .89, .92),
                      (4, 5, 6, 7), (.65, .80, 1., 1.20))
    return np.array(list(dict.fromkeys([BASE, *controls, *rescue, *refined])), dtype=np.float64)


def params_dict(row):
    static, length, signal, rank, motion = row
    return {"static_motion_cutoff": static, "static_min_frames": int(length), "truck_signal": signal,
            "truck_support_frames": SUPPORT_RANKS[int(rank)-2] if rank >= 2 else None,
            "minimum_rescue_track_motion": motion}


def f1(rows):
    tp, fp, fn = np.moveaxis(rows, -1, 0)
    denominator = 2*tp+fp+fn
    return np.divide(2*tp, denominator, out=np.zeros(tp.shape), where=denominator>0)


def selection(data):
    # Choose per-camera-group settings using only the other campuses.
    # The comparison starts with truck F1 and observes overall micro F1 separately.
    out = {}
    for held_site in sorted({v.split("_")[0] for v in data}):
        training = np.stack([counts for video, counts in data.items() if not video.startswith(held_site+"_")]).sum(axis=0)
        f = f1(training[0])
        eligible = training[0,:,0] >= training[0,0,0]
        valid = np.flatnonzero(eligible)
        out[held_site] = int(valid[np.argmax(f[valid])])
    return out


def publish(params, by_video, patch):
    grid_path = OUT / "grid_counts.npz"
    temporary = grid_path.with_suffix(".part")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, params=params, ious=IOU, **by_video)
    temporary.replace(grid_path)
    total = np.stack(list(by_video.values())).sum(axis=0)
    settings = selection(by_video)
    held = np.sum([values[:, settings[video.split("_")[0]], :]
                   for video, values in by_video.items()], axis=0)
    profile_names = [str(iou) for iou in IOU]
    truck_scores = f1(total[0])
    valid = np.flatnonzero(total[0,:,0] >= total[0,0,0])
    peak = int(valid[np.argmax(truck_scores[valid])])
    outcomes = {}
    for j, iou in enumerate(profile_names):
        prior = patch["profiles"][iou]["after"]
        original = np.asarray([[prior["by_class"][name][key] for key in ("TP","FP","FN")] for name in CLASSES])
        np.testing.assert_array_equal(original[TRUCK], total[j,0])
        results = {}
        for name, counts in (("held_campus", held[j]), ("best_on_same_test", total[j,peak])):
            now = original.copy()
            now[TRUCK] = counts
            results[name] = class_and_micro(now)
        outcomes[iou] = {"baseline": prior, **results}
    write_json(OUT / "summary.json", {
        "checkpoint_sha256": patch["checkpoint_sha256"], "labels_sha256": patch["patched_labels_sha256"],
        "frames": patch["frames"], "configurations": len(params),
        "same_test_settings": params_dict(params[peak]),
        "held_campus_settings": {name: params_dict(params[index]) for name,index in settings.items()},
        "profiles": outcomes,
        "per_video_truck": {video: {
            "baseline_025": metrics(counts[0,0]),
            "held_campus_025": metrics(counts[0,settings[video.split("_")[0]]]),
            "best_on_same_test_025": metrics(counts[0,peak])} for video, counts in by_video.items()},
    })
    for name in ("baseline", "held_campus", "best_on_same_test"):
        print(name, outcomes["0.25"][name]["by_class"]["truck"], outcomes["0.25"][name]["f1"], flush=True)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    patch = json.loads(LABELS.with_name("ket_qua_cham_lai.json").read_text())
    with LABELS.open("rb") as stream:
        from hashlib import file_digest
        assert file_digest(stream, "sha256").hexdigest() == patch["patched_labels_sha256"]
    params = candidates()
    by_video = {}
    start = time.perf_counter()
    with zipfile.ZipFile(ARCHIVE) as archive, zipfile.ZipFile(LABELS) as labels:
        manifest, polygons = manifest_and_rois(archive)
        for video in sorted(manifest["videos_included"]):
            length = manifest["per_video"][video]["frames"]
            data = video_data(video, length, archive, labels, polygons, patch)
            by_video[video] = np.stack([grid_score(params, *data, iou) for iou in IOU])
            print(f"{video}: evaluated {length} frames | {time.perf_counter()-start:.1f}s", flush=True)
    publish(params, by_video, patch)


if __name__ == "__main__":
    main()
