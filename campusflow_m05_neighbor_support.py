"""Filter weak person and motorcycle detections with nearby video frames."""

from itertools import product
import json
import time
import zipfile

import numpy as np
from numba import njit

from campusflow_m04_ablation import ARCHIVE, manifest_and_rois, saved
from campusflow_m04_ablation_score import label_arrays, overlaps_xyxy
from campusflow_m05_frame_predictions import CHUNK, PREDICTIONS
from campusflow_relabel_eval import DESTINATION
from kaggle_baselines.runtime import write_json


OUT = DESTINATION / "score_refinement_025"
LABELS = DESTINATION / "frame_audit/review_xe_tai/labels_truck_review.zip"
BASE = (.05, .11)
SUPPORT = tuple(product((.25, .40), (.02, .05))) + tuple(product((.15, .25, .35), (.04, .06)))


@njit(cache=True)
def count_settings(params, score, overlap, support, height, eval_iou=.25):
    totals = np.zeros((len(params), 3), dtype=np.int64)
    used = np.zeros(overlap.shape[1], dtype=np.bool_)
    for k in range(len(params)):
        threshold, protect, policy, at_least, size_limit, size_score = params[k]
        tp, fp = 0, 0
        used[:] = False
        for i in range(len(score)):
            if score[i] < threshold:
                break
            if score[i] < protect and support[int(policy),i] < at_least:
                continue
            if size_limit > 0 and height[i] < size_limit and score[i] < size_score:
                continue
            if size_limit < 0 and height[i] >= -size_limit and score[i] < size_score:
                continue
            best, value = -1, eval_iou
            for j in range(overlap.shape[1]):
                if not used[j] and overlap[i,j] >= value:
                    best, value = j, overlap[i,j]
            if best >= 0:
                used[best] = True
                tp += 1
            else:
                fp += 1
        totals[k, 0] = tp
        totals[k, 1] = fp
        totals[k, 2] = overlap.shape[1]-tp
    return totals


def grids():
    choices = []
    for cid, (conf, protection, initial) in enumerate((((.02,.025,.03,.04,.05), (.04,.06,.08), BASE[0]),
                                                      ((.07,.08,.09,.10,.11), (.12,.15,.18), BASE[1]))):
        result = [(initial, 0., 0, 0)]
        result.extend((c,0.,0,0) for c in conf if c != initial)
        result.extend((c,p,s,n) for c,p,s,n in product(conf,protection,range(4),(1,2,3)) if c < p)
        if cid == 0:
            local = product((.02,.0225,.025,.0275,.03),(.028,.032,.036,.04,.045),range(len(SUPPORT)),(1,2))
        else:
            local = product((.04,.05,.06,.07,.075,.08,.085,.09),(.10,.125,.15,.175),range(len(SUPPORT)),(2,3,4))
        result.extend((c,p,s,n) for c,p,s,n in local if c < p)
        all_sizes = [(*rule,0.,0.) for rule in dict.fromkeys(result)]
        if cid == 0:
            near = [(.02,.036,6,1),(.02,.04,1,1),(.0225,.036,6,1),(.02,0.,0,0)]
            guards = product((16.,24.,32.,48.,-72.,-108.),(.025,.035,.05,.08))
        else:
            near = [(.08,.15,9,2),(.08,.15,1,3),(.07,.15,9,2),(.10,0.,0,0)]
            guards = product((16.,24.,32.,48.,-72.,-108.),(.09,.10,.12,.15))
        guards = list(guards)
        all_sizes.extend((*rule,px,score) for rule,(px,score) in product(near,guards))
        choices.append(np.asarray(list(dict.fromkeys(all_sizes))))
    return choices


def support_for(frame, coords, predictions):
    support = np.zeros((len(SUPPORT),len(coords)),dtype=np.int8)
    for neighbor in (frame-2,frame-1,frame+1,frame+2):
        if 0 <= neighbor < len(predictions):
            boxes, scores = predictions[neighbor]
            iou = overlaps_xyxy(coords, boxes)
            for k, (cutoff, strong) in enumerate(SUPPORT):
                if len(boxes):
                    support[k] += ((iou >= cutoff) & (scores[None,:] >= strong)).any(axis=1)
    return support


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    ref = json.loads((OUT/"summary.json").read_text())
    prior = json.loads(LABELS.with_name("ket_qua_cham_lai.json").read_text())
    params = grids()
    totals = {}
    start = time.perf_counter()
    with zipfile.ZipFile(ARCHIVE) as archive, zipfile.ZipFile(LABELS) as label_zip:
        manifest, regions = manifest_and_rois(archive)
        for video in sorted(manifest["videos_included"]):
            frames = manifest["per_video"][video]["frames"]
            observations = ([],[])
            for lo in range(0,frames,CHUNK):
                with np.load(PREDICTIONS / f"{video}_{lo:06d}.npz",allow_pickle=False) as cache:
                    rows, offsets = cache["rows"], cache["offsets"]
                    signature = json.loads(cache["signature"].item())
                    assert signature["nms"] == .20 and signature["labels_sha256"] == prior["original_labels_sha256"]
                for a,b in zip(offsets,offsets[1:]):
                    for cid in range(2):
                        selected = rows[a:b]
                        selected = selected[(selected[:,5] == cid) & (selected[:,4].astype(np.float64) >= .02)]
                        order = np.argsort(-selected[:,4],kind="stable")
                        p = selected[order]
                        observations[cid].append((p[:,:4].astype(np.float64),p[:,4].astype(np.float64)))
            assert all(len(x)==frames for x in observations)
            sums = [np.zeros((len(conf),3),dtype=np.int64) for conf in params]
            with label_zip.open(f"labels/roi/{video}.jsonl") as lines:
                for frame, raw in enumerate(lines):
                    label = json.loads(raw)
                    assert label["frame_idx"]==frame
                    truth, classes, _ = label_arrays(label)
                    region = regions[video](frame)
                    for cid, config in enumerate(params):
                        coords,scores = observations[cid][frame]
                        mask = saved.in_roi(coords,region) & (scores>=config[:,0].min())
                        coords,scores = coords[mask],scores[mask]
                        overlaps = overlaps_xyxy(coords,truth[classes==cid])
                        help_from_neighbors = support_for(frame,coords,observations[cid])
                        sums[cid] += count_settings(config,scores,overlaps,help_from_neighbors,coords[:,3]-coords[:,1])
            for cid in range(2):
                before = ref["thresholds"][cid].index(BASE[cid])
                np.testing.assert_array_equal(sums[cid][0],ref["per_video_counts"][video][cid][before])
            totals[video] = [x.tolist() for x in sums]
            print(video, frames, f"{time.perf_counter()-start:.1f}s",flush=True)
    write_json(OUT/"neighbor_support.json",{
        "labels_sha256":prior["patched_labels_sha256"],"frames":prior["frames"],"iou":.25,
        "grid":[[
            {"confidence":c,"keep_high":p,"neighbor_iou":SUPPORT[int(s)][0],
             "neighbor_score":SUPPORT[int(s)][1],"support_frames":int(n),
             "size_limit_px":abs(px),"size_range":"smaller" if px > 0 else "larger",
             "size_confidence":minimum}
            for c,p,s,n,px,minimum in group] for group in params],
        "per_video_counts":totals,
    })
    print("Verified across all videos",flush=True)


if __name__=="__main__":
    main()
