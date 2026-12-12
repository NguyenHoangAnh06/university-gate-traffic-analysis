"""Evaluate the selected IoU 0.25 configuration at IoU 0.50 without retuning."""

import json
import zipfile

import numpy as np
import torch

from campusflow_m04_ablation import ARCHIVE, CLASSES, image_array, manifest_and_rois, saved
from campusflow_m04_ablation_score import label_arrays, overlaps_xyxy
from campusflow_m05_class_thresholds import predict, score
from campusflow_m05_frame_predictions import CHUNK, PREDICTIONS
from campusflow_m05_neighbor_support import SUPPORT, count_settings, support_for
from campusflow_m05_truck_tracks import params_dict
from campusflow_relabel_eval import DESTINATION, class_and_micro
from kaggle_baselines.runtime import write_json
import run_inference


OUT = DESTINATION / "f1_refinement_025"
REVIEW = DESTINATION / "frame_audit/review_xe_tai"
LABELS = REVIEW / "labels_truck_review.zip"
TRUCK = CLASSES.index("truck")


def local_rule(config):
    policy = SUPPORT.index((config["neighbor_iou"],config["neighbor_score"])) if "neighbor_iou" in config else 0
    sign = 1 if config.get("size_range") == "smaller" else -1
    return np.array([[config["confidence"],config.get("keep_high",0.),policy,
                      config.get("support_frames",0),sign*config.get("size_limit_px",0.),
                      config.get("size_confidence",0.)]])


def score_people_and_motorcycle(config, patch):
    thresholds = [local_rule(config[key]) for key in ("pedestrian","motorcycle")]
    if any(row[0,0] < .02 for row in thresholds):
        raise ValueError("The selected confidence is below the archived predictions' score floor")
    selected = np.zeros((2,2,3),dtype=np.int64)
    with zipfile.ZipFile(ARCHIVE) as archive, zipfile.ZipFile(LABELS) as corrected:
        manifest, rois = manifest_and_rois(archive)
        for video in sorted(manifest["videos_included"]):
            frames = manifest["per_video"][video]["frames"]
            observations = ([],[])
            for lo in range(0,frames,CHUNK):
                with np.load(PREDICTIONS/f"{video}_{lo:06d}.npz",allow_pickle=False) as cache:
                    rows, offsets = cache["rows"], cache["offsets"]
                    signature = json.loads(cache["signature"].item())
                    assert signature["nms"] == .20 and signature["labels_sha256"] == patch["original_labels_sha256"]
                for a,b in zip(offsets,offsets[1:]):
                    for cid in range(2):
                        rows_frame = rows[a:b]
                        p = rows_frame[(rows_frame[:,5]==cid)&(rows_frame[:,4].astype(np.float64)>=.02)]
                        p = p[np.argsort(-p[:,4],kind="stable")]
                        observations[cid].append((p[:,:4].astype(np.float64), p[:,4].astype(np.float64)))
            assert len(observations[0]) == frames
            with corrected.open(f"labels/roi/{video}.jsonl") as labels:
                for frame, line in enumerate(labels):
                    gt, classes, _ = label_arrays(json.loads(line))
                    roi = rois[video](frame)
                    for cid, rule in enumerate(thresholds):
                        p, s = observations[cid][frame]
                        keep = (s >= rule[0,0]) & saved.in_roi(p,roi)
                        p,s = p[keep],s[keep]
                        overlap = overlaps_xyxy(p,gt[classes==cid])
                        support = support_for(frame,p,observations[cid])
                        height = p[:,3]-p[:,1]
                        for k, iou in enumerate((.25,.50)):
                            selected[k,cid] += count_settings(rule,s,overlap,support,height,iou)[0]
    return selected


@torch.inference_mode()
def original_strict(patch):
    ref = json.loads((DESTINATION/"joint_nms_summary.json").read_text())
    config = [patch["profiles"]["0.25"]["settings"][name] for name in CLASSES]
    iou_index = [ref["iou_grid"].index(iou) for iou in (.25,.50)]
    base = np.zeros((2,len(CLASSES),3),dtype=np.int64)
    for video in ref["videos_scored"]:
        with np.load(DESTINATION/"joint_nms"/f"{video}.npz",allow_pickle=False) as z:
            counts = z["counts"]
        for cid, item in enumerate(config):
            n = ref["nms_grid"].index(item["nms"])
            c = ref["confidence_grid"].index(item["confidence"])
            base[:,cid] += counts[n,iou_index,c,cid]
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    model = run_inference.load_model()
    model.roi_heads.nms_thresh = .20
    with zipfile.ZipFile(ARCHIVE) as archive, zipfile.ZipFile(LABELS) as corrected:
        manifest, rois = manifest_and_rois(archive)
        for video, frames in patch["affected_frames"]["roi"].items():
            requested = set(frames)
            with corrected.open(f"labels/roi/{video}.jsonl") as labels:
                pairs = {i:(a,json.loads(b)) for i,(a,b) in enumerate(zip(
                    saved.json_lines(archive,f"labels/roi/{video}.jsonl"),labels,strict=True)) if i in requested}
            length = manifest["per_video"][video]["frames"]
            for batch in sorted({(idx//2)*2 for idx in requested}):
                ids = range(batch,min(batch+2,length))
                images = [image_array(archive,f"final_v268/frames/{video}/{i:06d}.jpg").cuda().float().div_(255)
                          for i in ids]
                for frame, outputs in zip(ids,predict(model,images,[config]),strict=True):
                    if frame not in pairs:
                        continue
                    before,after = pairs[frame]
                    old,old_class,_ = label_arrays(before)
                    new,new_class,_ = label_arrays(after)
                    roi = rois[video](frame)
                    rows = outputs[0][0]
                    for j,iou in enumerate((.25,.50)):
                        base[j] += score(rows,new,new_class,roi,iou)-score(rows,old,old_class,roi,iou)
    return base


def main():
    results = json.loads((OUT/"summary.json").read_text())
    patch = json.loads((REVIEW/"ket_qua_cham_lai.json").read_text())
    primary = results["max_micro_on_same_test"]
    settings = primary["settings"]
    base = original_strict(patch)
    recorded = np.asarray([[results["baseline"]["by_class"][c][k] for k in ("TP","FP","FN")] for c in CLASSES])
    np.testing.assert_array_equal(base[0],recorded)
    updated = base.copy()
    updated[:,:2] = score_people_and_motorcycle(settings,patch)
    with np.load(DESTINATION/"truck_temporal/grid_counts.npz",allow_pickle=False) as grid:
        index = next(i for i,row in enumerate(grid["params"]) if params_dict(row) == settings["truck_temporal"])
        updated[:,TRUCK] = np.sum([grid[v][:,index,:] for v in grid.files if v not in ("params","ious")],axis=0)
    np.testing.assert_array_equal(updated[0],np.asarray([[primary["by_class"][c][k]
                                                        for k in ("TP","FP","FN")] for c in CLASSES]))
    write_json(OUT/"strict_050.json",{
        "scope":"Same settings selected at IoU 0.25; rescored at IoU 0.50.",
        "frames":patch["frames"],"labels_sha256":patch["patched_labels_sha256"],
        "baseline":class_and_micro(base[1]), "refined":class_and_micro(updated[1]),
    })
    print("Same predictions at IoU 0.50:",class_and_micro(base[1])["f1"],class_and_micro(updated[1])["f1"],flush=True)


if __name__ == "__main__":
    main()
