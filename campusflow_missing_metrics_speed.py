"""Measure the GPU inference passes used by the CampusFlow improvement stages."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
import zipfile

import numpy as np
import torch
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
from torchvision.ops import boxes as box_ops

from campusflow_coco_baselines import load_model
from campusflow_m04_ablation import ARCHIVE, image_array, manifest_and_rois
from campusflow_m05_tiled_inference import detail_regions, regions
from campusflow_relabel_eval import DESTINATION
from kaggle_baselines.runtime import write_json
import run_inference


OUTPUT = DESTINATION / 'stage_metrics_19'
COMPONENTS = ('base', 'v1_class_nms', 'v1_broad', 'm05_full', 'm05_broad', 'v1_detail', 'v2_full')


def timed(action):
    torch.cuda.synchronize()
    start = time.perf_counter()
    action()
    torch.cuda.synchronize()
    return time.perf_counter() - start


def selected_nms(model, images, requested):
    native = box_ops.batched_nms
    active = requested.index(.20)

    def capture(boxes, scores, labels, threshold):
        if threshold == .20:
            choices = [native(boxes, scores, labels, n) for n in requested]
            return choices[active]
        return native(boxes, scores, labels, threshold)

    # Limit the temporary interception to RoI processing, leaving RPN NMS untouched.
    original = model.roi_heads.postprocess_detections

    def postprocess(*args):
        box_ops.batched_nms = capture
        try:
            return original(*args)
        finally:
            box_ops.batched_nms = native

    model.roi_heads.postprocess_detections = postprocess
    try:
        return model(images)
    finally:
        model.roi_heads.postprocess_detections = original


def crop_views(batch, rois, layout):
    return [img[:, top:bottom, x:right] for img, roi in zip(batch, rois, strict=True)
            for x, top, right, bottom in layout(roi, img.shape[-1], img.shape[-2])]


def crop_forward(model, crops):
    for start in range(0, len(crops), 2):
        model(crops[start:start + 2])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-m05', action='store_true', help='Remeasure only the M05 full-frame passes')
    args = parser.parse_args()
    target = OUTPUT / 'inference_speed.json'
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    tuned = run_inference.load_model()
    tuned.roi_heads.nms_thresh, tuned.roi_heads.score_thresh = .20, .02
    if args.refresh_m05:
        videos = json.loads(target.read_text())['by_video']
    else:
        original, _, _ = load_model('M05')
        second = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1,
                                          rpn_post_nms_top_n_test=1000).cuda().eval()
        second.roi_heads.nms_thresh, second.roi_heads.score_thresh = .55, .04
        second.roi_heads.detections_per_img = 500
        videos = {}
    warm = True
    with zipfile.ZipFile(ARCHIVE) as archive, ThreadPoolExecutor(max_workers=2) as pool:
        manifest, rois = manifest_and_rois(archive)
        for vid in sorted(manifest['videos_included']):
            length = manifest['per_video'][vid]['frames']
            sample = [i for anchor in np.linspace(0, length - 4, 6, dtype=int) for i in range(anchor, anchor + 4)]
            elapsed = dict.fromkeys(COMPONENTS, 0.)
            detail_count = 0
            for offset in range(0, len(sample), 2):
                indices = sample[offset:offset + 2]
                paths = [f'final_v268/frames/{vid}/{frame:06d}.jpg' for frame in indices]
                frames = [img.cuda().float().div_(255) for img in pool.map(lambda path: image_array(archive, path), paths)]
                polygons = [rois[vid](frame) for frame in indices]
                broad = crop_views(frames, polygons, regions)
                detail_frames = [k for k, i in enumerate(indices) if i % 2 == 0]
                detail = crop_views([frames[k] for k in detail_frames], [polygons[k] for k in detail_frames], detail_regions)
                detail_count += len(detail_frames)

                def v2():
                    with torch.autocast('cuda', dtype=torch.float16):
                        second(frames)

                def trials():
                    if args.refresh_m05:
                        yield 'm05_full', lambda: selected_nms(tuned, frames, (.20, .40))
                        return
                    original.roi_heads.nms_thresh, original.roi_heads.score_thresh = .70, .25
                    yield 'base', lambda: original(frames)
                    original.roi_heads.nms_thresh, original.roi_heads.score_thresh = .20, .001
                    yield 'v1_class_nms', lambda: selected_nms(original, frames, (.10, .20, .30))
                    original.roi_heads.score_thresh = .04
                    yield 'v1_broad', lambda: crop_forward(original, broad)
                    yield 'v1_detail', lambda: crop_forward(original, detail)
                    tuned.roi_heads.score_thresh = .02
                    yield 'm05_full', lambda: selected_nms(tuned, frames, (.20, .40))
                    tuned.roi_heads.score_thresh = .04
                    yield 'm05_broad', lambda: crop_forward(tuned, broad)
                    yield 'v2_full', v2

                if warm:
                    for _ in range(2):
                        for _, action in trials():
                            timed(action)
                    warm = False
                for key, action in trials():
                    elapsed[key] += timed(action)
            if args.refresh_m05:
                assert videos[vid]['frames'] == len(sample) and videos[vid]['detail_frames'] == detail_count
                videos[vid]['seconds']['m05_full'] = elapsed['m05_full']
            else:
                videos[vid] = dict(frames=len(sample), detail_frames=detail_count, seconds=elapsed)
            print(f'GPU sample {vid}: {len(sample)} frames, {sum(elapsed.values()):.1f}s', flush=True)
    frame_count = sum(v['frames'] for v in videos.values())
    seconds = {key: sum(v['seconds'][key] for v in videos.values()) for key in COMPONENTS}
    stages = []
    for stage in range(20):
        parts = ['base' if stage == 0 else 'v1_class_nms']
        if stage >= 3:
            parts += ['v1_broad']
        if stage >= 6:
            parts += ['m05_full', 'm05_broad']
        if stage >= 15:
            parts += ['v1_detail']
        if stage >= 16:
            parts += ['v2_full']
        stages.append(dict(stage=stage, detector_fps=frame_count / sum(seconds[k] for k in parts), components=parts))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(target, dict(gpu=torch.cuda.get_device_name(), frames=frame_count, batch=2,
        v2_precision='float16 autocast', other_precision='FP32 TF32 enabled', seconds=seconds, by_video=videos, stages=stages,
        scope='sum of synchronized elapsed GPU inference passes; resize, forward, and detector NMS included; JPEG reads, device uploads, cross-frame and cross-model postprocessing, and scoring excluded'))


if __name__ == '__main__':
    main()
