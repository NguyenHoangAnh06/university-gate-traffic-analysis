"""Cache paired Faster R-CNN predictions for the YOLO report's spatial methods."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2

from campusflow_coco_baselines import load_model
from campusflow_hybrid_verify import load_frame_boxes, save_frame_boxes
from campusflow_m04_ablation import ARCHIVE, image_array, manifest_and_rois, saved
from campusflow_relabel_eval import DESTINATION
import run_inference


OUT = DESTINATION / "yolo_report_transfer"


def sample_frames(length):
    return np.linspace(0, length - 1, 24, dtype=int)


def report_crops(width, height):
    # Three equal crops, with a step of 75% of the crop width.
    crop_width = round(width / 2.5)
    top, bottom = round(.25 * height), round(.63 * height)
    return [(x, top, x + crop_width, bottom)
            for x in (0, round((width - crop_width) / 2), width - crop_width)]


def rows_for(output, mapping, route, region, shape, roi):
    x, y, right, bottom = region
    detections = torch.column_stack((output['boxes'], output['scores'], output['labels'])).cpu().numpy()
    classes = mapping[detections[:, 5].astype(int)]
    keep = np.isin(classes, route)
    boxes = detections[:, :4]
    sizes = boxes[:, 2:] - boxes[:, :2]
    keep &= (sizes > 0).all(axis=1)
    if region != (0, 0, shape[1], shape[0]):
        keep &= sizes.prod(axis=1) <= 96 ** 2
        if x > 0:
            keep &= boxes[:, 0] >= 2
        if y > 0:
            keep &= boxes[:, 1] >= 2
        if right < shape[1]:
            keep &= boxes[:, 2] <= right - x - 2
        if bottom < shape[0]:
            keep &= boxes[:, 3] <= bottom - y - 2
    boxes += np.asarray((x, y, x, y), dtype=boxes.dtype)
    keep &= saved.in_roi(boxes, roi)
    detections[:, 5] = classes
    return detections[keep]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('coco', 'm05', 'coco_v2'), required=True)
    parser.add_argument('--mode', choices=('pilot', 'full'), default='pilot')
    parser.add_argument('--sources', nargs='+', choices=('native', 'highres', 'crop'), default=['native', 'highres', 'crop'])
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--amp', action='store_true', help='Use CUDA float16 autocast for dense inference')
    parser.add_argument('--all-classes', action='store_true', help='Keep all five project classes')
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--video', action='append')
    args = parser.parse_args()
    if args.stride < 1 or args.batch < 1 or (args.mode == 'pilot' and args.stride != 1):
        parser.error('Use a positive stride in full mode')
    if (args.amp or args.all_classes) and args.output_dir is None:
        parser.error('Use a separate output directory for changed inference settings')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.model in ('coco', 'coco_v2'):
        if args.model == 'coco':
            model, classes, provenance = load_model('M05')
            checkpoint = provenance['sha256']
        else:
            weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
            model = fasterrcnn_resnet50_fpn_v2(weights=weights, rpn_post_nms_top_n_test=1000).cuda().eval()
            names = weights.meta['categories']
            classes = {names.index(name): cid for cid, name in enumerate(('person', 'motorcycle', 'car', 'bus', 'truck'))}
            filename = Path(weights.url).name
            with (Path(torch.hub.get_dir()) / 'checkpoints' / filename).open('rb') as stream:
                checkpoint = file_digest(stream, 'sha256').hexdigest()
            assert checkpoint.startswith(Path(filename).stem.rsplit('-', 1)[1])
        mapping = np.full(91, -1, dtype=int)
        for label, cid in classes.items():
            mapping[label] = cid
        route = (0, 3)
    else:
        model = run_inference.load_model()
        mapping = np.arange(6) - 1
        route, checkpoint = (1, 2, 4), run_inference.EXPECTED_HASH
    if args.all_classes:
        route = tuple(range(5))
    model.roi_heads.score_thresh = .04
    model.roi_heads.nms_thresh = .55
    model.roi_heads.detections_per_img = 500
    native = (model.transform.min_size, model.transform.max_size)
    highres = ((round(native[0][-1] * 1.2),), round(native[1] * 1.2))
    out = args.output_dir or OUT / args.mode / args.model
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with zipfile.ZipFile(ARCHIVE) as archive, ThreadPoolExecutor(max_workers=1) as pool, \
            torch.autocast('cuda', dtype=torch.float16, enabled=args.amp):
        manifest, rois = manifest_and_rois(archive)
        videos = set(manifest['videos_included'])
        if args.video and not set(args.video) <= videos:
            parser.error('Unknown video ID')
        for video in sorted(args.video or videos):
            length = manifest['per_video'][video]['frames']
            frames = sample_frames(length) if args.mode == 'pilot' else np.arange(0, length, args.stride)
            for start_frame in range(0, len(frames), 200):
                wanted = frames[start_frame:start_frame + 200]
                jobs = {}
                for name in args.sources:
                    size = highres if name == 'highres' else native
                    path = out / f'{name}_{video}_{start_frame:06d}.npz'
                    protocol = dict(source=name, checkpoint=checkpoint, size=size, roi=manifest['labels_archive_sha256'],
                                    crop='three-25-63-overlap25-area9216', nms=.55, floor=.04, cap=500)
                    if args.mode == 'full':
                        protocol['stride'] = args.stride
                    if args.output_dir is not None:
                        protocol.update(classes=route, amp=args.amp, batch=args.batch)
                    signature = json.dumps(protocol, sort_keys=True)
                    if path.exists():
                        assert load_frame_boxes(path, wanted)[2] == signature
                    else:
                        jobs[name] = path, signature, size, []
                if not jobs:
                    continue

                def decode(frame):
                    return pool.submit(image_array, archive, f'final_v268/frames/{video}/{frame:06d}.jpg')

                if args.mode == 'full' and len(jobs) == 1 and 'crop' not in jobs:
                    (path, signature, size, rows), = jobs.values()
                    model.transform.min_size, model.transform.max_size = size
                    batch = args.batch
                    pending = [decode(frame) for frame in wanted[:batch]]
                    for k in range(0, len(wanted), batch):
                        images = [future.result().cuda().float().div_(255) for future in pending]
                        pending = [decode(frame) for frame in wanted[k + batch:k + 2 * batch]]
                        for frame, image, result in zip(wanted[k:k + batch], images, model(images), strict=True):
                            height, width = image.shape[-2:]
                            rows.append(rows_for(result, mapping, route, (0, 0, width, height), (height, width), rois[video](frame)))
                    save_frame_boxes(path, wanted, rows, signature)
                    print(f'{args.model} {video} {start_frame + len(wanted)}/{len(frames)} | {time.perf_counter() - start:.1f}s', flush=True)
                    continue

                future = decode(wanted[0])
                for k, frame in enumerate(wanted):
                    image = future.result().cuda().float().div_(255)
                    if k + 1 < len(wanted):
                        future = decode(wanted[k + 1])
                    height, width = image.shape[-2:]
                    roi = rois[video](frame)
                    for name, (_, _, size, rows) in jobs.items():
                        model.transform.min_size, model.transform.max_size = size
                        regions = report_crops(width, height) if name == 'crop' else [(0, 0, width, height)]
                        selected = tuple(cid for cid in route if name != 'crop' or cid < 2)
                        values = []
                        for region in regions:
                            x, y, right, bottom = region
                            output, = model([image[:, y:bottom, x:right]])
                            values.append(rows_for(output, mapping, selected, region, (height, width), roi))
                        rows.append(np.concatenate(values))
                for path, signature, _, rows in jobs.values():
                    save_frame_boxes(path, wanted, rows, signature)
                print(f'{args.model} {video} {start_frame + len(wanted)}/{len(frames)} | {time.perf_counter() - start:.1f}s', flush=True)


if __name__ == '__main__':
    main()
