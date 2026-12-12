"""Cache M05 detections from overlapping crops of the upper ROI."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
import zipfile

import numpy as np
import torch

from campusflow_m04_ablation import ARCHIVE, image_array, manifest_and_rois, saved
from campusflow_m05_frame_predictions import CHUNK
from campusflow_relabel_eval import DESTINATION
import run_inference


OUT = DESTINATION / "extended_refinement_025"
COCO_OUT = DESTINATION / "coco_extended_refinement_025"
DETAIL_OUT = DESTINATION / "hybrid_track_detail_025"
SIGNATURE = {"checkpoint": run_inference.EXPECTED_HASH, "nms": .20,
             "tile_width": 1080, "tile_height": 624, "floor": .04,
             "layout": "upper-roi-tiles-v1"}


def pilot_frames(length):
    blocks = np.linspace(0, length - 16, 6, dtype=int)
    return np.concatenate([np.arange(start, start + 16) for start in blocks])


def regions(polygons, width, height):
    points = np.concatenate(polygons)
    tile_width = min(width, SIGNATURE["tile_width"])
    tile_height = min(height, SIGNATURE["tile_height"])
    left = max(0, int(points[:, 0].min()) - 32)
    right = min(width, int(points[:, 0].max()) + 33)
    stop = max(0, min(width - tile_width, right - tile_width))
    start = min(left, stop)
    out = []
    for x in sorted({start, stop}):
        local = points[(points[:, 0] >= x) & (points[:, 0] <= x + tile_width)]
        top = int((local if len(local) else points)[:, 1].min())
        y = max(0, min(height - tile_height, top - 72))
        out.append((x, y, x + tile_width, y + tile_height))
    return out


def detail_regions(polygons, width, height):
    """Use smaller overlapping crops along the far edge of the region."""
    points = np.concatenate(polygons)
    tile_width, tile_height = min(768, width), min(456, height)
    x0 = max(0, int(points[:, 0].min()) - 40)
    x1 = min(width, int(points[:, 0].max()) + 41)
    end = max(0, x1 - tile_width)
    start = min(x0, end)
    n = 1 + int(np.ceil((end - start) / (tile_width * .80)))
    out = []
    for x in np.linspace(start, end, n, dtype=int):
        local = points[(points[:, 0] >= x) & (points[:, 0] <= x + tile_width)]
        top = int((local if len(local) else points)[:, 1].min())
        y = max(0, min(height - tile_height, top - 50))
        out.append((x, y, x + tile_width, y + tile_height))
    return out


def recover(item, tile, shape, polygons):
    x, y, x2, y2 = tile
    labels = item["labels"]
    mask = (labels <= 2) & (item["scores"] >= SIGNATURE["floor"])
    boxes = item["boxes"][mask].cpu().numpy()
    good = np.ones(len(boxes), dtype=bool)
    # Discard clipped detections along artificial edges, including overlap seams.
    for axis, begin, end, limit in ((0, x, x2, shape[-1]), (1, y, y2, shape[-2])):
        if begin:
            good &= boxes[:, axis] >= 5
        if end < limit:
            good &= boxes[:, axis + 2] <= end - begin - 5
    boxes += np.array([x, y, x, y], dtype=boxes.dtype)
    good &= saved.in_roi(boxes, polygons)
    return np.column_stack((boxes, item["scores"][mask].cpu().numpy(),
                            labels[mask].cpu().numpy() - 1))[good].astype(np.float32)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "full"))
    parser.add_argument("--coco", action="store_true", help="Use the original TorchVision COCO checkpoint")
    parser.add_argument("--detail", action="store_true", help="Run smaller overlapping ROI crops")
    parser.add_argument("--video", action="append", help="Limit inference to selected video IDs")
    parser.add_argument("--stride", type=int, default=1, help="Evaluate every Nth frame in full mode")
    args = parser.parse_args()
    if args.stride < 1 or (args.phase == "pilot" and args.stride != 1):
        parser.error("Use a positive stride in full mode and stride 1 in pilot mode")
    root = (DETAIL_OUT / ("coco" if args.coco else "m05") if args.detail else (COCO_OUT if args.coco else OUT)) / "tiles"
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    signature_fields = SIGNATURE.copy()
    if args.detail:
        signature_fields.update(tile_width=768, tile_height=456, layout="upper-roi-detail-v1")
    if args.coco:
        from campusflow_coco_baselines import load_model

        model, class_mapping, source = load_model("M05")
        signature_fields["checkpoint"] = source["sha256"]
        signature_fields["class_mapping"] = class_mapping
        remap = torch.full((91,), 91, dtype=torch.int64, device="cuda")
        for label, class_id in class_mapping.items():
            remap[label] = class_id + 1
    else:
        model = run_inference.load_model()
    model.roi_heads.nms_thresh = SIGNATURE["nms"]
    model.roi_heads.score_thresh = SIGNATURE["floor"]
    start_time = time.perf_counter()
    with zipfile.ZipFile(ARCHIVE) as archive, ThreadPoolExecutor(max_workers=2) as pool:
        manifest, rois = manifest_and_rois(archive)
        signature = json.dumps({**signature_fields, "labels": manifest["labels_archive_sha256"]}, sort_keys=True)
        videos = set(manifest["videos_included"])
        if args.video:
            missing = set(args.video) - videos
            if missing:
                parser.error(f"Unknown video IDs: {sorted(missing)}")
            videos = set(args.video)
        phase = args.phase if args.stride == 1 else f"{args.phase}_stride{args.stride}"
        for video in sorted(videos):
            length = manifest["per_video"][video]["frames"]
            wanted = pilot_frames(length) if args.phase == "pilot" else np.arange(0, length, args.stride)
            for lo in range(0, len(wanted), CHUNK):
                frames = wanted[lo:lo + CHUNK]
                path = root / f"{phase}_{video}_{lo:06d}.npz"
                if path.exists():
                    with np.load(path, allow_pickle=False) as cached:
                        assert cached["signature"].item() == signature
                        np.testing.assert_array_equal(cached["frames"], frames)
                    continue
                pilot = {}
                pilot_path = root / f"pilot_{video}_000000.npz"
                if args.phase == "full" and pilot_path.exists():
                    with np.load(pilot_path, allow_pickle=False) as cached:
                        assert cached["signature"].item() == signature
                        pilot = dict(zip(cached["frames"], np.split(cached["rows"], cached["offsets"][1:-1]), strict=True))
                rows = {}
                compute_frames = [frame for frame in frames if frame not in pilot]

                def decode(frame):
                    return pool.submit(image_array, archive, f"final_v268/frames/{video}/{frame:06d}.jpg")

                pending = decode(compute_frames[0]) if compute_frames else None
                for pos, frame in enumerate(compute_frames):
                    image = pending.result()
                    pending = decode(compute_frames[pos + 1]) if pos + 1 < len(compute_frames) else None
                    polygons = rois[video](frame)
                    layout = detail_regions if args.detail else regions
                    tiles = layout(polygons, image.shape[-1], image.shape[-2])
                    crops = [image[:, y:y2, x:x2].cuda().float().div_(255) for x, y, x2, y2 in tiles]
                    output = [item for offset in range(0, len(crops), 2) for item in model(crops[offset:offset + 2])]
                    if args.coco:
                        for item in output:
                            item["labels"] = remap[item["labels"]]
                    rows[frame] = np.concatenate([recover(item, tile, image.shape, polygons)
                                                  for item, tile in zip(output, tiles, strict=True)])
                combined = [rows[frame] if frame in rows else pilot[frame] for frame in frames]
                partial = path.with_suffix(".part")
                with partial.open("wb") as stream:
                    np.savez_compressed(stream, signature=signature, frames=frames,
                                        offsets=np.r_[0, np.cumsum([len(p) for p in combined])],
                                        rows=np.concatenate(combined))
                partial.replace(path)
                print(f"{video}: {lo + len(frames)}/{len(wanted)} | {time.perf_counter() - start_time:.1f}s", flush=True)


if __name__ == "__main__":
    main()
