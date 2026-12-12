"""Preflight the three dataset sources, or perform a bounded CUDA/DDP smoke update."""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torchvision
from torch.nn.parallel import DistributedDataParallel

from detection_data.dataset import detection_collate
from detection_data.sources import sha256
from kaggle_baselines.data import ImageRoots
from kaggle_baselines.models import configure_weights, load_config
from kaggle_baselines.runtime import seed_everything
from mot20_frcnn.data import Inputs, datasets
from mot20_frcnn.loss import MODEL, make_model
from mot20_frcnn.pipeline import WEIGHT_SHA256, run, update_group
from mot20_frcnn.release import MANIFEST, ROOT, verify_source


def verify_membership(parts, rank):
    dense = next(i for i, row in enumerate(parts[2].rows)
                 if row["sequence"] == "MOT20-05" and row["frame_id"] == 1821 - rank * 5)
    return [rank, rank, dense]


def smoke(inputs, device, *, rank, world, weights=None, verify_only=False):
    config = load_config(MODEL)
    train, p04, mot_val, stats, identity = datasets(inputs, config)
    parts = train.datasets
    indices = verify_membership(parts, rank)
    for dataset, index in zip((*parts, *p04.values(), mot_val), (*indices, 0, 0, 0), strict=True):
        row = dataset.rows[index]
        if sha256(dataset.project_root / row["source_image_path"]) != row["sha256"]:
            raise ValueError(f"Image SHA-256 differs: {row['image_id']}")
        dataset[index]
    result = dict(status="PASS", world_size=world, device=str(device), torch=torch.__version__,
                  torchvision=torchvision.__version__, train=len(train), source_train=stats,
                  val={**{source: len(data) for source, data in p04.items()}, "mot20": len(mot_val)},
                  data_identity=identity)
    if verify_only:
        return result

    seed_everything(config["seed"] + rank, device)
    if weights is not None and configure_weights(MODEL, weights)["sha256"] != WEIGHT_SHA256:
        raise ValueError("Unexpected Faster R-CNN weights")
    if world == 1:
        # Real images with a bounded memory footprint for a local one-GPU probe.
        config = dict(config, min_size=320, max_size=512)
    model = make_model(config, pretrained=weights is not None).to(device).train()
    if world == 2:
        model = DistributedDataParallel(model, device_ids=[device.index])
    optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"], momentum=config["momentum"],
                                weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler(device.type, init_scale=1024, enabled=device.type == "cuda")
    first = [data[index] for data, index in zip(parts, indices, strict=True)]
    if world == 2:
        batches = (detection_collate([*first, parts[0][rank + 2]]),
                   detection_collate([parts[1][rank + 2], first[2], parts[0][rank + 4], parts[1][rank + 4]]))
    else:
        batches = tuple(detection_collate([sample]) for sample in first)
    predictor = (model.module if world == 2 else model).roi_heads.box_predictor.cls_score
    before = predictor.weight.detach().clone()
    events = []
    precision = "fp16" if device.type == "cuda" else "fp32"
    loss, norm, scale = update_group(model, optimizer, scaler, batches, config, device, precision,
                                    lambda event, **kw: events.append(dict(event=event, **kw)))
    if torch.equal(before, predictor.weight):
        raise RuntimeError("Smoke update did not reach the classifier")
    result.update(precision=precision, batches=[len(item[1]) for item in batches],
                  input_resize=[config["min_size"], config["max_size"]], loss_sum=loss,
                  gradient_norm=norm, scaler=scale, events=events, weights_verified=weights is not None)
    if world == 2:
        checksum = hashlib.sha256()
        for parameter in model.parameters():
            checksum.update(parameter.detach().cpu().numpy().tobytes())
        digests = [None] * world
        dist.all_gather_object(digests, checksum.hexdigest())
        if len(set(digests)) != 1:
            raise RuntimeError("DDP smoke ranks disagree after the optimizer step")
        result["ddp_parameters_sha256"] = digests[0]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p04", type=Path, required=True)
    parser.add_argument("--patch", type=Path)
    parser.add_argument("--mot20", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--local-images", action="store_true", help="Read P04 JPEGs from the project tree")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--v6-source", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--train-output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--session-updates", type=int)
    args = parser.parse_args()
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if args.train_output and (world != 2 or args.weights is None or args.verify_only):
        parser.error("--train-output requires torchrun with two GPUs and --weights")
    if not args.patch and not args.local_images:
        parser.error("Kaggle inputs require --patch")
    if world not in (1, 2):
        parser.error("Expected one local process or two Kaggle ranks")
    if world == 2 and (not torch.cuda.is_available() or not dist.is_nccl_available()):
        raise RuntimeError("Two-rank Kaggle smoke requires two GPUs and NCCL")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world == 2:
        dist.init_process_group("nccl", timeout=timedelta(hours=2))
    try:
        if (ROOT / MANIFEST).is_file():
            source = verify_source(v6_source=args.v6_source)
        elif world == 2 or args.v6_source:
            raise ValueError("Verify a packaged source release before using this mode")
        else:
            source = {"version": "working_tree"}
        if args.patch:
            if rank == 0:
                inputs = Inputs.kaggle(args.p04, args.patch, args.mot20, args.scratch)
            if world == 2:
                dist.barrier()
            if rank:
                images = ImageRoots({(kind, split): args.p04 / "images" / kind / split
                                     for kind in ("bdd100k", "visdrone2019") for split in ("train", "val")})
                inputs = Inputs(args.scratch / "p04", images, args.scratch / "mot20", args.mot20)
        else:
            inputs = Inputs(args.p04, ImageRoots.local(), args.mot20, args.mot20)
        if args.local_images:
            inputs = Inputs(inputs.p04_processed, ImageRoots.local(), inputs.mot20_processed, inputs.mot20_images)
        if args.train_output:
            run(inputs, args.train_output, device, source_identity=source, weights=args.weights,
                resume=args.resume, session_updates=args.session_updates)
        else:
            result = smoke(inputs, device, rank=rank, world=world, weights=args.weights, verify_only=args.verify_only)
            result["source"] = source
            if rank == 0:
                print(json.dumps(result, indent=2), flush=True)
                if args.report:
                    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    finally:
        if world == 2:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
