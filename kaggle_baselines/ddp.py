"""Run FCOS or Faster R-CNN on two CUDA ranks using the combined P04 release."""

import argparse
from datetime import timedelta
from itertools import islice
import math
import os
from pathlib import Path
import shutil
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from detection_data.dataset import detection_collate
from kaggle_baselines.amp_recovery import NonfiniteGroup, train_update_group
from kaggle_baselines.models import configure_weights, load_config, make_model
from kaggle_baselines.package_dataset import dataset_root
from kaggle_baselines.runtime import identity, load, restore_rng, rng_state, save, seed_everything, write_json
from kaggle_baselines.train import EpochOrder, datasets, training_loss, validate
from p05.pipeline import optimizer_and_schedule


WORLD_SIZE = 2
BATCH_PER_GPU = 4
ACCUMULATION = 2
EFFECTIVE_BATCH = WORLD_SIZE * BATCH_PER_GPU * ACCUMULATION


def rank_loader(dataset, config, epoch, cursor, rank):
    order = EpochOrder(dataset, config["seed"], epoch, cursor)
    sampler = list(islice(iter(order), rank, None, WORLD_SIZE))
    return DataLoader(dataset, batch_size=BATCH_PER_GPU, sampler=sampler, collate_fn=detection_collate,
                      num_workers=config["workers"], pin_memory=True,
                      generator=torch.Generator().manual_seed(config["seed"] + epoch + 1))


def update_group(model, name, optimizer, scaler, batches, config, device, precision, log):
    local_size = sum(len(batch[1]) for batch in batches)
    facts = torch.tensor([len(batches), local_size, scaler.get_scale()], device=device, dtype=torch.float64)
    peers = [torch.empty_like(facts) for _ in range(WORLD_SIZE)]
    dist.all_gather(peers, facts)
    values = [peer.tolist() for peer in peers]
    if any(count != len(batches) or size <= 0 or scale != values[0][2] for count, size, scale in values):
        raise ValueError("DDP microbatch counts or scaler state differ across ranks")
    size = int(sum(item[1] for item in values))
    weight = local_size * WORLD_SIZE / size

    def loss_for(batch):
        loss = training_loss(model, name, batch, config, device)
        finite = torch.isfinite(loss.detach()).to(torch.int32)
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        return torch.where(finite.bool(), loss * weight, float("nan"))

    summed, norm, scale = train_update_group(model, optimizer, scaler, batches, loss_for, device, precision, log)
    combined = torch.tensor(summed / weight, device=device, dtype=torch.float64)
    dist.all_reduce(combined)
    return float(combined) / size, norm, scale, size


def run(args, device, rank):
    started = time.monotonic()
    deadline = started + args.session_minutes * 60
    config = dict(load_config(args.model), include_riders=True, batch_size=BATCH_PER_GPU,
                  accumulation=ACCUMULATION, world_size=WORLD_SIZE, effective_batch=EFFECTIVE_BATCH)
    train, val, stats = datasets(args.model, config, args.data, dataset_root(args.data))
    weight = configure_weights(args.model, args.weights)
    signature = dict(identity(args.model, config, args.precision, device), weights_sha256=weight["sha256"])
    total = math.ceil(len(train) / EFFECTIVE_BATCH) * config["epochs"]
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pt"
    state = load(args.resume) if args.resume else None
    if state is not None and state["identity"] != signature:
        raise ValueError("Resume requires the same source, configuration, GPU, precision and weights")
    if latest.exists() and (args.resume is None or args.resume.resolve() != latest.resolve()):
        raise FileExistsError("Choose an empty output folder or resume its own latest.pt")

    seed_everything(config["seed"], device)
    module = make_model(args.model, config, pretrained=True).to(device)
    model = DistributedDataParallel(module, device_ids=[device.index], find_unused_parameters=True)
    optimizer, scheduler = optimizer_and_schedule(model, config, total)
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16", init_scale=1024)
    progress = dict(epoch=0, cursor=0, updates=0, best=None, history=[], loss_sum=0.)
    if state is not None:
        progress = state["progress"]
        module.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"][rank], device)
        if rank == 0 and args.resume.parent.resolve() != output.resolve():
            if progress["best"] is not None:
                shutil.copyfile(args.resume.parent / "best.pt", output / "best.pt")
            cache = args.resume.parent / "validation_pending"
            if cache.is_dir():
                shutil.copytree(cache, output / cache.name, dirs_exist_ok=True)
        del state

    def report(status):
        write_json(output / "training_report.json", dict(status=status, **progress, stats=stats,
                   config=config, precision=args.precision, planned_updates=total))

    def checkpoint(*, improved=False):
        states = [None] * WORLD_SIZE
        dist.all_gather_object(states, rng_state(device))
        if rank == 0:
            payload = dict(identity=signature, progress=progress, model=module.state_dict(),
                           optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                           scaler=scaler.state_dict(), rng=states)
            if improved:
                save(output / "best.pt", payload)
            save(latest, payload)
            report("running")
        dist.barrier()

    def log(event, **fields):
        if rank == 0:
            print(dict(event=event, epoch=progress["epoch"] + 1, updates=progress["updates"], **fields),
                  flush=True)

    start_updates = progress["updates"]

    def expired(margin=0):
        return time.monotonic() + margin >= deadline

    def stop():
        limit = args.session_updates is not None and progress["updates"] - start_updates >= args.session_updates
        flag = torch.tensor(int(rank == 0 and (expired(15) or limit)), device=device)
        dist.broadcast(flag, src=0)
        return bool(flag.item())

    while progress["epoch"] < config["epochs"] and not stop():
        epoch, cursor = progress["epoch"], progress["cursor"]
        if not 0 <= cursor <= len(train) or (cursor < len(train) and cursor % EFFECTIVE_BATCH):
            raise ValueError("Invalid optimizer boundary in checkpoint")
        if cursor == 0:
            seed_everything(config["seed"] + epoch + 1 + rank, device)
        model.train()
        loader = iter(rank_loader(train, config, epoch, cursor, rank))
        while progress["cursor"] < len(train) and not stop():
            batches = tuple(islice(loader, ACCUMULATION))
            try:
                loss, norm, scale, size = update_group(model, args.model, optimizer, scaler, batches,
                                                       config, device, args.precision, log)
            except NonfiniteGroup:
                checkpoint()
                if rank == 0:
                    report("stopped")
                raise
            scheduler.step()
            progress["cursor"] += size
            progress["updates"] += 1
            progress["loss_sum"] += loss * size
            if args.smoke:
                peaks = [None] * WORLD_SIZE
                dist.all_gather_object(peaks, torch.cuda.max_memory_allocated(device) / 2**30)
                if rank == 0:
                    if size != EFFECTIVE_BATCH:
                        raise ValueError(f"Smoke expected {EFFECTIVE_BATCH} images, received {size}")
                    write_json(output / "cuda_smoke.json", dict(status="PASS", model=args.model,
                               precision=args.precision, images=size, batch_per_gpu=BATCH_PER_GPU,
                               accumulation=ACCUMULATION, world_size=WORLD_SIZE, loss=loss,
                               gradient_norm=norm, peak_allocated_gib_by_rank=peaks))
                return
            if progress["updates"] % config["log_every_updates"] == 0:
                log("update", cursor=progress["cursor"], loss=loss, gradient_norm=norm, scale=scale)
            if progress["updates"] % config["checkpoint_every_updates"] == 0:
                checkpoint()
        del loader
        if progress["cursor"] != len(train) or stop():
            break

        checkpoint()
        payload = [None]
        pending = output / "validation_pending" / str(epoch)
        if rank == 0:
            payload[0] = validate(module, args.model, val, config, device, pending, expired,
                                  finalize_margin=config["metric_reserve_seconds"])
        dist.broadcast_object_list(payload, src=0)
        results = payload[0]
        if results is None:
            break
        score = sum(row["mAP50_95"] for row in results.values()) / len(results)
        improved = progress["best"] is None or score > progress["best"]
        if improved:
            progress["best"] = score
        progress["history"].append(dict(epoch=epoch + 1, mean_mAP50_95=score, sources=results,
                                        train_loss=progress["loss_sum"] / len(train)))
        progress.update(epoch=epoch + 1, cursor=0, loss_sum=0.)
        checkpoint(improved=improved)
        if rank == 0:
            shutil.rmtree(pending)

    checkpoint()
    if rank == 0:
        report("complete" if progress["epoch"] == config["epochs"] else "paused")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("fcos_resnet50_fpn", "fasterrcnn_resnet50_fpn"), required=True)
    for name in ("data", "weights", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--session-minutes", type=float, default=330)
    parser.add_argument("--session-updates", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if (int(os.environ.get("WORLD_SIZE", "1")) != WORLD_SIZE or torch.cuda.device_count() != WORLD_SIZE
            or not dist.is_nccl_available()):
        parser.error("Launch with torchrun --nproc_per_node=2 on two GPUs with NCCL")
    if args.session_minutes <= 0 or (args.session_updates is not None and args.session_updates < 1):
        parser.error("Session limits must be positive")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(hours=6))
    try:
        run(args, device, rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
