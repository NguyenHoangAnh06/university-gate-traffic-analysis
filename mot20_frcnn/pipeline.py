"""Combined Faster R-CNN updates, checkpoints and separate validation."""

from itertools import islice
import math
from pathlib import Path
import time

import torch
import torch.distributed as dist
import torchvision
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from detection_data.dataset import detection_collate
from kaggle_baselines.amp_recovery import train_update_group
from kaggle_baselines.models import configure_weights, load_config
from kaggle_baselines.runtime import load, restore_rng, rng_state, save, seed_everything, write_json
from kaggle_baselines.train import EpochOrder, validate
from p05.pipeline import optimizer_and_schedule
from mot20_frcnn.data import datasets
from mot20_frcnn.loss import MODEL, PEDESTRIAN_LABEL, make_model, training_loss

WORLD_SIZE = 2
BATCH_PER_RANK = 4
ACCUMULATION = 2
PRECISION = "fp16"
WEIGHT_SHA256 = "258fb6c638b15964ddcdd1ae0748c5eef1be9e732750120cc857feed3faac384"


def rank_batches(dataset, config, epoch, cursor, rank, world):
    per_rank_update = BATCH_PER_RANK * ACCUMULATION
    effective = per_rank_update * world
    remaining = len(dataset) - cursor
    if not 0 <= cursor <= len(dataset) or (remaining and cursor % effective):
        raise ValueError("Resume cursor must be on an optimizer group boundary")
    tail = remaining % effective
    if tail and math.ceil(math.ceil(tail / world) / BATCH_PER_RANK) != math.ceil((tail // world) / BATCH_PER_RANK):
        raise ValueError("Dataset tail would give different microbatch counts across DDP ranks")
    order = EpochOrder(dataset, config["seed"], epoch, cursor)
    sampler = list(islice(iter(order), rank, None, world))
    return DataLoader(dataset, batch_size=BATCH_PER_RANK, sampler=sampler, collate_fn=detection_collate,
                      num_workers=config["workers"], pin_memory=True,
                      generator=torch.Generator().manual_seed(config["seed"] + epoch + 1))


def update_group(model, optimizer, scaler, batches, config, device, precision, log, *, loss_fn=training_loss):
    if not isinstance(model, DistributedDataParallel):
        return train_update_group(model, optimizer, scaler, batches,
                                  lambda batch: loss_fn(model, batch, config, device), device, precision, log)
    world = dist.get_world_size()
    local = sum(len(batch[1]) for batch in batches)
    facts = torch.tensor([len(batches), local, scaler.get_scale()], dtype=torch.float32, device=device)
    peers = [torch.empty_like(facts) for _ in range(world)]
    dist.all_gather(peers, facts)
    values = [peer.tolist() for peer in peers]
    if any(count != len(batches) or size <= 0 or scale != values[0][2] for count, size, scale in values):
        raise ValueError("DDP accumulation or GradScaler state differs between ranks")
    total = sum(peer[1] for peer in values)
    weight = local * world / total

    def synchronized_loss(batch):
        loss = loss_fn(model, batch, config, device)
        # V2 tests forward finiteness before backward. Every rank must make the same decision.
        finite = torch.isfinite(loss.detach()).to(torch.int32)
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        return torch.where(finite.bool(), loss * weight, float("nan"))

    summed, norm, scale = train_update_group(model, optimizer, scaler, batches, synchronized_loss,
                                             device, precision, log)
    combined = torch.tensor(summed / weight, device=device, dtype=torch.float64)
    dist.all_reduce(combined)
    return float(combined), norm, scale


class PedestrianPredictions:
    def __init__(self, model):
        self.model = model

    def eval(self):
        self.model.eval()

    def __call__(self, images):
        results = self.model(images)
        return [{key: tensor[result["labels"] == PEDESTRIAN_LABEL] for key, tensor in result.items()}
                for result in results]


def validate_sources(model, p04_val, mot20_val, config, device, directory, expired):
    margin = config.get("metric_reserve_seconds", 0)
    p04 = validate(model, MODEL, p04_val, config, device, directory / "p04", expired,
                   finalize_margin=margin)
    if p04 is None:
        return None
    mot_results = validate(PedestrianPredictions(model), MODEL, {"mot20": mot20_val}, config,
                           device, directory / "pedestrian", expired, finalize_margin=margin)
    if mot_results is None:
        return None
    mot = mot_results["mot20"]
    return dict(p04=p04, mean_mAP50_95=sum(row["mAP50_95"] for row in p04.values()) / len(p04),
                mot20=dict(AP50_95=mot["AP_by_class"]["pedestrian"], AP50=mot["mAP50"], AP75=mot["AP75"],
                           **{key: mot[key] for key in ("precision", "recall", "TP", "FP", "FN", "images",
                                                        "AP_small", "AP_medium", "AP_large")}))


def run(inputs, output, device, *, source_identity, weights, resume=False, session_updates=None):
    """Run from a torchrun worker after mount and weight preflight; no notebook side effects."""
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != WORLD_SIZE or device.type != "cuda" or dist.get_backend() != "nccl":
        raise ValueError("The production profile uses two CUDA ranks with NCCL")
    if session_updates is not None and session_updates < 1:
        raise ValueError("Session update limit must be positive")
    weights_sha256 = configure_weights(MODEL, weights)["sha256"]
    if weights_sha256 != WEIGHT_SHA256:
        raise ValueError("Unexpected Faster R-CNN COCO weight")
    config = load_config(MODEL)
    train, p04_val, mot20_val, stats, data_identity = datasets(inputs, config)
    effective = world * BATCH_PER_RANK * ACCUMULATION
    total = math.ceil(len(train) / effective) * config["epochs"]
    signature = dict(source={key: source_identity[key] for key in ("version", "manifest_sha256")},
                     data=data_identity, weights_sha256=weights_sha256,
                     config=config, precision=PRECISION, world=world, local_batch=BATCH_PER_RANK,
                     accumulation=ACCUMULATION, torch=torch.__version__, torchvision=torchvision.__version__,
                     cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device))
    output = Path(output)
    latest = output / "latest.pt"
    if resume:
        state = load(latest)
        if state["signature"] != signature:
            raise ValueError("Checkpoint source, weights, runtime, configuration or datasets differ")
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose a new output directory for the combined run")

    seed_everything(config["seed"], device)
    # Use verified offline weights to reconstruct the original frozen backbone and trainable parameters.
    module = make_model(config, pretrained=True).to(device)
    model = DistributedDataParallel(module, device_ids=[device.index])
    optimizer, schedule = optimizer_and_schedule(model, config, total)
    scaler = torch.amp.GradScaler("cuda", enabled=True, init_scale=1024)
    progress = dict(epoch=0, cursor=0, updates=0, best=None, history=[])
    if resume:
        module.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        progress = state["progress"]
        restore_rng(state["rng"][rank], device)
        del state

    def checkpoint(improved=False):
        states = [None] * world
        dist.all_gather_object(states, rng_state(device))
        if rank == 0:
            payload = dict(signature=signature, model=module.state_dict(), optimizer=optimizer.state_dict(),
                           scheduler=schedule.state_dict(), scaler=scaler.state_dict(), rng=states, progress=progress)
            if improved:
                save(output / "best.pt", payload)
            save(latest, payload)
            write_json(output / "training_report.json", dict(progress=progress, stats=stats, planned_updates=total))
        dist.barrier()

    def log(kind, **fields):
        if rank == 0:
            print(dict(event=kind, update=progress["updates"], **fields), flush=True)

    limit = math.inf if session_updates is None else progress["updates"] + session_updates
    while progress["epoch"] < config["epochs"] and progress["updates"] < limit:
        epoch, cursor = progress["epoch"], progress["cursor"]
        if cursor == 0:
            seed_everything(config["seed"] + epoch + 1 + rank, device)
        model.train()
        loader = iter(rank_batches(train, config, epoch, cursor, rank, world))
        while (batches := tuple(islice(loader, ACCUMULATION))) and progress["updates"] < limit:
            started = time.monotonic()
            loss, norm, scale = update_group(model, optimizer, scaler, batches, config, device, PRECISION, log)
            schedule.step()
            progress["cursor"] = min(progress["cursor"] + effective, len(train))
            progress["updates"] += 1
            if progress["updates"] % config["log_every_updates"] == 0:
                log("update", loss_sum=loss, gradient_norm=norm, scale=scale, seconds=time.monotonic() - started)
            if progress["updates"] % config["checkpoint_every_updates"] == 0:
                checkpoint()
        if progress["cursor"] != len(train):
            break
        checkpoint()
        improved = False
        if rank == 0:
            metrics = validate_sources(module, p04_val, mot20_val, config, device,
                                       output / "validation" / str(epoch), lambda margin=0: False)
            score = metrics["mean_mAP50_95"]
            improved = progress["best"] is None or score > progress["best"]
            if improved:
                progress["best"] = score
            progress["history"].append(metrics)
        progress.update(epoch=epoch + 1, cursor=0)
        checkpoint(improved)
    checkpoint()
    return progress
