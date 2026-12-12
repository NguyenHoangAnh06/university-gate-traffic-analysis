"""Run any approved Ignore experiment with the same data and optimizer schedule."""

import argparse
import json
import math
import random
import shutil
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from detection_data.dataset import DetectionDataset, detection_collate
from detection_data.sources import OUTPUT, sha256
from p05.evaluation import evaluate, image_record
from p05.model import initialization_hash, make_model
from p05.numerics import ForwardTrace, describe_state, tensor_norm
from p05.storage import configure_project_storage

CONFIG_PATH = Path(__file__).with_name("config.json")
RELEASE = "e32be0bef66e8561af6a94856fa234db33669683bda9044bbba065a040b83b0c"
EXPERIMENTS = ("IG01", "IG02", "IG03")


def check_storage(config):
    for key, path in (("minimum_free_c_gib", Path("C:/")), ("minimum_free_d_gib", Path(config["storage"]))):
        minimum = config.get(key, 0)
        if minimum:
            free = shutil.disk_usage(path).free / 1024**3
            if free < minimum:
                raise OSError(f"Storage safety stop: {path} has {free:.2f} GiB, below {minimum:g} GiB")


def read_config():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config["cache"] = str(Path(config["storage"]) / "cache")
    return config


def verify_release():
    path = OUTPUT / "build_manifest.json"
    if sha256(path) != RELEASE:
        raise ValueError("P05 requires the locked and approved detection manifest")
    entries = json.loads(path.read_text(encoding="utf-8"))["sha256"]
    for name in ("class_mapping.json", "visdrone2019/manifests/train.jsonl",
                 "visdrone2019/manifests/val.jsonl", "visdrone2019/annotations/train.jsonl.gz",
                 "visdrone2019/annotations/val.jsonl.gz"):
        if sha256(OUTPUT / name) != entries[name]:
            raise ValueError(f"Locked artifact differs: {name}")
    return RELEASE


def ignore_boxes(metadata):
    return torch.tensor([row["bbox_xyxy"] for row in metadata["annotations"]["ignore_regions"]],
                        dtype=torch.float32).reshape(-1, 4)


def prepared_batch(batch, device, *, flip_probability=0.0, training=False):
    images, targets, metadata = batch
    result_images, result_targets = [], []
    for image, target, meta in zip(images, targets, metadata, strict=True):
        if target is None:
            raise ValueError("P05 is restricted to train and labeled validation")
        target = dict(target, ignore_boxes=ignore_boxes(meta))
        if training and random.random() < flip_probability:
            image = image.flip(-1)
            width = image.shape[-1]
            for name in ("boxes", "ignore_boxes"):
                boxes = target[name]
                target[name] = torch.stack((width - boxes[:, 2], boxes[:, 1],
                                            width - boxes[:, 0], boxes[:, 3]), dim=1)
        result_images.append(image.to(device, non_blocking=True))
        result_targets.append({key: value.to(device, non_blocking=True) for key, value in target.items()})
    return result_images, result_targets


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def data_loader(dataset, config, seed, device, *, shuffle=False):
    return DataLoader(dataset, batch_size=config["batch_size"], shuffle=shuffle, num_workers=config["workers"],
                      collate_fn=detection_collate, generator=torch.Generator().manual_seed(seed),
                      pin_memory=device.type == "cuda")


class RemainingBatches:
    def __init__(self, batch_sampler, offset):
        self.batch_sampler = batch_sampler
        self.offset = offset

    def __iter__(self):
        return islice(self.batch_sampler, self.offset, None)

    def __len__(self):
        return len(self.batch_sampler) - self.offset


def remaining_loader(loader, offset):
    return DataLoader(loader.dataset, batch_sampler=RemainingBatches(loader.batch_sampler, offset),
                      num_workers=loader.num_workers, pin_memory=loader.pin_memory,
                      collate_fn=loader.collate_fn, generator=loader.generator)


def optimizer_and_schedule(model, config, updates):
    optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad),
                                lr=config["learning_rate"], momentum=config["momentum"],
                                weight_decay=config["weight_decay"])
    warmup = min(config["warmup_updates"], max(updates - 1, 0))
    floor = config["lr_min_factor"]

    def multiplier(step):
        if warmup and step < warmup:
            return 0.01 + 0.99 * step / warmup
        fraction = min(1.0, (step - warmup) / max(1, updates - warmup - 1))
        return floor + (1 - floor) * (1 + math.cos(math.pi * fraction)) / 2

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def amp_setup(config, device):
    mode = config["amp"]
    if mode not in ("off", "fp16", "bf16"):
        raise ValueError(f"Unsupported AMP mode: {mode}")
    if device.type != "cuda":
        mode = "off"
    if mode == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU cannot use proposed bf16 AMP")
    if mode == "off" and device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    dtype = torch.bfloat16 if mode == "bf16" else torch.float16
    return mode != "off", dtype, torch.amp.GradScaler(device.type, enabled=mode == "fp16")


class RunLog:
    def __init__(self, directory, identity, *, offline=False, resume=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "events.jsonl"
        if self.path.exists() and not resume:
            raise FileExistsError(f"Run already exists at {self.directory}")
        self.remote = None
        if offline:
            import wandb

            offline_root = self.directory / "wandb-local"
            offline_root.mkdir(exist_ok=True)
            self.remote = wandb.init(project="visdrone-ignore-p05", name=self.directory.name,
                                     config=identity, mode="offline", dir=str(offline_root))
        self.log("resume" if resume else "initialization", **identity)

    def log(self, event, **values):
        record = dict(event=event, **values)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        if self.remote is not None and event not in ("initialization", "resume"):
            self.remote.log(values)

    def close(self):
        if self.remote is not None:
            self.remote.finish()


def train_epoch(model, loader, optimizer, scheduler, config, device, amp, log, epoch, updates, *,
                cursor=None, on_update=None, trace=None, stop_after=None, progress=None):
    model.train()
    enabled, dtype, scaler = amp
    optimizer.zero_grad(set_to_none=True)
    totals = np.array(cursor["totals"] if cursor else [0] * 10, dtype=np.float64)
    offset = cursor["next_batch"] if cursor else 0
    prior_seconds = cursor["seconds"] if cursor else 0.0
    prior_peaks = cursor["peaks"] if cursor else [0, 0]
    source_images = dict(cursor.get("source_images", {})) if cursor else {}
    batch_count = len(loader) + offset
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    next_storage_check = start
    accumulation = config["accumulation"]
    for batch_index, batch in enumerate(loader, offset):
        if time.perf_counter() >= next_storage_check:
            check_storage(config)
            next_storage_check = time.perf_counter() + 15
        images, targets = prepared_batch(batch, device, flip_probability=config["horizontal_flip"], training=True)
        group_start = (batch_index // accumulation) * accumulation
        group_end = min(group_start + accumulation, batch_count)
        # DataLoader has at most one short batch, at the end of the epoch.
        group_images = (group_end - group_start) * config["batch_size"]
        if group_end == batch_count:
            group_images -= (-len(loader.dataset)) % config["batch_size"]
        tracing = trace is not None and 380 <= updates < 425
        if trace is not None:
            trace.reset(tracing)
        with torch.autocast(device.type, dtype=dtype, enabled=enabled):
            loss = model(images, targets)
            total = loss["classification"] + loss["bbox_regression"]
        if not bool(torch.isfinite(total)):
            identifiers = [meta["image"]["image_id"] for meta in batch[2]]
            log.log("nonfinite_loss", epoch=epoch, batch=batch_index + 1, updates=updates,
                    images=identifiers, losses={key: str(value.detach().item()) for key, value in loss.items()},
                    forward=trace.summary() if trace else {}, **describe_state(model, optimizer))
            raise FloatingPointError(
                f"Non-finite training loss at epoch {epoch}, batch {batch_index + 1}, after {updates} updates"
            )
        scaler.scale(total * (len(images) / group_images)).backward()
        pair = torch.stack((loss["classification"], loss["bbox_regression"])).detach().float().cpu().numpy()
        counts = model.head.anchor_counts.cpu().numpy()
        masked, pixels = model.transform.pixel_counts, sum(image.shape[-2] * image.shape[-1] for image in images)
        if masked:
            pixels = sum(count for _, count in masked)
        masked_count = sum(int(value) for value, _ in masked)
        totals += (*(pair * len(images)), *counts, masked_count, pixels, model.match_offload_images, len(images))
        if progress is not None:
            progress["classification_sum"] += float(pair[0]) * len(images)
            progress["regression_sum"] += float(pair[1]) * len(images)
            progress["images"] += len(images)
            for meta in batch[2]:
                source = meta["image"]["dataset"]
                source_images[source] = source_images.get(source, 0) + 1
        if batch_index + 1 == group_end:
            scaler.unscale_(optimizer)
            parameters = [p for p in model.parameters() if p.grad is not None]
            gradient_norm = tensor_norm([p.grad for p in parameters]).item()
            if not math.isfinite(gradient_norm):
                log.log("nonfinite_gradient", epoch=epoch, batch=batch_index + 1, updates=updates,
                        images=[meta["image"]["image_id"] for meta in batch[2]],
                        forward=trace.summary() if trace else {}, **describe_state(model, optimizer))
                raise FloatingPointError(f"Non-finite accumulated gradient before update {updates + 1}")
            if config.get("gradient_clip_norm") is not None:
                torch.nn.utils.clip_grad_norm_(parameters, config["gradient_clip_norm"], error_if_nonfinite=True)
            previous_scale = scaler.get_scale()
            lr = optimizer.param_groups[0]["lr"]
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < previous_scale:
                raise FloatingPointError("AMP skipped an update; review the shared configuration before comparing runs")
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
            if tracing:
                log.log("numerics", epoch=epoch, batch=batch_index + 1, updates=updates, gradient_norm=gradient_norm,
                        forward=trace.summary(), **describe_state(model, optimizer))
            if updates % config["log_every_updates"] == 0:
                if progress is None:
                    log.log("update", epoch=epoch, updates=updates, learning_rate=lr,
                            classification_loss=float(pair[0]), regression_loss=float(pair[1]),
                            total_loss=float(pair.sum()), gradient_norm=gradient_norm)
                else:
                    classification = progress["classification_sum"] / progress["images"]
                    regression = progress["regression_sum"] / progress["images"]
                    log.log("update", epoch=epoch, updates=updates, learning_rate=lr, batch=batch_index + 1,
                            epoch_batches=batch_count, interval_images=progress["images"],
                            classification_loss=classification, regression_loss=regression,
                            total_loss=classification + regression, gradient_norm=gradient_norm,
                            source_images=dict(source_images), removed_background_anchors=int(totals[5]))
                    progress.update(classification_sum=0.0, regression_sum=0.0, images=0)
            if on_update is not None and updates % config["checkpoint_every_updates"] == 0:
                peaks = [torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)] if device.type == "cuda" else [0, 0]
                position = {"epoch": epoch, "next_batch": batch_index + 1, "totals": totals.tolist(),
                            "seconds": prior_seconds + time.perf_counter() - start,
                            "peaks": [max(a, b) for a, b in zip(prior_peaks, peaks)]}
                if progress is not None:
                    position["source_images"] = dict(source_images)
                on_update(updates, position)
            if updates == stop_after:
                log.log("probe_pass", epoch=epoch, updates=updates,
                        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
                return updates, None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = prior_seconds + time.perf_counter() - start
    stats = dict(classification_loss=totals[0] / totals[-1], regression_loss=totals[1] / totals[-1],
                 total_loss=totals[:2].sum() / totals[-1], positive_anchors=int(totals[2]),
                 background_anchors=int(totals[3]), matcher_ignore_anchors=int(totals[4]),
                 removed_background_anchors=int(totals[5]),
                 removed_background_ratio=totals[5] / max(totals[3], 1),
                 masked_pixels=int(totals[6]), masked_pixel_ratio=totals[6] / max(totals[7], 1),
                 cpu_match_images=int(totals[8]),
                 seconds=elapsed, learning_rate=optimizer.param_groups[0]["lr"],
                 peak_cuda_allocated_bytes=max(prior_peaks[0], torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
                 peak_cuda_reserved_bytes=max(prior_peaks[1], torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None)
    if progress is not None:
        stats["source_images"] = source_images
    log.log("train_epoch", epoch=epoch, updates=updates, **stats)
    return updates, stats


@torch.inference_mode()
def validation(model, loader, config, device, *, report_ignore_subsets=True):
    model.eval()
    records = {}
    next_storage_check = time.perf_counter()
    for batch in loader:
        if time.perf_counter() >= next_storage_check:
            check_storage(config)
            next_storage_check = time.perf_counter() + 15
        images, _ = prepared_batch(batch, device)
        predictions = model(images)
        for prediction, target, meta in zip(predictions, batch[1], batch[2], strict=True):
            image_id = int(target["image_id"])
            if image_id in records:
                raise ValueError(f"Duplicate Validation image ID {image_id}")
            records[image_id] = image_record({key: value.cpu() for key, value in prediction.items()},
                                             target["boxes"], target["labels"], ignore_boxes(meta),
                                             config["max_detections"])
    return evaluate(records, config["operating_score"], report_ignore_subsets=report_ignore_subsets)


def save_checkpoint(path, model, optimizer, scheduler, scaler, identity, epoch, updates, best, *,
                    cursor=None, progress=None):
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        scaler=scaler.state_dict(), identity=identity, epoch=epoch, updates=updates, best=best, cursor=cursor,
                        **({"progress": dict(progress), "numpy_rng": numpy_rng_state()} if progress is not None else {}),
                        random_state=random.getstate(), torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else []), temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def numpy_rng_state():
    kind, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return kind, keys.tolist(), position, has_gauss, cached_gaussian


def load_checkpoint(path, model, optimizer, scheduler, scaler, identity, *, include_cursor=False, progress=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["identity"] != identity:
        raise ValueError("Checkpoint does not match the experiment, configuration or data lock")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    scaler.load_state_dict(saved["scaler"])
    random.setstate(saved["random_state"])
    torch.set_rng_state(saved["torch_rng"])
    if saved["cuda_rng"] and next(model.parameters()).is_cuda:
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
    if progress is not None:
        progress.update(saved["progress"])
        kind, keys, position, has_gauss, cached_gaussian = saved["numpy_rng"]
        np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gaussian))
    position = (saved["epoch"], saved["updates"], saved["best"])
    return (*position, saved.get("cursor")) if include_cursor else position


def run(experiment, seed, config, *, resume=False, offline=False, probe=None):
    configure_project_storage(config["storage"])
    manifest_hash = verify_release()
    if not torch.cuda.is_available():
        raise RuntimeError("Proposed training configuration requires CUDA")
    check_storage(config)
    device = torch.device("cuda")
    seed_everything(seed)
    train = DetectionDataset("visdrone2019", "train", "retinanet_resnet50_fpn")
    val = DetectionDataset("visdrone2019", "val", "retinanet_resnet50_fpn")
    if (len(train), len(val)) != (6458, 548):
        raise ValueError("Unexpected P05 split sizes")
    model = make_model(config, experiment)
    identity = dict(experiment=experiment, seed=seed, manifest_sha256=manifest_hash,
                    initialization_sha256=initialization_hash(model), config=config)
    model.to(device)
    steps_per_epoch = math.ceil(len(train) / (config["batch_size"] * config["accumulation"]))
    optimizer, scheduler = optimizer_and_schedule(model, config, steps_per_epoch * config["epochs"])
    amp = amp_setup(config, device)
    directory = Path(config["storage"]) / "runs" / f"{experiment}-seed{seed}"
    if probe:
        directory = Path(config["storage"]) / "probes" / probe
    latest, best_file = directory / "latest.pt", directory / "best.pt"
    recovery = directory / "recovery.pt"
    epoch, updates, best = 0, 0, -1.0
    cursor = None
    log = RunLog(directory, identity, offline=offline, resume=resume)
    trace = ForwardTrace(model) if probe else None
    try:
        if resume:
            choices = [path for path in (latest, recovery) if path.is_file()]
            if not choices:
                raise FileNotFoundError("No latest or recovery checkpoint")
            last = max(choices, key=lambda path: path.stat().st_mtime_ns)
            epoch, updates, best, cursor = load_checkpoint(last, model, optimizer, scheduler, amp[2], identity,
                                                           include_cursor=True)
            log.log("restored_checkpoint", path=str(last), epoch=epoch, updates=updates)

        def save_recovery(step, position):
            check_storage(config)
            state = describe_state(model, optimizer)
            if any(tensors["nonfinite"] for tensors in state.values()):
                log.log("nonfinite_state", updates=step, **state)
                raise FloatingPointError(f"Non-finite state at checkpoint update {step}")
            save_checkpoint(recovery, model, optimizer, scheduler, amp[2], identity, position["epoch"] - 1,
                            step, best, cursor=position)
            log.log("checkpoint", kind="recovery", epoch=position["epoch"], updates=step, path=str(recovery))

        validation_loader = data_loader(val, config, seed, device)
        for epoch in range(epoch + 1, config["epochs"] + 1):
            if cursor is None:
                seed_everything(seed + epoch)
            elif cursor["epoch"] != epoch:
                raise ValueError("Recovery checkpoint epoch does not match the training cursor")
            loader = data_loader(train, config, seed + epoch, device, shuffle=True)
            if cursor:
                loader = remaining_loader(loader, cursor["next_batch"])
            updates, stats = train_epoch(model, loader, optimizer, scheduler, config, device, amp, log, epoch, updates,
                                         cursor=cursor, on_update=None if probe else save_recovery,
                                         trace=trace, stop_after=425 if probe else None)
            cursor = None
            if stats is None:
                return
            metrics = validation(model, validation_loader, config, device)
            if metrics["all"]["images"] != len(val) or updates != epoch * steps_per_epoch:
                raise RuntimeError("Incomplete Validation or optimizer-update budget")
            score = metrics["all"]["mAP50_95"]
            log.log("validation", epoch=epoch, updates=updates, metrics=metrics)
            check_storage(config)
            improved = score is not None and score > best
            if improved:
                best = score
                save_checkpoint(best_file, model, optimizer, scheduler, amp[2], identity, epoch, updates, best)
                log.log("checkpoint", epoch=epoch, updates=updates, path=str(best_file), kind="best")
            if epoch % config["checkpoint_every_epochs"] == 0 or epoch == config["epochs"]:
                save_checkpoint(latest, model, optimizer, scheduler, amp[2], identity, epoch, updates, best)
                log.log("checkpoint", epoch=epoch, updates=updates, path=str(latest), kind="latest")
        log.log("completed", epoch=config["epochs"], updates=updates)
    except (OSError, torch.OutOfMemoryError, FloatingPointError) as error:
        log.log("stopped", epoch=epoch, last_completed_epoch_updates=updates, reason=str(error))
        raise
    finally:
        if trace:
            trace.close()
        log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wandb-offline", action="store_true")
    parser.add_argument("--probe", choices=("bf16", "fp32", "lr", "clip"))
    parser.add_argument("--approved", action="store_true", help="Start formal training after configuration approval")
    args = parser.parse_args()
    config = read_config()
    if not args.approved:
        parser.error("Formal training requires approval of the training configuration")
    if args.seed not in config["seeds"]:
        parser.error(f"Use a seed from the common configuration: {config['seeds']}")
    if args.probe:
        if args.experiment != "IG01" or args.resume:
            parser.error("Numerical probes start from scratch and only use IG01")
        if args.probe == "fp32":
            config["amp"] = "off"
        elif args.probe == "lr":
            config["learning_rate"] = 0.0005
        elif args.probe == "clip":
            config["gradient_clip_norm"] = 1.0
    run(args.experiment, args.seed, config, resume=args.resume, offline=args.wandb_offline, probe=args.probe)


if __name__ == "__main__":
    main()
