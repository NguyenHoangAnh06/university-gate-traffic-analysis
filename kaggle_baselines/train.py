"""Train or resume one Kaggle baseline on a single GPU."""
import csv
import gc
from itertools import islice
import json
import math
from pathlib import Path
import shutil
import time
import uuid

import torch
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader

from detection_data.dataset import PROFILES, detection_collate
from kaggle_baselines.amp_recovery import MAX_OVERFLOW_RETRIES, NonfiniteGroup, train_update_group
from kaggle_baselines.data import GROUPS, reader
from kaggle_baselines.models import PROTOCOL, make_model, prepare_batch
from kaggle_baselines.runtime import (
    atomic, identity, load, restore_rng, rng_state, save, seed_everything, write_json,
)
from kaggle_baselines.windows import WindowDataset, normalize, predict
from p05.evaluation import evaluate, image_record
from p05.pipeline import optimizer_and_schedule

SOURCES = ("bdd100k", "visdrone2019")


class EpochOrder:
    def __init__(self, dataset, seed, epoch, offset):
        self.dataset, self.seed, self.epoch, self.offset = dataset, seed, epoch, offset

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch + 1)
        if hasattr(self.dataset, "order"):
            order = self.dataset.order(generator)
        else:
            # RetinaNet's DataLoader consumes its worker base seed before RandomSampler.
            torch.empty((), dtype=torch.int64).random_(generator=generator)
            order = iter(torch.randperm(len(self.dataset), generator=generator).tolist())
        return islice(order, self.offset, None)

    def __len__(self):
        return len(self.dataset) - self.offset


def datasets(name, config, root, images):
    include_riders = config.get("include_riders", False)
    parts = {source: reader(source, "train", name, root, images, include_riders=include_riders)
             for source in SOURCES}
    stats = {source: dict(source_images=len(dataset)) for source, dataset in parts.items()}
    train = ConcatDataset(list(parts.values()))
    if name == "sliding_window":
        train = WindowDataset(parts, config["seed"], include_image_id=True)
        stats = train.stats
    val = {source: reader(source, "val", name, root, images, include_riders=include_riders)
           for source in SOURCES}
    for source in SOURCES:
        if len(parts[source]) != GROUPS[source, "train"] or len(val[source]) != GROUPS[source, "val"]:
            raise ValueError(f"Unexpected train/val membership for {source}")
    return train, val, stats


def training_loss(model, name, batch, config, device):
    if name == "sliding_window":
        patches, labels = batch[:2]
        patches = patches.to(device, non_blocking=True)
        flipped = torch.rand((len(labels), 1, 1, 1)) < config["horizontal_flip"]
        patches = torch.where(flipped.to(device), patches.flip(-1), patches)
        return F.cross_entropy(model(normalize(patches)), labels.to(device, non_blocking=True))

    images, targets = prepare_batch(batch, device, flip_probability=config["horizontal_flip"])
    return sum(model(images, targets).values())


def validate_item(model, name, sample, config, device, timings=None):
    image, target, metadata = sample
    image = image.to(device)
    if timings is not None and device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    if name == "sliding_window":
        prediction = predict(model, image, config["window_eval_batch_size"])
    else:
        prediction = model([image])[0]
    if timings is not None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings.append(time.perf_counter() - start)
    prediction = {key: value.cpu().float() if key != "labels" else value.cpu()
                  for key, value in prediction.items()}
    profile = PROFILES[name]
    prediction["labels"] -= profile.foreground_start
    labels = target["labels"] - profile.foreground_start
    regions = [item["bbox_xyxy"] for item in metadata["annotations"]["ignore_regions"]]
    return int(target["image_id"]), image_record(prediction, target["boxes"], labels,
                                                regions, PROTOCOL["max_detections"])


@torch.inference_mode()
def validate(model, name, val, config, device, directory, expired, *, finalize_margin=0):
    """Persist contiguous chunks so the next session can finish the same epoch."""
    model.eval()
    for source, dataset in val.items():
        if expired():
            return None
        folder = directory / source
        offset = 0
        for file in sorted(folder.glob("*.pt")):
            start, end = map(int, file.stem.split("-"))
            if start != offset or not start < end <= len(dataset):
                raise ValueError(f"Invalid validation shard chain: {file}")
            offset = end
        if offset == len(dataset):
            continue
        # DataLoader's private generator keeps prefetch from changing train RNG.
        loader = DataLoader(dataset, batch_size=None, sampler=range(offset, len(dataset)),
                            num_workers=config["workers"], generator=torch.Generator().manual_seed(42))
        records = {}
        timings = []
        start = offset
        for i, sample in enumerate(loader, start=offset):
            key, record = validate_item(model, name, sample, config, device, timings)
            records[key] = record
            if len(records) == 128 or i + 1 == len(dataset) or expired():
                save(folder / f"{start:06d}-{i + 1:06d}.pt",
                     dict(records=records, inference_seconds=sum(timings)))
                records = {}
                timings = []
                start = i + 1
            if expired():
                return None

    if expired(finalize_margin):
        return None
    results = {}
    for source, dataset in val.items():
        result_path = directory / f"{source}.json"
        if result_path.is_file():
            results[source] = json.loads(result_path.read_text(encoding="utf-8"))
            continue
        if expired(finalize_margin):
            return None
        records = {}
        inference_seconds = 0.0
        for file in sorted((directory / source).glob("*.pt")):
            shard = load(file)
            records.update(shard["records"])
            inference_seconds += shard["inference_seconds"]
        if len(records) != len(dataset):
            raise ValueError(f"Validation coverage mismatch for {source}")
        metrics = evaluate(records, PROTOCOL["operating_score"], report_ignore_subsets=source == "visdrone2019")
        results[source] = dict(metrics["all"], inference_seconds=inference_seconds,
                               latency_ms=1000 * inference_seconds / len(dataset),
                               fps=len(dataset) / inference_seconds if inference_seconds else None)
        if "with_ignore" in metrics:
            results[source]["ignore_subsets"] = {key: value for key, value in metrics.items() if key != "all"}
        write_json(result_path, results[source])
    return results


def newest_checkpoint(directory):
    candidates = []
    run_ids = set()
    for priority, name in enumerate(("best.pt", "recovery.pt", "latest.pt")):
        path = Path(directory) / name
        if path.is_file():
            progress = load(path)["progress"]
            run_ids.add(progress["run_id"])
            candidates.append((progress["epoch"], progress["cursor"], progress["updates"], priority, path))
    if len(run_ids) != 1:
        raise ValueError(f"Expected checkpoint files from one run in {directory}")
    return max(candidates)[-1]


def run(name, config, root, images, directory, *, precision, resume=None, session_minutes=360,
        session_updates=None, pretrained=True, weights_sha256=None, device=torch.device("cuda:0")):
    """Session limits never change the total epoch budget or scheduler."""
    started = time.monotonic()
    device = torch.device(device)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if ((session_minutes is not None and session_minutes <= 0)
            or (session_updates is not None and session_updates < 1)):
        raise ValueError("Session limits must be positive")
    if shutil.disk_usage(directory).free < 5 * 2**30:
        raise OSError("Reserve at least 5 GiB for checkpoints and validation shards")

    def expired(margin=0):
        return session_minutes is not None and time.monotonic() + margin >= started + session_minutes * 60

    signature = identity(name, config, precision, device)
    signature["weights_sha256"] = weights_sha256
    seed = config["seed"]
    seed_everything(seed, device)
    train, val, stats = datasets(name, config, root, images)
    model = make_model(name, config, pretrained=pretrained).to(device)
    batch_size, accumulation = config["batch_size"], config["accumulation"]
    items_per_update = batch_size * accumulation
    total = math.ceil(len(train) / items_per_update) * config["epochs"]
    optimizer, scheduler = optimizer_and_schedule(model, config, total)
    scaler = torch.amp.GradScaler(device.type, init_scale=1024, enabled=precision == "fp16")
    if device.type == "cuda" and precision == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    parameters = dict(total=sum(p.numel() for p in model.parameters()),
                      trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    progress = dict(epoch=0, cursor=0, updates=0, best=None, history=[], run_id=uuid.uuid4().hex,
                    loss_sum=0.0, train_seconds=0.0, interval_loss=0.0, interval_items=0,
                    amp_recovery=dict(overflows=0, retries=0, recovered_groups=0), amp_event_count=0)
    log_path = directory / "events.jsonl"
    if resume:
        path = Path(resume)
        state = load(path)
        if state["identity"] != signature or state["epoch_items"] != len(train) or state["pretrained"] != pretrained:
            raise ValueError("Checkpoint does not match model, code, data, precision, runtime or configuration")
        progress = state["progress"]
        progress.pop("stop_reason", None)
        if state["sampler"] != dict(seed=seed, epoch=progress["epoch"], cursor=progress["cursor"]):
            raise ValueError("Checkpoint sampler and training progress disagree")
        if progress["cursor"] != len(train) and progress["cursor"] % items_per_update:
            raise ValueError("Checkpoint is inside a gradient accumulation group")
        if path.parent.resolve() != directory.resolve():
            if any((directory / file).is_file() for file in ("best.pt", "latest.pt", "recovery.pt")):
                raise FileExistsError("Choose an empty working directory when importing a previous session")
            best = path.parent / "best.pt"
            if progress["best"] is not None:
                if not best.is_file():
                    raise FileNotFoundError("Attach the complete previous output containing best.pt")
                atomic(directory / "best.pt", lambda out: shutil.copyfile(best, out))
            cache = path.parent / "validation_pending" / progress["run_id"] / str(progress["epoch"])
            if cache.is_dir():
                destination = directory / "validation_pending" / progress["run_id"] / str(progress["epoch"])
                shutil.copytree(cache, destination, dirs_exist_ok=True)
        previous_log = path.parent / log_path.name
        if previous_log.is_file():
            def restore_events(target):
                with previous_log.open(encoding="utf-8") as stream, target.open("w", encoding="utf-8") as output:
                    for line in stream:
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            continue  # Possible partial final write on forced termination.
                        if ("amp_sequence" in event and event["amp_sequence"] > progress["amp_event_count"]):
                            continue
                        if event["updates"] <= progress["updates"] and (
                                event["event"] != "validation" or event["epoch"] <= progress["epoch"]):
                            output.write(line)
            atomic(log_path, restore_events)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"], device)
        del state
    elif any((directory / file).exists() for file in ("best.pt", "latest.pt", "recovery.pt")):
        raise FileExistsError("Use resume or choose a new working directory")

    def checkpoint(name):
        save(directory / name, dict(identity=signature, epoch_items=len(train), pretrained=pretrained,
            sampler=dict(seed=seed, epoch=progress["epoch"], cursor=progress["cursor"]), progress=progress,
            model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(), rng=rng_state(device)))

    def report(status):
        output = dict(status=status, **progress, stats=stats, epoch_items=len(train), planned_updates=total,
                      precision=precision, protocol=PROTOCOL, config=config, parameters=parameters,
                      runtime={key: signature[key] for key in ("device", "torch", "torchvision", "cuda")},
                      pretrained_sha256=weights_sha256,
                      grad_scaler_scale=scaler.get_scale() if scaler.is_enabled() else None,
                      max_fp16_retries=MAX_OVERFLOW_RETRIES,
                      total_train_seconds=progress["train_seconds"] + sum(x["train_seconds"] for x in progress["history"]))
        write_json(directory / "training_report.json", output)
        rows = []
        for item in progress["history"]:
            for source, metrics in item["sources"].items():
                row = dict(epoch=item["epoch"], source=source, train_loss=item["train_loss"],
                           mean_mAP50_95=item["mean_mAP50_95"], train_seconds=item["train_seconds"], **parameters)
                row.update({key: value for key, value in metrics.items() if not isinstance(value, dict)})
                row.update({f"AP_{cls}": val for cls, val in metrics.get("AP_by_class", {}).items()})
                rows.append(row)
        if rows:
            def write_csv(path):
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
                    writer.writeheader()
                    writer.writerows(rows)
            atomic(directory / "metrics.csv", write_csv)
        return output

    def event(name, **values):
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(event=name, **values), allow_nan=False) + "\n")

    begin_updates = progress["updates"]

    def session_done():
        return expired() or (session_updates is not None and progress["updates"] - begin_updates >= session_updates)

    pending = directory / "validation_pending" / progress["run_id"]
    step_seconds = 0.0
    while progress["epoch"] < config["epochs"] and not session_done():
        epoch, offset = progress["epoch"], progress["cursor"]
        if offset < len(train):
            model.train()
            if name == "sliding_window" and pretrained:
                model.bn1.eval()
                model.layer1.eval()
            if offset == 0:
                seed_everything(seed + epoch + 1, device)
            order = EpochOrder(train, seed, epoch, offset)
            loader = DataLoader(train, batch_size=batch_size, sampler=order, num_workers=config["workers"],
                                collate_fn=None if name == "sliding_window" else detection_collate,
                                generator=torch.Generator().manual_seed(seed + epoch + 1), pin_memory=device.type == "cuda")
            iterator = iter(loader)
            for group_start in range(offset, len(train), items_per_update):
                if session_done() or expired(step_seconds + 15):
                    break
                step_start = time.monotonic()
                group_end = min(group_start + items_per_update, len(train))
                batches = tuple(islice(iterator, accumulation))
                size = sum(len(batch[1]) for batch in batches)
                if size != group_end - group_start:
                    raise ValueError("Accumulation group does not match the sampler cursor")
                current_lr = optimizer.param_groups[0]["lr"]

                def amp_event(kind, **values):
                    progress["amp_event_count"] += 1
                    counter = {"amp_overflow": "overflows", "amp_retry": "retries",
                               "amp_recovered": "recovered_groups"}.get(kind)
                    if counter:
                        progress["amp_recovery"][counter] += 1
                    image_ids = []
                    for batch in batches:
                        if len(batch) > 2:
                            image_ids.append(list(batch[2]) if name == "sliding_window" else
                                             [meta["image"]["image_id"] for meta in batch[2]])
                    event(kind, epoch=epoch + 1, cursor=group_start, group_end=group_end,
                          updates=progress["updates"], target_update=progress["updates"] + 1,
                          amp_sequence=progress["amp_event_count"], learning_rate=current_lr,
                          image_ids=image_ids, **values)

                try:
                    loss_sum, norm, scale = train_update_group(
                        model, optimizer, scaler, batches,
                        lambda batch: training_loss(model, name, batch, config, device),
                        device, precision, amp_event,
                    )
                except NonfiniteGroup as error:
                    progress["stop_reason"] = str(error)
                    if scaler.is_enabled():
                        checkpoint("latest.pt")  # FP16 helper has rolled back the uncommitted group.
                    report("stopped")
                    raise
                scheduler.step()
                progress["cursor"] = group_end
                progress["updates"] += 1
                progress["loss_sum"] += loss_sum
                progress["interval_loss"] += loss_sum
                progress["interval_items"] += size
                elapsed = time.monotonic() - step_start
                progress["train_seconds"] += elapsed
                step_seconds = max(step_seconds, elapsed)
                if progress["updates"] % config["log_every_updates"] == 0:
                    mean = progress["interval_loss"] / progress["interval_items"]
                    event("update", epoch=epoch + 1, cursor=group_end, updates=progress["updates"],
                          total_loss=mean, learning_rate=current_lr, gradient_norm=norm,
                          grad_scaler_scale=scale)
                    print(f"epoch={epoch + 1} cursor={group_end}/{len(train)} "
                          f"update={progress['updates']} loss={mean:.5f} lr={current_lr:.4g}", flush=True)
                    progress.update(interval_loss=0.0, interval_items=0)
                if progress["updates"] % config["checkpoint_every_updates"] == 0:
                    checkpoint("recovery.pt")
                del batches
            del iterator, loader
        if progress["cursor"] < len(train) or session_done():
            break

        checkpoint("recovery.pt")
        results = validate(model, name, val, config, device, pending / str(epoch), expired,
                           finalize_margin=config["metric_reserve_seconds"])
        if results is None:
            break
        score = sum(row["mAP50_95"] for row in results.values()) / len(results)
        improved = progress["best"] is None or score > progress["best"]
        progress["epoch"] += 1
        progress["cursor"] = 0
        progress["history"].append(dict(epoch=epoch + 1, mean_mAP50_95=score, sources=results,
                                        train_loss=progress["loss_sum"] / len(train), train_seconds=progress["train_seconds"]))
        progress.update(loss_sum=0.0, train_seconds=0.0)
        if improved:
            progress["best"] = score
            checkpoint("best.pt")
        checkpoint("latest.pt")
        event("validation", epoch=epoch + 1, updates=progress["updates"], mean_mAP50_95=score)
        shutil.rmtree(pending / str(epoch))
        report("running")

    checkpoint("latest.pt")
    if not (directory / "recovery.pt").exists():
        checkpoint("recovery.pt")
    return report("complete" if progress["epoch"] == config["epochs"] else "paused")


def smoke(name, config, val, directory, *, device, precision, pretrained=False, configured_batch=False):
    """One real optimizer update with sourced data, predictions and a reload."""
    from kaggle_baselines.windows import crop, image_patches

    device = torch.device(device)
    seed_everything(config["seed"], device)
    dataset = val["visdrone2019"]
    sample = next((image, target, metadata) for image, target, metadata in
                  (dataset[i] for i in range(len(dataset))) if metadata["annotations"]["ignore_regions"]
                  and len(target["labels"]))
    model = make_model(name, config, pretrained=pretrained).to(device).train()
    if name == "sliding_window" and pretrained:
        model.bn1.eval()
        model.layer1.eval()
    optimizer, scheduler = optimizer_and_schedule(model, config, config["warmup_updates"] + 2)
    scaler = torch.amp.GradScaler(device.type, init_scale=1024, enabled=precision == "fp16")
    image, target, metadata = sample
    size = config["batch_size"] if configured_batch else 1
    if name == "sliding_window":
        patches = image_patches(metadata["image"], metadata["annotations"], config["seed"])[:4]
        patches = patches[torch.arange(max(4, size)).numpy() % len(patches)]
        batch = torch.stack([crop(image, item[:4]) for item in patches]), torch.tensor(patches[:, 4]).long()
    else:
        samples = [sample]
        if size > 1:
            samples.append(val["bdd100k"][0])
        batch = tuple(map(list, zip(*(samples[i % len(samples)] for i in range(size)))))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    microbatches = config["accumulation"] if configured_batch else 1
    batches = []
    for index in range(microbatches):
        actual = batch
        if name != "sliding_window" and configured_batch and index % 2:
            actual = tuple(map(list, zip(*(val["bdd100k"][0] for _ in range(size)))))
        batches.append(actual)
    amp_events = []
    loss_sum, norm, scale = train_update_group(
        model, optimizer, scaler, batches, lambda actual: training_loss(model, name, actual, config, device),
        device, precision, lambda event, **fields: amp_events.append(dict(event=event, **fields)),
    )
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("Smoke update produced a nonfinite parameter")
    if not optimizer.state:
        raise RuntimeError("Smoke optimizer update did not create momentum buffers")
    scheduler.step()
    model.eval()
    with torch.inference_mode():
        _, record = validate_item(model, name, sample, config, device)
    path = Path(directory) / ".smoke.pt"
    save(path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                    scheduler=scheduler.state_dict()))
    state = load(path)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    scheduler.load_state_dict(state["scheduler"])
    path.unlink()
    result = dict(status="PASS", pretrained=pretrained, device=str(device), precision=precision,
                  loss=loss_sum / sum(len(actual[1]) for actual in batches), gradient_norm=norm,
                  grad_scaler_scale=scale, amp_events=amp_events,
                  batch_size=len(batch[1]),
                  accumulation=microbatches,
                  evaluator_images=evaluate({"smoke": record}, PROTOCOL["operating_score"],
                                           report_ignore_subsets=False)["all"]["images"])
    if device.type == "cuda":
        result["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
    del model, optimizer, state
    gc.collect()
    return result
