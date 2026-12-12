"""Run the single combined RetinaNet baseline and compare it with IG03."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import threading
import time

import torch
from torch.utils.data import Subset

from combined_dataset_retinanet_baseline.data import verify_membership
from p05.model import initialization_hash, make_model
from p05.numerics import describe_state
from p05.pipeline import (RunLog, amp_setup, check_storage, data_loader, load_checkpoint,
                          optimizer_and_schedule, read_config, remaining_loader, save_checkpoint,
                          seed_everything, train_epoch, validation)
from p05.resources import log_resources
from p05.storage import configure_project_storage

NAME = "combined_dataset_retinanet_baseline"
CONFIG = Path(__file__).with_name("config.json")
REPORT = "COMBINED_DATASET_RETINANET_BASELINE_REPORT.md"


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def configuration():
    config = dict(read_config(), **json.loads(CONFIG.read_text(encoding="utf-8")))
    # The verified P05 COCO cache is read in place. Writable temp/cache paths use the new run root.
    config["cache"] = str(Path(config["coco_cache"]))
    return config


def fresh_progress():
    return dict(classification_sum=0.0, regression_sum=0.0, images=0)


class LiveLog(RunLog):
    def log(self, event, **values):
        super().log(event, timestamp=datetime.now(timezone.utc).isoformat(), **values)
        if event == "update" and "interval_images" in values:
            print("Epoch {epoch} | {batch:,}/{epoch_batches:,} images | update {updates:,} | "
                  "mean cls {classification_loss:.4f} | mean box {regression_loss:.4f} | "
                  "mean total {total_loss:.4f} | LR {learning_rate:.4g} | grad norm {gradient_norm:.3g}"
                  .format(**values), flush=True)
        elif event == "train_epoch":
            print(f"Epoch {values['epoch']} train | sources {values['source_images']} | "
                  f"removed background anchors {values['removed_background_anchors']:,} | "
                  f"mean loss {values['total_loss']:.4f} | {values['seconds'] / 60:.1f} min", flush=True)
        elif event in ("validation", "ig03_validation"):
            print(f"{event} | epoch {values['epoch']} | {values['source']} | "
                  f"mAP50-95 {100 * values['metrics']['all']['mAP50_95']:.2f} | "
                  f"{values['seconds'] / 60:.1f} min", flush=True)
        elif event in ("stopped", "checkpoint", "restored_checkpoint", "completed"):
            print(event, values, flush=True)


def evaluate_sources(model, loaders, config, device, log, event, epoch, updates, counts):
    results = {}
    for source, loader in loaders.items():
        started = time.perf_counter()
        metrics = validation(model, loader, config, device, report_ignore_subsets=source == "visdrone2019")
        seconds = time.perf_counter() - started
        if metrics["all"]["images"] != counts[source] or metrics["all"]["mAP50_95"] is None:
            raise ValueError(f"Incomplete or invalid Validation for {source}")
        results[source] = metrics
        log.log(event, epoch=epoch, updates=updates, source=source, metrics=metrics, seconds=seconds)
    return sum(metrics["all"]["mAP50_95"] for metrics in results.values()) / len(results)


def ig03_checkpoint(config, manifest_hash, init_hash):
    checkpoint = torch.load(config["ig03_checkpoint"], map_location="cpu", weights_only=True)
    identity = checkpoint["identity"]
    reference = read_config()
    if (identity["experiment"], identity["seed"], identity["manifest_sha256"],
            identity["initialization_sha256"], identity["config"]) != (
            "IG03", config["seed"], manifest_hash, init_hash, reference):
        raise ValueError("The existing IG03 checkpoint does not match the approved run")
    return checkpoint


def smoke(config, train, val, directory, manifest_hash):
    # Natural proportions, with at least one representative image from each source.
    rng = random.Random(config["seed"])
    bdd_count, vis_count = (len(part) for part in train.datasets)
    indices = rng.sample(range(bdd_count), 95) + rng.sample(range(bdd_count, bdd_count + vis_count), 8)
    sample = Subset(train, indices)
    val_samples = {source: Subset(part, rng.sample(range(len(part)), 32)) for source, part in val.items()}
    directory.mkdir(exist_ok=True)
    device = torch.device("cuda")
    seed_everything(config["seed"])
    model = make_model(config, "IG03")
    init_hash = initialization_hash(model)
    checkpoint = ig03_checkpoint(config, manifest_hash, init_hash)
    del checkpoint
    model.to(device)
    full_updates = math.ceil(len(train) / config["accumulation"]) * config["epochs"]
    optimizer, schedule = optimizer_and_schedule(model, config, full_updates)
    amp = amp_setup(config, device)
    progress = fresh_progress()
    identity = {"experiment": NAME, "stage": "smoke", "seed": config["seed"]}
    log = LiveLog(directory, identity, resume=(directory / "events.jsonl").exists())
    recovery = directory / "recovery.pt"

    def save(updates, cursor):
        guard_state(model, optimizer)
        save_checkpoint(recovery, model, optimizer, schedule, amp[2], identity, 0, updates, -1,
                        cursor=cursor, progress=progress)

    smoke_config = dict(config, checkpoint_every_updates=25)
    loader = data_loader(sample, config, config["seed"] + 1, device, shuffle=True)
    updates, _ = train_epoch(model, loader, optimizer, schedule, smoke_config, device, amp, log, 1, 0,
                             on_update=save, stop_after=25, progress=progress)
    assert updates == 25
    _, updates, _, cursor = load_checkpoint(recovery, model, optimizer, schedule, amp[2], identity,
                                            include_cursor=True, progress=progress)
    loader = remaining_loader(data_loader(sample, config, config["seed"] + 1, device, shuffle=True),
                              cursor["next_batch"])
    updates, stats = train_epoch(model, loader, optimizer, schedule, config, device, amp, log, 1, updates,
                                 cursor=cursor, progress=progress)
    assert updates == 26 and stats["source_images"] == {"bdd100k": 95, "visdrone2019": 8}
    assert progress["images"] == 3
    guard_state(model, optimizer)
    loaders = {source: data_loader(part, config, config["seed"], device) for source, part in val_samples.items()}
    evaluate_sources(model, loaders, config, device, log, "validation", 1, updates,
                     {source: len(part) for source, part in val_samples.items()})
    with log.path.open(encoding="utf-8") as stream:
        records = list(map(json.loads, stream))
    val_estimate = {row["source"]: row["seconds"] * config["val_images"][row["source"]] / 32
                    for row in records if row["event"] == "validation"}
    train_estimate = stats["seconds"] * len(train) / len(sample)
    # Training epochs plus the evaluation of the existing IG03 checkpoint.
    hours = (config["epochs"] * (train_estimate + sum(val_estimate.values())) + sum(val_estimate.values())) / 3600
    result = dict(status="PASS", source_images=stats["source_images"], updates=updates,
                  train_seconds=stats["seconds"], estimated_train_seconds_per_epoch=train_estimate,
                  estimated_validation_seconds_per_pass=val_estimate, estimated_total_hours=hours,
                  peak_cuda_allocated_bytes=stats["peak_cuda_allocated_bytes"],
                  peak_cuda_reserved_bytes=stats["peak_cuda_reserved_bytes"])
    write_json(directory / "result.json", result)
    print(f"CUDA smoke PASS. Estimated total duration from smoke: {hours:.1f} hours "
          "(I/O, evaluation matching and checkpoint overhead may vary).", flush=True)
    log.close()


def guard_state(model, optimizer):
    invalid = {key: state["nonfinite"] for key, state in describe_state(model, optimizer).items()
               if state["nonfinite"]}
    if invalid:
        raise FloatingPointError(f"Non-finite parameters, buffers or optimizer state: {invalid}")


def run(config, train, val, directory, evidence, *, resume):
    if not resume and (directory / "events.jsonl").exists():
        raise FileExistsError("The single official run already exists. Use --resume after interruption.")
    if (directory / "completed.json").exists():
        raise FileExistsError("The official run is already complete.")
    device = torch.device("cuda")
    seed = config["seed"]
    seed_everything(seed)
    model = make_model(config, "IG03")
    init_hash = initialization_hash(model)
    identity = dict(experiment=NAME, seed=seed, manifest_sha256=evidence["release_sha256"],
                    initialization_sha256=init_hash, config=config)
    model.to(device)
    steps = math.ceil(math.ceil(len(train) / config["batch_size"]) / config["accumulation"])
    budget = steps * config["epochs"]
    print(f"{len(train):,} train images/epoch | {steps:,} updates/epoch | {budget:,} total updates", flush=True)
    optimizer, schedule = optimizer_and_schedule(model, config, budget)
    amp = amp_setup(config, device)
    log = LiveLog(directory, identity, offline=True, resume=resume)
    loaders = {source: data_loader(part, config, seed, device) for source, part in val.items()}
    recovery, latest, best_file = (directory / f"{kind}.pt" for kind in ("recovery", "latest", "best"))
    progress = fresh_progress()
    epoch, updates, best, cursor = 0, 0, -1.0, None

    def save(path, epoch, updates, best, cursor=None):
        check_storage(config)
        guard_state(model, optimizer)
        save_checkpoint(path, model, optimizer, schedule, amp[2], identity, epoch, updates, best,
                        cursor=cursor, progress=progress)
        if path != recovery:
            log.log("checkpoint", kind=path.stem, epoch=epoch, updates=updates, path=str(path), score=best)

    def save_recovery(updates, cursor):
        save(recovery, cursor["epoch"] - 1, updates, best, cursor)
        log.log("recovery_checkpoint", epoch=cursor["epoch"], updates=updates, path=str(recovery))

    try:
        if resume:
            path = max((p for p in (latest, recovery) if p.is_file()), key=lambda p: p.stat().st_mtime_ns)
            epoch, updates, best, cursor = load_checkpoint(path, model, optimizer, schedule, amp[2], identity,
                                                            include_cursor=True, progress=progress)
            log.log("restored_checkpoint", path=str(path), epoch=epoch, updates=updates)
        for epoch in range(epoch + 1, config["epochs"] + 1):
            if cursor is None:
                seed_everything(seed + epoch)
            elif cursor["epoch"] != epoch:
                raise ValueError("Recovery checkpoint cursor has the wrong epoch")
            loader = data_loader(train, config, seed + epoch, device, shuffle=True)
            if cursor is not None:
                loader = remaining_loader(loader, cursor["next_batch"])
            updates, stats = train_epoch(model, loader, optimizer, schedule, config, device, amp, log, epoch, updates,
                                         cursor=cursor, on_update=save_recovery, progress=progress)
            cursor = None
            if stats["source_images"] != config["train_images"] or updates != steps * epoch:
                raise ValueError("Incomplete epoch membership or optimizer-update budget")
            score = evaluate_sources(model, loaders, config, device, log, "validation", epoch, updates,
                                     config["val_images"])
            log.log("validation_mean", epoch=epoch, updates=updates, mAP50_95=score)
            if score > best:
                best = score
                save(best_file, epoch, updates, best)
            save(latest, epoch, updates, best)

        checkpoint = ig03_checkpoint(config, evidence["release_sha256"], init_hash)
        model.load_state_dict(checkpoint["model"])
        ig03_epoch, ig03_updates = checkpoint["epoch"], checkpoint["updates"]
        del checkpoint
        optimizer.state.clear()
        torch.cuda.empty_cache()
        evaluate_sources(model, loaders, config, device, log, "ig03_validation", ig03_epoch, ig03_updates,
                         config["val_images"])
        from combined_dataset_retinanet_baseline.report import write_report
        write_report(directory, config)
        log.log("completed", epoch=config["epochs"], updates=updates, report=str(directory / REPORT))
        write_json(directory / "completed.json", {"epochs": config["epochs"], "updates": updates, "best": best})
    except (Exception, KeyboardInterrupt) as error:
        log.log("stopped", epoch=epoch, updates=updates, reason=f"{type(error).__name__}: {error}")
        raise
    finally:
        log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "train"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--include-riders", action="store_true",
                        help="Map BDD100K rider and VisDrone people to pedestrian in train and validation")
    args = parser.parse_args()
    if args.resume and args.stage != "train":
        parser.error("--resume applies to training only")
    config = configuration()
    if args.include_riders:
        config["include_riders"] = True
        config["storage"] += "-with-riders"
    root = Path(config["storage"])
    configure_project_storage(root)
    check_storage(config)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required")
    stage = root / "preflight"
    stage.mkdir(exist_ok=True)
    done = threading.Event()
    resources = root / "resources.jsonl"

    def monitor():
        while not done.is_set():
            log_resources(resources, NAME, args.stage)
            done.wait(30)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    started = datetime.now(timezone.utc).isoformat()
    try:
        if args.stage == "preflight":
            train, val, evidence = verify_membership(config, full=True)
            write_json(stage / "manifest_references.json", evidence)
            write_json(stage / "configuration.json", config)
            print(f"Verified Train images and GT: {evidence['train_images']} / {evidence['train_gt']}", flush=True)
            smoke(config, train, val, stage / "cuda_smoke", evidence["release_sha256"])
        else:
            gate = json.loads((stage / "cuda_smoke" / "result.json").read_text(encoding="utf-8"))
            if (gate["status"] != "PASS" or not (stage / "pytest_passed").is_file() or
                    config != json.loads((stage / "configuration.json").read_text(encoding="utf-8"))):
                raise RuntimeError("Passing pytest and CUDA preflight for this configuration are required")
            train, val, evidence = verify_membership(config)
            directory = root / "run"
            directory.mkdir(exist_ok=True)
            write_json(directory / "configuration.json", config)
            write_json(directory / "manifest_references.json",
                       json.loads((stage / "manifest_references.json").read_text(encoding="utf-8")))
            status = directory / "status.json"
            if (directory / "completed.json").exists() or (
                    not args.resume and (directory / "events.jsonl").exists()):
                raise RuntimeError("Official training already exists. Resume an interrupted run with --resume.")
            write_json(status, {"state": "RUNNING", "started": started})
            try:
                run(config, train, val, directory, evidence, resume=args.resume)
            except (Exception, KeyboardInterrupt) as error:
                write_json(status, {"state": "STOPPED", "started": started, "reason": str(error)})
                raise
            write_json(status, {"state": "COMPLETED", "started": started,
                                "finished": datetime.now(timezone.utc).isoformat()})
    finally:
        done.set()
        thread.join(timeout=6)
        log_resources(resources, NAME, f"{args.stage}_exit")


if __name__ == "__main__":
    main()
