"""Verify pinned V1 and V2 sources and migrate the trusted SSD300 checkpoint."""
from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

MODEL = "ssd300_vgg16"
FAILED_UPDATE = 22169
PINS = json.loads(Path(__file__).with_name("source_pins.json").read_text(encoding="utf-8"))
KEYS = {"identity", "epoch_items", "pretrained", "sampler", "progress", "model", "optimizer",
        "scheduler", "scaler", "rng"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_source(root, version):
    root = Path(root).resolve()
    pins = PINS[version]["files"]
    expected = {name for name in pins if name.startswith("kaggle_baselines/") and name.count("/") == 1}
    actual = {path.relative_to(root).as_posix() for path in (root / "kaggle_baselines").glob("*.py")}
    if expected != actual:
        raise ValueError(f"Unexpected top-level source files in {version}")
    for name, sha in pins.items():
        if digest(root / name) != sha:
            raise ValueError(f"{version} source SHA-256 mismatch: {name}")
    identity_files = expected | {"detection_data/dataset.py", "p05/evaluation.py",
                                 "p05/model.py", "p05/pipeline.py"}
    code = hashlib.sha256()
    for name in sorted(identity_files):
        path = root / name
        code.update(path.name.encode() + b"\0" + path.read_bytes())
    if code.hexdigest() != PINS[version]["code_sha256"]:
        raise ValueError(f"{version} source identity digest mismatch")
    return code.hexdigest()


def identities(v1, v2, device):
    from kaggle_baselines import data, models, runtime, train

    v1_code = verify_source(v1, "v1")
    v2_code = verify_source(v2, "v2")
    for module in (data, models, runtime, train):
        if not Path(module.__file__).resolve().is_relative_to(Path(v2).resolve()):
            raise ValueError("Restart the kernel and import the pinned V2 source first")
    weight = models.configure_weights(MODEL, Path(v2) / "offline-weights")["sha256"]
    if weight != PINS["ssd_weights_sha256"]:
        raise ValueError("Unexpected SSD300 pretrained weight SHA-256")
    new = dict(runtime.identity(MODEL, models.load_config(MODEL), "fp16", device), weights_sha256=weight)
    if new["code"] != v2_code:
        raise ValueError("Runtime computed a different V2 identity")
    return dict(new, code=v1_code), new


def check_boundary(state, signature, epoch_items):
    if set(state) != KEYS or state["identity"] != signature:
        raise ValueError("V1 checkpoint identity or schema does not match the pinned source and runtime")
    if state["epoch_items"] != epoch_items or state["pretrained"] is not True:
        raise ValueError("V1 epoch size or pretrained flag differs")
    progress = state["progress"]
    if {"amp_recovery", "amp_event_count"} & progress.keys():
        raise ValueError("Expected V1 progress schema")
    config = signature["config"]
    epoch, cursor, updates = (progress[k] for k in ("epoch", "cursor", "updates"))
    batch = config["batch_size"] * config["accumulation"]
    per_epoch = math.ceil(epoch_items / batch)
    if (not 0 <= epoch <= config["epochs"] or not 0 <= cursor <= epoch_items
            or (epoch == config["epochs"] and cursor != 0)
            or (cursor != epoch_items and cursor % batch)
            or updates != epoch * per_epoch + math.ceil(cursor / batch)
            or state["scheduler"]["last_epoch"] != updates):
        raise ValueError("V1 checkpoint is not at a consistent optimizer boundary")
    if state["sampler"] != dict(seed=config["seed"], epoch=epoch, cursor=cursor):
        raise ValueError("V1 sampler disagrees with the epoch/cursor")
    if len(progress["history"]) != epoch or not isinstance(progress["run_id"], str):
        raise ValueError("V1 history or run ID is inconsistent")
    scale = state["scaler"].get("scale", 0)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("V1 scaler is missing or invalid")
    return epoch, cursor, updates


def migrate_state(state, old, new, epoch_items):
    check_boundary(state, old, epoch_items)
    if new == old or new != dict(old, code=new["code"]):
        raise ValueError("Migration may change only the verified identity code hash")
    return dict(state, identity=new, progress=dict(state["progress"],
                 amp_recovery=dict(overflows=0, retries=0, recovered_groups=0), amp_event_count=0))


def assert_exact(left, right, item="checkpoint"):
    if type(left) is not type(right):
        raise ValueError(f"Changed state type: {item}")
    if isinstance(left, torch.Tensor):
        equal = (left.dtype == right.dtype and left.shape == right.shape and
                 torch.equal(left.contiguous().reshape(-1).view(torch.uint8),
                             right.contiguous().reshape(-1).view(torch.uint8)))
    elif isinstance(left, np.ndarray):
        equal = left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes()
    elif isinstance(left, Mapping):
        equal = left.keys() == right.keys()
        if equal:
            for key in left:
                assert_exact(left[key], right[key], f"{item}.{key}")
    elif isinstance(left, (tuple, list)):
        equal = len(left) == len(right)
        if equal:
            for index, (a, b) in enumerate(zip(left, right)):
                assert_exact(a, b, f"{item}[{index}]")
    else:
        equal = left == right
    if not equal:
        raise ValueError(f"Changed checkpoint state: {item}")


def migrate_output(previous, destination, old, new, epoch_items, *, failed_update=FAILED_UPDATE):
    from kaggle_baselines.runtime import load, save, write_json

    previous, destination = Path(previous).resolve(), Path(destination).resolve()
    if destination == previous or destination.is_relative_to(previous) or destination.exists():
        raise FileExistsError("Use a fresh destination outside the read-only V1 output")
    destination.parent.mkdir(parents=True, exist_ok=True)
    candidates, run_ids, best_position = [], set(), None
    for name in ("latest.pt", "recovery.pt", "best.pt"):
        path = previous / name
        if not path.is_file():
            continue
        state = load(path)
        position = check_boundary(state, old, epoch_items)
        run_ids.add(state["progress"]["run_id"])
        if name == "best.pt":
            best_position = position
        elif position[2] < failed_update:
            candidates.append((position[2], position[0], position[1], name == "latest.pt", path))
        del state
    if len(run_ids) != 1 or not candidates:
        raise ValueError("Need one V1 run and a latest/recovery checkpoint before the failed update")
    selected = max(candidates)[-1]
    evidence = dict(old_code_sha256=old["code"], new_code_sha256=new["code"], failed_update=failed_update,
                    source_archives={key: PINS[key]["archive_sha256"] for key in ("v1", "v2")}, files={})
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".m02-migrate-") as temp:
        stage = Path(temp) / "output"
        stage.mkdir()

        def convert(path, basename):
            original_sha = digest(path)
            state = load(path)
            converted = migrate_state(state, old, new, epoch_items)
            preserved = dict(converted, identity=state["identity"], progress=dict(converted["progress"]))
            preserved["progress"].pop("amp_recovery")
            preserved["progress"].pop("amp_event_count")
            assert_exact(preserved, state)
            target = stage / basename
            save(target, converted)
            assert_exact(load(target), converted)
            if digest(path) != original_sha:
                raise ValueError("Original checkpoint changed during migration")
            evidence["files"][basename] = dict(original=str(path), original_sha256=original_sha,
                                               migrated_sha256=digest(target))
            return state["progress"], state["scaler"]

        progress, scaler = convert(selected, "latest.pt")
        if progress["best"] is not None:
            if best_position is None or best_position[2] > progress["updates"]:
                raise ValueError("Attach best.pt from the same V1 output at or before the selected checkpoint")
            best_progress, _ = convert(previous / "best.pt", "best.pt")
            if best_progress["best"] != progress["best"]:
                raise ValueError("best.pt does not match the selected checkpoint's best score")
        if (previous / "events.jsonl").is_file():
            shutil.copy2(previous / "events.jsonl", stage / "events.jsonl")
        relative = Path("validation_pending") / progress["run_id"] / str(progress["epoch"])
        if progress["cursor"] == epoch_items and (previous / relative).is_dir():
            shutil.copytree(previous / relative, stage / relative)
        evidence.update(position={key: progress[key] for key in ("epoch", "cursor", "updates")},
                        scaler=scaler)
        write_json(stage / "migration_report.json", evidence)
        stage.rename(destination)
    return destination / "latest.pt", evidence


def cuda_smoke(checkpoint, signature, root, images, device, work):
    """Use the restored SSD state and exactly the next group on disposable GPU objects."""
    from torch.utils.data import DataLoader

    from detection_data.dataset import detection_collate
    from kaggle_baselines.amp_recovery import train_update_group
    from kaggle_baselines.models import make_model
    from kaggle_baselines.runtime import load, restore_rng, write_json
    from kaggle_baselines.train import EpochOrder, datasets, training_loss
    from p05.pipeline import optimizer_and_schedule

    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (7, 5):
        raise ValueError("This migration smoke requires the compatible CUDA T4 runtime")
    before = digest(checkpoint)
    state = load(checkpoint)
    if state["identity"] != signature:
        raise ValueError("Migrated checkpoint identity differs")
    config = signature["config"]
    train, _, _ = datasets(MODEL, config, root, images)
    epoch, offset = (state["progress"][key] for key in ("epoch", "cursor"))
    batch, accumulation = (config[key] for key in ("batch_size", "accumulation"))
    if offset >= len(train):
        raise ValueError("Expected the in-epoch checkpoint immediately preceding the M02 failure")
    model = make_model(MODEL, config, pretrained=True).to(device).train()
    total = math.ceil(len(train) / (batch * accumulation)) * config["epochs"]
    optimizer, scheduler = optimizer_and_schedule(model, config, total)
    scaler = torch.amp.GradScaler(device.type, enabled=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    restore_rng(state["rng"], device)
    del state
    loader = DataLoader(train, batch_size=batch, sampler=EpochOrder(train, config["seed"], epoch, offset),
                        collate_fn=detection_collate, num_workers=0,
                        generator=torch.Generator().manual_seed(config["seed"] + epoch + 1))
    from itertools import islice
    batches = tuple(islice(loader, accumulation))
    events = []
    start_scale = scaler.get_scale()
    loss_sum, norm, scale = train_update_group(
        model, optimizer, scaler, batches, lambda data: training_loss(model, MODEL, data, config, device),
        device, "fp16", lambda event, **fields: events.append(dict(event=event, **fields)),
    )
    scheduler.step()
    torch.cuda.synchronize(device)
    if digest(checkpoint) != before or not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("CUDA smoke checkpoint or model state failed verification")
    report = dict(status="PASS", checkpoint_sha256=before, epoch=epoch, cursor=offset, scale_before=start_scale,
                  scale_after=scale, gradient_norm=norm, loss=loss_sum / sum(len(data[1]) for data in batches),
                  image_ids=[[meta["image"]["image_id"] for meta in data[2]] for data in batches], events=events)
    write_json(Path(work) / "m02_migration_cuda_smoke.json", report)
    return report
