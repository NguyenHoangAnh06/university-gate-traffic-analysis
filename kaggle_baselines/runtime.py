"""Per-session environment and checkpoint utilities."""
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import uuid

import numpy as np
import torch
import torchvision

from kaggle_baselines.data import RELEASE
from kaggle_baselines.models import PROTOCOL


def environment(directory, *, require_gpu=True):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    available = torch.cuda.is_available()
    if require_gpu and not available:
        raise RuntimeError("Enable a GPU accelerator in the Kaggle notebook")
    result = dict(python=sys.version.split()[0], torch=torch.__version__, torchvision=torchvision.__version__,
                  cuda_build=torch.version.cuda, device="cpu", disk_free_gib=shutil.disk_usage(directory).free / 2**30)
    # Check the actual compiled operators instead of replacing Kaggle wheels.
    device = torch.device("cuda:0" if available else "cpu")
    torchvision.ops.nms(torch.zeros((1, 4), device=device), torch.ones(1, device=device), 0.5)
    if available:
        free, total = torch.cuda.mem_get_info(device)
        result.update(device=torch.cuda.get_device_name(device), capability=torch.cuda.get_device_capability(device),
                      gpu_free_gib=free / 2**30, gpu_total_gib=total / 2**30,
                      bf16=torch.cuda.is_bf16_supported())
    return result


def seed_everything(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def rng_state(device):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save(path, payload):
    atomic(path, lambda target: torch.save(payload, target))


def write_json(path, payload):
    atomic(path, lambda target: target.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"))


def load(path):
    # Only load checkpoints produced by your own trusted notebook.
    return torch.load(path, map_location="cpu", weights_only=False)


def identity(name, config, precision, device):
    here = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    files = [*here.glob("*.py"), *(here.parent / name for name in (
        "p05/evaluation.py", "p05/model.py", "p05/pipeline.py", "detection_data/dataset.py"))]
    for file in sorted(files):
        digest.update(file.name.encode() + b"\0" + file.read_bytes())
    return dict(model=name, config=config, precision=precision, release=RELEASE, protocol=PROTOCOL,
                code=digest.hexdigest(), torch=torch.__version__, torchvision=torchvision.__version__,
                cuda=torch.version.cuda, device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu")


def precision_context(device, precision):
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device.type, dtype=dtype, enabled=precision in {"bf16", "fp16"})
