"""Route writable P05 caches and temporary files to the project output drive."""

import os
from pathlib import Path
import sys
import tempfile


def configure_project_storage(storage):
    """Set paths for this process and its children only."""
    root = Path(storage).resolve()
    cache = root / "cache"
    wandb = cache / "wandb"
    paths = {
        "TEMP": root / "temp",
        "TMP": root / "temp",
        "TMPDIR": root / "temp",
        "PIP_CACHE_DIR": cache / "pip",
        "PYTHONPYCACHEPREFIX": cache / "python",
        "TORCH_HOME": cache,
        "TORCH_EXTENSIONS_DIR": cache / "torch_extensions",
        "TORCHINDUCTOR_CACHE_DIR": cache / "torchinductor",
        "TRITON_CACHE_DIR": cache / "triton",
        "CUDA_CACHE_PATH": cache / "cuda",
        "XDG_CACHE_HOME": cache / "xdg",
        "MPLCONFIGDIR": cache / "matplotlib",
        "WANDB_DIR": root / "runs",
        "WANDB_CACHE_DIR": wandb / "cache",
        "WANDB_CONFIG_DIR": wandb / "config",
        "WANDB_DATA_DIR": wandb / "data",
        "WANDB_ARTIFACT_DIR": wandb / "artifacts",
    }
    for folder in set(paths.values()):
        folder.mkdir(parents=True, exist_ok=True)
    os.environ.update({name: str(path) for name, path in paths.items()})
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    tempfile.tempdir = str(paths["TEMP"])
    return paths
