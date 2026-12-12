"""Pack portable notebook source, tests, configurations and verified offline weights."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZIP_STORED, ZipFile

from detection_data.sources import ROOT, sha256
from kaggle_baselines.data import SOURCE, SOURCE_DIR

NOTEBOOKS = ("M01_SlidingWindow.ipynb", "M02_SSD300.ipynb", "M04_FCOS.ipynb", "M05_FasterRCNN.ipynb")


def build(output, weights):
    code = [*sorted(SOURCE_DIR.glob("*.py")), *sorted((SOURCE_DIR / "configs").glob("*.json")),
            SOURCE_DIR / "requirements.txt", SOURCE_DIR / "README.md",
            *(SOURCE_DIR / "notebooks" / name for name in NOTEBOOKS),
            *(ROOT / name for name in SOURCE)]
    entries = {path.relative_to(ROOT).as_posix(): path for path in code}
    weight_hashes = json.loads((weights / "sha256.json").read_text())
    if len(weight_hashes) != 4:
        raise ValueError("Four official weights are required")
    entries["offline-weights/sha256.json"] = weights / "sha256.json"
    for name, digest in weight_hashes.items():
        path = weights / "checkpoints" / name
        if sha256(path) != digest or not digest.startswith(name.rsplit("-", 1)[-1].split(".")[0]):
            raise ValueError(f"Weight failed verification: {name}")
        entries[f"offline-weights/checkpoints/{name}"] = path
    size = sum(path.stat().st_size for path in entries.values())
    if shutil.disk_usage(output.parent).free < size + 256 * 1024**2:
        raise OSError(f"Insufficient space for {size:,} source and weight bytes")
    if output.exists():
        raise FileExistsError(output)

    temporary = output.with_suffix(".partial")
    with ZipFile(temporary, "x", compression=ZIP_STORED) as archive:
        for name, path in entries.items():
            archive.write(path, name)
    with ZipFile(temporary) as archive:
        if set(archive.namelist()) != set(entries):
            raise ValueError("ZIP entries differ from the source inventory")
        for name, path in entries.items():
            with archive.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != sha256(path):
                    raise ValueError(f"Archived source/weight differs: {name}")
    temporary.replace(output)
    print(output, output.stat().st_size, sha256(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    build(args.output, args.weights)
