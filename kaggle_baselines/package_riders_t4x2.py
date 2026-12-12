"""Build the FCOS and Faster R-CNN Kaggle upload from local offline weights."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from detection_data.sources import ROOT, sha256
from kaggle_baselines.data import SOURCE, SOURCE_DIR
from kaggle_baselines.models import WEIGHTS


SOURCE_SLUG = "traffic-detection-riders-t4x2-ddp"
MODELS = {
    "fcos_resnet50_fpn": ("FCOS", "M04_FCOS_BDD_VisDrone_Riders_T4x2_DDP.ipynb"),
    "fasterrcnn_resnet50_fpn": ("Faster R-CNN", "M05_FasterRCNN_BDD_VisDrone_Riders_T4x2_DDP.ipynb"),
}


def notebook(name, title):
    settings = f'''MODEL = {name!r}
FORMAL_TRAINING = False
PREVIOUS_OUTPUT = None
SESSION_MINUTES = 330
SESSION_UPDATES = None
PRECISION = "fp16"
DATASET_OVERRIDE = None
SOURCE_OVERRIDE = None
PATCH_OVERRIDE = None
'''
    setup = f'''import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

INPUT = Path("/kaggle/input")

def find_input(slug, marker, override):
    if override:
        candidates = [Path(override)]
    else:
        bases = [INPUT / slug, *INPUT.glob(f"datasets/*/{{slug}}"), *INPUT.glob(f"*/{{slug}}")]
        candidates = [candidate for base in bases for candidate in (base, *base.glob("*/"))]
    found = {{path.resolve() for path in candidates if (path / marker).is_file()}}
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one mount for {{slug}} containing {{marker}}. "
                                f"Check Add Input or set its override. Found: {{sorted(map(str, found))}}")
    return found.pop()

SOURCE = find_input({SOURCE_SLUG!r}, "offline-weights/sha256.json", SOURCE_OVERRIDE)
DATASET = find_input("traffic-detection-p04", "build_manifest.json", DATASET_OVERRIDE)
sys.path.insert(0, str(SOURCE))

import torch
import torchvision
from kaggle_baselines.ddp import ACCUMULATION, BATCH_PER_GPU, EFFECTIVE_BATCH, WORLD_SIZE
from kaggle_baselines.data import release_files, verify
from kaggle_baselines.package_dataset import dataset_root
from kaggle_baselines.runtime import environment, write_json

if torch.cuda.device_count() != 2:
    raise RuntimeError("Select GPU T4 x2 in Settings > Accelerator")
for index in range(2):
    device = torch.device(f"cuda:{{index}}")
    if "T4" not in torch.cuda.get_device_name(device):
        raise RuntimeError(f"Expected two T4 GPUs, got {{torch.cuda.get_device_name(device)}}")
    torchvision.ops.nms(torch.zeros((1, 4), device=device), torch.ones(1, device=device), 0.5)
    print(device, torch.cuda.get_device_name(device))

try:
    release_files(DATASET)
except (ValueError, FileNotFoundError) as error:
    if ".jsonl.gz" not in str(error):
        raise
    marker = "p04-annotation-patch-manifest.json"
    patch = DATASET if (DATASET / marker).is_file() and PATCH_OVERRIDE is None else find_input(
        "traffic-detection-p04-patch", marker, PATCH_OVERRIDE)
    overlay = runpy.run_path(str(SOURCE / "kaggle_baselines/notebooks/restore_p04_annotations.py"),
                             init_globals={{"DATASET": DATASET, "DATASET_OVERRIDE": DATASET,
                                           "PATCH_OVERRIDE": patch}})
    DATASET = overlay["DATASET"]

IMAGES = dataset_root(DATASET)
WORK = Path("/kaggle/working") / f"{{MODEL}}-with-riders-t4x2-ddp"
print(environment(WORK))
write_json(WORK / "dataset_verification.json", verify(DATASET, IMAGES))
print(f"DDP: {{WORLD_SIZE}} GPUs × {{BATCH_PER_GPU}} images/GPU × {{ACCUMULATION}} = {{EFFECTIVE_BATCH}} images/update")
'''
    training = '''def launch(output, *extra):
    command = [sys.executable, "-u", "-m", "torch.distributed.run", "--standalone",
               "--nproc_per_node=2", "-m", "kaggle_baselines.ddp",
               "--model", MODEL, "--data", str(DATASET), "--weights", str(SOURCE / "offline-weights"),
               "--precision", PRECISION, "--output", str(output), *extra]
    with subprocess.Popen(command, cwd=SOURCE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as process:
        for line in process.stdout:
            print(line, end="", flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)

with tempfile.TemporaryDirectory(prefix="riders-t4x2-ddp-smoke-") as scratch:
    launch(scratch, "--smoke")
    result = json.loads((Path(scratch) / "cuda_smoke.json").read_text(encoding="utf-8"))
write_json(WORK / "cuda_smoke.json", result)
print(json.dumps(result, indent=2))

if FORMAL_TRAINING:
    options = ["--session-minutes", str(SESSION_MINUTES)]
    if SESSION_UPDATES is not None:
        options.extend(("--session-updates", str(SESSION_UPDATES)))
    if PREVIOUS_OUTPUT:
        options.extend(("--resume", str(Path(PREVIOUS_OUTPUT) / "latest.pt")))
    launch(WORK, *options)
    report = json.loads((WORK / "training_report.json").read_text(encoding="utf-8"))
    print({key: report[key] for key in ("status", "epoch", "cursor", "updates")})
'''
    intro = (f"# {title} · BDD100K + VisDrone · DDP on two T4 GPUs\n\n"
             "Mount `traffic-detection-p04` and `traffic-detection-riders-t4x2-ddp`. "
             "The rebuilt P04 input includes the annotation transport. Older P04 inputs with damaged "
             "annotations can use the separate `traffic-detection-p04-patch` input.\n\n"
             "Run the smoke test with `FORMAL_TRAINING = False`. For a fresh run, set "
             "`FORMAL_TRAINING = True` and leave `PREVIOUS_OUTPUT = None`. "
             "To resume, mount the complete output from an earlier run of this notebook and "
             "set `PREVIOUS_OUTPUT` to its output folder.")
    cells = [{"cell_type": "markdown", "id": "instructions", "metadata": {}, "source": intro}]
    for cell_id, source in (("settings", settings), ("setup", setup), ("train", training)):
        cells.append({"cell_type": "code", "id": cell_id, "metadata": {}, "source": source,
                      "execution_count": None, "outputs": []})
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
            "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}


def build(output, weights):
    output.mkdir(parents=True, exist_ok=True)
    code = [*sorted(SOURCE_DIR.glob("*.py")), *sorted((SOURCE_DIR / "configs").glob("*.json")),
            SOURCE_DIR / "notebooks/restore_p04_annotations.py", *(ROOT / name for name in SOURCE)]
    entries = {path.relative_to(ROOT).as_posix(): path for path in code}
    hashes = {}
    for name in MODELS:
        filename = WEIGHTS[name].url.rsplit("/", 1)[-1]
        path = weights / filename
        digest = sha256(path)
        if not digest.startswith(path.stem.rsplit("-", 1)[-1]):
            raise ValueError(f"Invalid offline weights: {path}")
        hashes[filename] = digest
        entries[f"offline-weights/checkpoints/{filename}"] = path

    archive_path = output / f"{SOURCE_SLUG}.zip"
    with ZipFile(archive_path, "x", compression=ZIP_STORED) as archive:
        archive.writestr("offline-weights/sha256.json", json.dumps(hashes, indent=2) + "\n")
        for entry, path in entries.items():
            archive.write(path, entry)
    write_notebooks(output)


def write_notebooks(output):
    for name, (title, filename) in MODELS.items():
        (output / filename).write_text(json.dumps(notebook(name, title), ensure_ascii=False, indent=1) + "\n",
                                       encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    build(args.output, args.weights)
