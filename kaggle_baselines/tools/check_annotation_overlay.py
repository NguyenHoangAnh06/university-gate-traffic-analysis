"""Exercise the Kaggle cell locally against actual P04 data and the failure shape."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import zlib
from zipfile import ZipFile

import torch
from torch.utils.data import DataLoader, Subset

from detection_data.dataset import annotation_record, detection_collate
from detection_data.sources import OUTPUT, ROOT
from kaggle_baselines.data import GROUPS, METADATA, ImageRoots, reader, release_files, verify
from kaggle_baselines.models import load_config
from kaggle_baselines.package_dataset import dataset_root
from kaggle_baselines.train import validate_item
from p05.evaluation import evaluate

MODELS = ("sliding_window", "ssd300_vgg16", "fcos_resnet50_fpn", "fasterrcnn_resnet50_fpn")


def check(stage, references):
    audit = json.loads((stage / "p04-annotation-patch-audit.json").read_text())["annotations"]
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=stage, prefix="patch-test-") as scratch:
        fixture = Path(scratch)
        mount = fixture / "input" / "datasets" / "hoanganhnguyen2208"
        base, patch, source = [mount / slug for slug in (
            "traffic-detection-p04", "traffic-detection-p04-patch", "traffic-detection-training")]
        with ZipFile(stage / "detection-training.zip") as archive:
            archive.extractall(source, [name for name in archive.namelist() if not name.endswith(".pth")])
            for name in ("kaggle_baselines/data.py", "kaggle_baselines/package_dataset.py",
                         "kaggle_baselines/train.py", "detection_data/dataset.py", "p05/evaluation.py"):
                assert archive.read(name) == (ROOT / name).read_bytes()
        with ZipFile(stage / "detection-p04-annotation-patch.zip") as archive:
            archive.extractall(patch)
        with ZipFile(stage / "detection-dataset.zip") as archive:
            for name in (*METADATA, "checksums/dataset_integrity.json"):
                if name in audit:
                    path = (base / name).with_suffix("")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(name) as stream:
                        first = zlib.decompress(stream.read(audit[name]["first_member_compressed_bytes"]), 31)
                    assert len(first) == audit[name]["kaggle_reported_bytes"]
                    path.write_bytes(first)
                else:
                    archive.extract(name, base)
        for (dataset, split), originals in ImageRoots.local().folders.items():
            dest = base / "images" / dataset / split
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(originals, target_is_directory=True)

        try:
            release_files(base)
        except FileNotFoundError as error:
            assert str(error.filename).endswith(".jsonl.gz")
        else:
            raise AssertionError("Missing annotation did not trigger the reported failure")

        nb = json.loads((stage / "notebooks/M02_SSD300.ipynb").read_text(encoding="utf-8"))
        cell3 = "".join(next(c["source"] for c in nb["cells"] if c["id"] == "code-3"))
        cell3 = cell3.replace('Path("/kaggle/input")', f"Path({str(fixture / 'input')!r})")
        scope = dict(Path=Path, sys=sys)
        exec(cell3, scope)
        assert scope["DATASET"] == base and scope["SOURCE"] == source
        cell = (stage / "restore_p04_annotations.py").read_text(encoding="utf-8")
        cell = cell.replace('Path("/kaggle/input")', f"Path({str(fixture / 'input')!r})")
        cell = cell.replace("tempfile.gettempdir()", repr(str(fixture)))
        exec(cell, scope)
        overlay = scope["DATASET"]
        assert (overlay / "images").is_symlink() and (overlay / "images").resolve() == (base / "images").resolve()
        assert (overlay / "bdd100k" / "manifests").is_symlink()
        exec(cell, scope)
        assert scope["DATASET"] == overlay

        locked = release_files(overlay)
        result = verify(overlay, dataset_root(overlay), references=references)
        assert result["verified_jpeg_sha256"]
        assert sum(item["images"] for item in result["splits"].values()) == 86443
        for name in MODELS:
            for dataset, split in GROUPS:
                part = reader(dataset, split, name, overlay, dataset_root(overlay))
                path = OUTPUT / f"{dataset}/annotations/{split}.jsonl.gz"
                with part.annotations.open("rb") as restored, path.open("rb") as original:
                    for i in (0, len(part) // 2, len(part) - 1):
                        row = part.rows[i]
                        assert annotation_record(restored, row) == annotation_record(original, row)
            val = reader("visdrone2019", "val", name, overlay, dataset_root(overlay))
            image, target, meta = next(iter(DataLoader(Subset(val, [0]), collate_fn=detection_collate)))
            assert image[0].shape[-1] == meta[0]["image"]["width"]
            assert len(target[0]["boxes"]) == len(meta[0]["annotations"]["positive_annotations"])

        class EmptyPredictions(torch.nn.Module):
            def forward(self, images):
                return [dict(boxes=torch.empty(0, 4), labels=torch.empty(0, dtype=torch.long),
                             scores=torch.empty(0)) for _ in images]

        name = "ssd300_vgg16"
        val = reader("visdrone2019", "val", name, overlay, dataset_root(overlay))
        key, record = validate_item(EmptyPredictions(), name, val[0], load_config(name), torch.device("cpu"))
        assert evaluate({key: record}, .25)["all"]["images"] == 1
        print("PASS: owner mount, first-member-only failure reproduction, restore, rerun, "
              "full verify (86,443 JPEG SHA-256), four readers/DataLoaders and P05 evaluator", flush=True)

        encoded = patch / "visdrone2019-val.jsonl.b64"
        with encoded.open("r+b") as stream:
            char = stream.read(1)
            stream.seek(0)
            stream.write(b"A" if char != b"A" else b"B")
        try:
            exec(cell, scope)
        except ValueError as error:
            assert "Restored annotation SHA-256" in str(error), str(error)
        else:
            raise AssertionError("Corrupted patch accepted")
        assert release_files(overlay) == locked
        print("PASS: same-length Base64 corruption rejected, last good overlay intact", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("references", type=Path)
    args = parser.parse_args()
    check(args.stage, args.references)
