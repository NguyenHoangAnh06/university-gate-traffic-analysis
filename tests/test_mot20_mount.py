"""Exercise the upload-format inputs using untouched copies of locally locked releases."""

import base64
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
from zipfile import ZipFile

import pytest
import torch

from kaggle_baselines.data import GROUPS, METADATA, RELEASE, selected_rows
from kaggle_baselines.models import load_config
from mot20_frcnn.data import Inputs, datasets, restore_p04
from mot20_frcnn.loss import MODEL
from mot20_frcnn.smoke import smoke


@pytest.mark.skipif(not (os.getenv("MOT20_REAL_PROJECT") and os.getenv("MOT20_REAL_ZIP")),
                    reason="requires the real P04 tree and verified MOT20 S5 ZIP")
def test_real_kaggle_mount_and_p04_patch_rejection(tmp_path):
    project = Path(os.environ["MOT20_REAL_PROJECT"])
    processed = project / "data/processed/detection"
    original, patch, mot = (tmp_path / name for name in ("p04-original", "patch", "mot20"))
    patch.mkdir()
    specs = {}
    lock = json.loads((processed / "build_manifest.json").read_text(encoding="utf-8"))["sha256"]
    for name in METADATA:
        dest = original / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not name.endswith(".gz"):
            shutil.copyfile(processed / name, dest)
            continue
        source, _, filename = name.split("/")
        filename = f"{source}-{filename.removesuffix('.gz')}.b64"
        specs[name] = dict(sha256=lock[name], bytes=(processed / name).stat().st_size, base64=filename)
        with (processed / name).open("rb") as inp, (patch / filename).open("wb") as out:
            for block in iter(lambda: inp.read(3 * 1024 * 1024), b""):
                out.write(base64.b64encode(block))
    (patch / "p04-annotation-patch-manifest.json").write_text(
        json.dumps(dict(release_sha256=RELEASE, files=specs)), encoding="utf-8")
    for source, split in GROUPS:
        row = selected_rows(processed, source, split)[0]
        image = project / row["source_image_path"]
        destination = original / "images" / source / split / PureWindowsPath(row["source_image_path"]).name
        destination.parent.mkdir(parents=True)
        shutil.copyfile(image, destination)
    with ZipFile(os.environ["MOT20_REAL_ZIP"]) as archive:
        archive.extractall(mot)
    inputs = Inputs.kaggle(original, patch, mot, tmp_path / "working")
    train, p04, mot_val, _, _ = datasets(inputs, load_config(MODEL))
    assert [len(dataset) for dataset in train.datasets] == [69437, 6458, 1144]
    assert [len(dataset) for dataset in p04.values()] == [10000, 548]
    assert len(mot_val) == 643
    result = smoke(inputs, torch.device("cpu"), rank=0, world=1, verify_only=True)
    assert result["status"] == "PASS" and result["train"] == 77039
    # Deliberately corrupt a test-only file. Even an existing valid overlay must reject this mount.
    bad = patch / specs["visdrone2019/annotations/val.jsonl.gz"]["base64"]
    with bad.open("r+b") as stream:
        stream.write(b"!")
    with pytest.raises(ValueError):
        restore_p04(original, patch, inputs.p04_processed)
