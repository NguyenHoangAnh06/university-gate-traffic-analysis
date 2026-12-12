"""Compare archived V1 mid-epoch state with V2 migration and resume."""
from pathlib import Path
import tempfile
import types
from unittest.mock import patch
from zipfile import ZipFile

import pytest
import torch

from kaggle_baselines import train
from kaggle_baselines.runtime import load, save
from kaggle_baselines.migration.migrate_m02 import (
    PINS, assert_exact, digest, migrate_output, migrate_state, verify_source,
)
from test_amp_recovery import Fixture, TinyModel

STAGE = Path("D:/kaggle-baseline-staging")


def test_real_source_pins_and_migration_resume():
    archives = {"v1": STAGE / "detection-training.zip", "v2": STAGE / "detection-training-amp-recovery.zip"}
    if not all(path.is_file() for path in archives.values()):
        pytest.skip(" requires the two original source archives")
    cpu = torch.device("cpu")
    config = dict(seed=42, epochs=1, batch_size=1, accumulation=2, learning_rate=.001,
                  weight_decay=0., momentum=.9, warmup_updates=0, lr_min_factor=.01,
                  checkpoint_every_updates=1, log_every_updates=1, workers=0, metric_reserve_seconds=0)
    fixture = (Fixture(), {}, {})
    old = types.ModuleType("archived_v1_trainer")

    def validation(model, name, val, config, device, stage, expired, **other):
        stage.mkdir(parents=True, exist_ok=True)
        return dict(bdd100k=dict(mAP50_95=.25), visdrone2019=dict(mAP50_95=.5))

    def loss(model, name, batch, config, device):
        random_offset = torch.rand(()) * .1
        return model(torch.stack(batch[0]) + random_offset).float().sum()

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for version, path in archives.items():
            assert digest(path) == PINS[version]["archive_sha256"]
            with ZipFile(path) as z:
                z.extractall(root / version, PINS[version]["files"])
                if version == "v1":
                    exec(compile(z.read("kaggle_baselines/train.py"), str(path), "exec"), vars(old))
            assert verify_source(root / version, version) == PINS[version]["code_sha256"]
        broken = root / "v1" / "kaggle_baselines/train.py"
        with broken.open("ab") as f:
            f.write(b"\n# modified\n")
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            verify_source(root / "v1", "v1")

        v1id = dict(train.identity("ssd300_vgg16", config, "fp16", cpu),
                    code=PINS["v1"]["code_sha256"], weights_sha256=None)
        v2id = dict(train.identity("ssd300_vgg16", config, "fp16", cpu), weights_sha256=None)
        args = ("ssd300_vgg16", config, None, None)
        kwargs = dict(precision="fp16", device=cpu, session_minutes=None)
        with patch.multiple(old, identity=lambda *a: dict(v1id), datasets=lambda *a: fixture,
                            make_model=lambda *a, **k: TinyModel(), training_loss=loss, validate=validation):
            old.run(*args, root / "original", session_updates=1, **kwargs)
            old.run(*args, root / "uninterrupted", **kwargs)

        original_path = root / "original" / "latest.pt"
        baseline_sha = digest(original_path)
        state = load(original_path)
        bad_identity = dict(state, identity=dict(v1id, torch="wrong"))
        with pytest.raises(ValueError, match="identity"):
            migrate_state(bad_identity, v1id, v2id, len(fixture[0]))
        with pytest.raises(ValueError, match="only"):
            migrate_state(state, v1id, dict(v2id, precision="fp32"), len(fixture[0]))
        with pytest.raises(ValueError, match="before"):
            migrate_output(root / "original", root / "too_late", v1id, v2id, len(fixture[0]), failed_update=1)
        migrated, info = migrate_output(root / "original", root / "migrated", v1id, v2id,
                                        len(fixture[0]), failed_update=2)
        assert info["position"] == dict(epoch=0, cursor=2, updates=1)
        converted = load(migrated)
        prior = dict(converted, identity=state["identity"], progress=dict(converted["progress"]))
        prior["progress"].pop("amp_recovery")
        prior["progress"].pop("amp_event_count")
        assert_exact(prior, state)
        assert digest(original_path) == baseline_sha

        with patch.multiple(train, datasets=lambda *a: fixture, make_model=lambda *a, **k: TinyModel(),
                            training_loss=loss, validate=validation):
            result = train.run(*args, root / "resumed", resume=migrated, **kwargs)
        unbroken = load(root / "uninterrupted" / "latest.pt")
        resumed = load(root / "resumed" / "latest.pt")
        assert result["status"] == "complete"
        for key in ("model", "optimizer", "scheduler", "sampler", "rng", "scaler"):
            assert_exact(unbroken[key], resumed[key], key)
        assert unbroken["progress"]["history"][0]["train_loss"] == resumed["progress"]["history"][0]["train_loss"]

        # Put an older best and a complete validation history into a second V1 candidate.
        historical = dict(unbroken, sampler=dict(seed=42, epoch=1, cursor=0))
        historical["progress"]["run_id"] = state["progress"]["run_id"]
        save(root / "original" / "best.pt", historical)
        save(root / "original" / "latest.pt", historical)
        saved_best = digest(root / "original" / "best.pt")
        second, _ = migrate_output(root / "original", root / "with_best", v1id, v2id,
                                   len(fixture[0]), failed_update=4)
        assert digest(root / "original" / "best.pt") == saved_best
        assert_exact(historical["progress"]["history"], load(second)["progress"]["history"])
        assert (second.parent / "best.pt").is_file()
