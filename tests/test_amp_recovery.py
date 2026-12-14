"""Real GradScaler and replay tests. Run CUDA probe explicitly with --cuda."""
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from kaggle_baselines.amp_recovery import MAX_OVERFLOW_RETRIES, NonfiniteGroup, train_update_group
from kaggle_baselines.runtime import load, rng_state, seed_everything
from kaggle_baselines.train import newest_checkpoint, run

CPU = torch.device("cpu")
SCALER = torch.amp.GradScaler


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1, bias=False)
        self.register_buffer("seen", torch.zeros((), dtype=torch.int64))

    def forward(self, values):
        self.seen.add_(len(values))
        return self.linear(values)


def batches(device):
    return tuple((torch.ones((1, 1), device=device), torch.tensor([i]), [str(i)]) for i in range(2))


def probe_fp16(device):
    """Exercise real autocast FP16 overflow in Linear backward and real GradScaler."""
    device = torch.device(device)
    executions, logs, results = [], [], []
    for scale in (32768.0, 8192.0):
        seed_everything(42, device)
        model = TinyModel().to(device)
        before = model.linear.weight.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9)
        scaler = SCALER(device.type, init_scale=scale)
        expected_initial = rng_state(device)
        seen = []

        def loss(batch):
            assert torch.equal(model.linear.weight.detach(), before)
            seen.append((batch[2][0], int(model.seen), random.random(), float(np.random.rand()),
                         float(torch.rand((), device=device))))
            activation = model(batch[0])
            assert activation.dtype == torch.float16
            return activation.float().sum() * 8

        def log(event, **values):
            logs.append(dict(event=event, **values))
            if event == "amp_overflow":
                assert torch.equal(model.linear.weight.detach(), before)
                assert not optimizer.state

        loss_sum, norm, final_scale = train_update_group(
            model, optimizer, scaler, batches(device), loss, device, "fp16", log,
        )
        assert model.seen.item() == 2 and optimizer.state
        assert model.linear.weight.grad is None
        assert not torch.equal(model.linear.weight.detach(), before)
        executions.append(seen)
        results.append((model.state_dict(), optimizer.state_dict(), loss_sum, norm, final_scale))
        if device.type == "cuda":
            assert not torch.equal(expected_initial["cuda"], rng_state(device)["cuda"])
    assert executions[0] == executions[1] * 3
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
    assert [event["scale_after"] for event in logs if event["event"] == "amp_overflow"] == [16384., 8192.]
    assert [event["event"] for event in logs] == [
        "amp_overflow", "amp_retry", "amp_overflow", "amp_retry", "amp_recovered",
    ]
    return dict(device=str(device), status="PASS", events=logs)


class BackwardNaN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.clone()

    @staticmethod
    def backward(ctx, gradient):
        return torch.full_like(gradient, float("nan"))


class Fixture(Dataset):
    def __len__(self):
        return 5

    def __getitem__(self, index):
        return torch.ones(1), index, f"image-{index}"


class AmpRecovery(unittest.TestCase):
    def test_fp16_replay_and_growth_tracker(self):
        probe_fp16(CPU)
        model = TinyModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        scaler = SCALER("cpu", init_scale=32768., growth_interval=2)
        state = scaler.state_dict()
        state["_growth_tracker"] = 1
        scaler.load_state_dict(state)
        train_update_group(model, optimizer, scaler, batches(CPU),
                           lambda batch: model(batch[0]).float().sum() * 8, CPU, "fp16",
                           lambda *a, **k: None)
        self.assertEqual(scaler.get_scale(), 8192.)
        self.assertEqual(scaler.state_dict()["_growth_tracker"], 1)

    def test_finite_update_matches_original_amp_sequence(self):
        seed_everything(42, CPU)
        expected = TinyModel()
        actual = TinyModel()
        actual.load_state_dict(expected.state_dict())
        stock = torch.optim.SGD(expected.parameters(), lr=.01, momentum=.9)
        optimizer = torch.optim.SGD(actual.parameters(), lr=.01, momentum=.9)
        original_scaler = SCALER("cpu", init_scale=1024)
        scaler = SCALER("cpu", init_scale=1024)
        loss_sum = 0.0
        for item in batches(CPU):
            with torch.autocast("cpu", dtype=torch.float16):
                loss = expected(item[0]).float().sum() * 8
            loss_sum += loss.item()
            original_scaler.scale(loss / 2).backward()
        original_scaler.unscale_(stock)
        original_scaler.step(stock)
        original_scaler.update()
        result = train_update_group(actual, optimizer, scaler, batches(CPU),
                                    lambda batch: actual(batch[0]).float().sum() * 8,
                                    CPU, "fp16", lambda *args, **kwargs: self.fail(args))
        self.assertEqual(result[0], loss_sum)
        torch.testing.assert_close(actual.state_dict(), expected.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(optimizer.state_dict(), stock.state_dict(), rtol=0, atol=0)
        self.assertEqual(scaler.state_dict(), original_scaler.state_dict())

    def test_fatal_forward_nan_and_finite_gradient_norm_failure(self):
        for expected in ("nonfinite_forward_loss", "nonfinite_norm_with_finite_gradients"):
            model = TinyModel()
            optimizer = torch.optim.SGD(model.parameters(), lr=.01)
            scaler = SCALER("cpu", init_scale=1024)
            logs = []
            with patch("kaggle_baselines.amp_recovery.tensor_norm", return_value=torch.tensor(float("inf"))):
                with self.assertRaisesRegex(NonfiniteGroup, expected):
                    train_update_group(model, optimizer, scaler, batches(CPU),
                                       lambda batch: model(batch[0]).float().sum() * (
                                           float("nan") if expected == "nonfinite_forward_loss" else 1.0),
                                       CPU, "fp16", lambda event, **kwargs: logs.append(event))
            self.assertEqual(logs, ["amp_stop"])
            self.assertEqual(scaler.get_scale(), 1024)
            self.assertEqual(model.seen.item(), 0)
            self.assertFalse(optimizer.state)

    def test_persistent_nan_has_a_limit_and_bf16_does_not_retry(self):
        for precision in ("fp16", "bf16"):
            model = TinyModel()
            initial = model.linear.weight.detach().clone()
            optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9)
            scaler = SCALER("cpu", init_scale=32768, enabled=precision == "fp16")
            logs = []
            expected = "fp16_retries_exhausted" if scaler.is_enabled() else "nonfinite_gradients_without_scaler"
            with self.assertRaisesRegex(NonfiniteGroup, expected):
                train_update_group(model, optimizer, scaler, batches(CPU),
                                   lambda batch: BackwardNaN.apply(model(batch[0])).float().sum(),
                                   CPU, precision, lambda event, **kwargs: logs.append(event))
            torch.testing.assert_close(model.linear.weight, initial, rtol=0, atol=0)
            self.assertFalse(optimizer.state)
            self.assertIsNone(model.linear.weight.grad)
            self.assertEqual(logs.count("amp_retry"), MAX_OVERFLOW_RETRIES if precision == "fp16" else 0)
            if precision == "fp16":
                self.assertEqual(model.seen.item(), 0)
                self.assertEqual(scaler.get_scale(), 512.)

    def test_training_checkpoint_counts_and_resume(self):
        config = dict(seed=42, epochs=1, batch_size=1, accumulation=2, learning_rate=.001,
                      weight_decay=0., momentum=.9, warmup_updates=0, lr_min_factor=.01,
                      checkpoint_every_updates=1, log_every_updates=1, workers=0, metric_reserve_seconds=0)
        args = ("sliding_window", config, None, None)
        kwargs = dict(precision="fp16", device=CPU, pretrained=False, session_minutes=None)
        metrics = dict(bdd100k=dict(mAP50_95=.25), visdrone2019=dict(mAP50_95=.5))

        def validation(model, name, val, config, device, stage, expired, **other):
            stage.mkdir(parents=True, exist_ok=True)
            return metrics

        status = {"stop": False, "initial_scale": 32768.}

        def loss(model, name, batch, config, device):
            values = model(batch[0]).float()
            if status["stop"]:
                values = BackwardNaN.apply(values)
            return values.sum() * 8

        def scaler_factory(device, **options):
            return SCALER(device, **dict(options, init_scale=status["initial_scale"]))

        with tempfile.TemporaryDirectory() as temp, \
             patch("kaggle_baselines.train.datasets", return_value=(Fixture(), {}, {})), \
             patch("kaggle_baselines.train.make_model", side_effect=lambda *a, **k: TinyModel()), \
             patch("kaggle_baselines.train.training_loss", side_effect=loss), \
             patch("kaggle_baselines.train.validate", side_effect=validation), \
             patch("kaggle_baselines.train.torch.amp.GradScaler", side_effect=scaler_factory):
            root = Path(temp)
            first, resumed, reference, stopped = (root / name for name in ("first", "resumed", "reference", "stopped"))
            run(*args, first, session_updates=1, **kwargs)
            saved = load(newest_checkpoint(first))
            self.assertEqual((saved["progress"]["cursor"], saved["progress"]["updates"]), (2, 1))
            self.assertEqual(saved["scheduler"]["last_epoch"], 1)
            self.assertEqual(saved["model"]["seen"].item(), 2)
            self.assertEqual(saved["progress"]["amp_recovery"], dict(overflows=2, retries=2, recovered_groups=1))
            logged = [json.loads(line) for line in (first / "events.jsonl").read_text().splitlines()]
            overflow = [row for row in logged if row["event"] == "amp_overflow"]
            self.assertEqual(len(overflow[0]["image_ids"]), 2)
            self.assertEqual(overflow[0]["image_ids"], overflow[1]["image_ids"])
            self.assertEqual(overflow[0]["target_update"], 1)

            run(*args, resumed, resume=newest_checkpoint(first), **kwargs)
            status["initial_scale"] = 1024.
            run(*args, reference, **kwargs)
            left = load(newest_checkpoint(resumed))
            right = load(newest_checkpoint(reference))
            for key in ("model", "optimizer", "scheduler"):
                torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
            self.assertEqual(left["progress"]["history"][0]["train_loss"], right["progress"]["history"][0]["train_loss"])
            self.assertEqual(left["progress"]["updates"], 3)
            self.assertEqual(left["model"]["seen"].item(), 5)

            status["stop"] = True
            with self.assertRaisesRegex(NonfiniteGroup, "fp16_retries_exhausted"):
                run(*args, stopped, resume=newest_checkpoint(first), **kwargs)
            failure = load(newest_checkpoint(stopped))
            self.assertEqual((failure["progress"]["cursor"], failure["progress"]["updates"]), (2, 1))
            for key in ("model", "optimizer", "scheduler"):
                torch.testing.assert_close(failure[key], saved[key], rtol=0, atol=0)
            self.assertEqual(failure["progress"]["loss_sum"], saved["progress"]["loss_sum"])
            self.assertEqual(failure["scaler"]["scale"], 128.)
            self.assertEqual(json.loads((stopped / "training_report.json").read_text())["status"], "stopped")


if __name__ == "__main__":
    if sys.argv[1:] == ["--cuda"]:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA probe requires a GPU")
        print(json.dumps(probe_fp16("cuda:0"), indent=2))
    else:
        unittest.main()
