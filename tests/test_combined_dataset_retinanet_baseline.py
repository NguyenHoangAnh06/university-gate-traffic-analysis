from types import SimpleNamespace

import pytest
import torch

from combined_dataset_retinanet_baseline.__main__ import configuration, fresh_progress
from combined_dataset_retinanet_baseline.data import datasets
from p05.pipeline import amp_setup, data_loader, ignore_boxes, optimizer_and_schedule, train_epoch


def test_natural_sampling_and_source_targets():
    config = configuration()
    train, val = datasets()
    assert len(train) == sum(config["train_images"].values()) == 75895
    assert tuple(map(len, train.datasets)) == (69437, 6458)
    assert {source: len(split) for source, split in val.items()} == config["val_images"]
    for source, part in zip(val, train.datasets, strict=True):
        index = 0
        while True:
            image, target, meta = part[index]
            if source == "bdd100k" or len(ignore_boxes(meta)):
                break
            index += 1
        assert meta["image"]["dataset"] == source
        assert tuple(image.shape[1:]) == (meta["image"]["height"], meta["image"]["width"])
        assert torch.all((0 <= target["labels"]) & (target["labels"] <= 4))
        assert torch.all(target["boxes"][:, 2:] > target["boxes"][:, :2])
        assert target["image_id"].item() == meta["image"]["numeric_image_id"]
        assert bool(len(ignore_boxes(meta))) == (source == "visdrone2019")
    device = torch.device("cpu")
    orders = [list(data_loader(train, config, seed, device, shuffle=True).sampler) for seed in (43, 44, 43)]
    assert orders[0] == orders[2] and orders[0] != orders[1]
    assert sorted(orders[0]) == list(range(len(train)))
    assert sorted(orders[1]) == list(range(len(train)))


class ToyRetinaNet(torch.nn.Module):
    def __init__(self, nan=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.))
        self.head = SimpleNamespace(anchor_counts=torch.zeros(4))
        self.transform = SimpleNamespace(pixel_counts=[])
        self.match_offload_images = 0
        self.nan = nan

    def forward(self, images, targets):
        value = images[0][0, 0, 0] * self.weight
        if self.nan:
            value *= float("nan")
        return {"classification": value, "bbox_regression": value * 2}


def fixture():
    rows = [(torch.tensor([[[float(i), 0.]]]), {"boxes": torch.empty((0, 4))},
             {"annotations": {"ignore_regions": []},
              "image": {"image_id": str(i), "dataset": "bdd100k" if i < 8 else "visdrone2019"}})
            for i in range(1, 10)]
    model = ToyRetinaNet()
    config = dict(configuration(), workers=0, amp="off", learning_rate=0, log_every_updates=2,
                  horizontal_flip=0, minimum_free_c_gib=0, minimum_free_d_gib=0)
    device = torch.device("cpu")
    optimizer, scheduler = optimizer_and_schedule(model, config, 6)
    log = []
    sink = SimpleNamespace(log=lambda event, **fields: log.append((event, fields)))
    return model, config, device, optimizer, scheduler, sink, data_loader(rows, config, 42, device), log


def test_loss_window_spans_epochs_and_final_group_is_normalized():
    model, config, device, optimizer, scheduler, sink, loader, log = fixture()
    amp = amp_setup(config, device)
    progress = fresh_progress()
    updates = 0
    for epoch in (1, 2):
        updates, stats = train_epoch(model, loader, optimizer, scheduler, config, device, amp,
                                     sink, epoch, updates, progress=progress)
        assert stats["source_images"] == {"bdd100k": 7, "visdrone2019": 2}
        assert stats["total_loss"] == 15
    points = [row for event, row in log if event == "update"]
    assert updates == 6
    assert [row["interval_images"] for row in points] == [8, 5, 5]
    assert [row["classification_loss"] for row in points] == [4.5, 3.8, 7.0]
    assert [row["regression_loss"] for row in points] == [9., 7.6, 14.]
    assert points[-1]["gradient_norm"] == pytest.approx(27)
    assert progress == fresh_progress()


def test_stops_on_nonfinite_loss():
    model, config, device, optimizer, scheduler, sink, loader, log = fixture()
    model.nan = True
    with pytest.raises(FloatingPointError, match="Non-finite training loss"):
        train_epoch(model, loader, optimizer, scheduler, config, device, amp_setup(config, device),
                    sink, 1, 0, progress=fresh_progress())
    assert log[0][0] == "nonfinite_loss"
