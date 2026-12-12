import hashlib
from pathlib import Path

import pytest
import torch
from torch import nn
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign

from detection_data.dataset import detection_collate
from kaggle_baselines.ignore import IgnoreRoIHeads, IgnoreRPN
from mot20_frcnn.loss import PositiveOnlyRoIHeads, PositiveOnlyRPN, prepare_batch, training_loss
from mot20_frcnn.pipeline import rank_batches, update_group, validate_sources


def sample(source, *, empty=False, split="train"):
    image = torch.full((3, 64, 64), 0.45)
    boxes = torch.tensor([[2., 2., 14., 18.]]) if not empty else torch.empty(0, 4)
    labels = torch.ones(len(boxes), dtype=torch.long)
    regions = [{"bbox_xyxy": [1., 1., 37., 38.]}] if source != "bdd100k" else []
    target = dict(boxes=boxes, labels=labels, image_id=torch.tensor(1))
    meta = dict(image=dict(dataset=source, split=split, image_id=source, annotated_class_ids=[0]),
                annotations=dict(ignore_regions=regions, positive_annotations=[{"class_id": 0}] * len(boxes)))
    return image, target, meta


def batch(*items):
    return detection_collate([sample(item) if isinstance(item, str) else item for item in items])


def tiny_model(partial=True):
    backbone = nn.Conv2d(3, 8, 3, stride=2, padding=1)
    backbone.out_channels = 8
    model = FasterRCNN(backbone, num_classes=6, min_size=64, max_size=64,
                       rpn_anchor_generator=AnchorGenerator(((8, 16, 24),), ((0.5, 1.0, 2.0),)),
                       box_roi_pool=MultiScaleRoIAlign(["0"], 2, 2),
                       rpn_pre_nms_top_n_train=30, rpn_post_nms_top_n_train=15,
                       rpn_pre_nms_top_n_test=20, rpn_post_nms_top_n_test=10,
                       box_batch_size_per_image=16, rpn_batch_size_per_image=32)
    from p05.model import IgnoreTransform
    model.transform = IgnoreTransform(model.transform, "IG03")
    model.rpn.__class__ = PositiveOnlyRPN if partial else IgnoreRPN
    model.roi_heads.__class__ = PositiveOnlyRoIHeads if partial else IgnoreRoIHeads
    return model


def candidates():
    return torch.tensor([[2., 2., 14., 18.], [22., 23., 28., 29.], [40., 40., 52., 52.]])


@pytest.mark.parametrize("no_positive", [False, True])
def test_rpn_sample_gradients_and_normalizer(no_positive):
    model = tiny_model()
    samples = (sample("mot20", empty=True),) if no_positive else ("bdd100k", "visdrone2019", "mot20")
    _, targets = prepare_batch(batch(*samples), torch.device("cpu"))
    n = len(targets)
    anchors = [candidates() for _ in targets]
    labels, _ = model.rpn.assign_targets_to_anchors(anchors, targets)
    logits = torch.zeros(n, 3, requires_grad=True)
    deltas = torch.full((3 * n, 4), .05, requires_grad=True)
    obj, reg = model.rpn.compute_loss(logits, deltas, labels, [torch.zeros_like(row) for row in anchors])
    (obj + reg).backward()
    torch.testing.assert_close(logits.grad, torch.zeros((1, 3)) if no_positive else
                               torch.tensor([[-.5, .5, .5], [-.5, 0., .5], [-.5, 0., 0.]]) / 9)
    expected_reg = torch.zeros_like(deltas)
    if not no_positive:
        expected_reg[::3] = .05 / (1 / 9) / 9
    torch.testing.assert_close(deltas.grad, expected_reg)
    assert torch.isfinite(obj) and torch.isfinite(reg)


class IndexedPool(nn.Module):
    """Give each proposal an independent logit/regression row, including excluded rows."""
    def __init__(self, count):
        super().__init__()
        self.values = nn.Parameter(torch.zeros(count, 3, 30))

    def forward(self, features, proposals, shapes):
        rows = [torch.bucketize(boxes[:, 0].contiguous(), boxes.new_tensor([15., 35.])) for boxes in proposals]
        return torch.cat([self.values[i, indices] for i, indices in enumerate(rows)])


class SplitPredictor(nn.Module):
    def forward(self, pooled):
        return pooled[:, :6], pooled[:, 6:]


@pytest.mark.parametrize("no_positive", [False, True])
def test_roi_sample_gradients_and_normalizer(no_positive):
    model = tiny_model()
    samples = (sample("mot20", empty=True),) if no_positive else ("bdd100k", "visdrone2019", "mot20")
    _, targets = prepare_batch(batch(*samples), torch.device("cpu"))
    pool = IndexedPool(len(targets))
    roi = model.roi_heads
    roi.box_roi_pool, roi.box_head, roi.box_predictor = pool, nn.Identity(), SplitPredictor()
    with torch.no_grad():
        pool.values[:, :, 6:] = .05
    _, losses = roi({}, [candidates()[1:] for _ in targets], [(64, 64)] * len(targets), targets)
    sum(losses.values()).backward()
    assert all(torch.isfinite(loss) for loss in losses.values())
    expected = torch.zeros_like(pool.values)
    if not no_positive:
        expected[:, 0, :6] = 1 / 6
        expected[:, 0, 1] -= 1
        expected[:, 0, 10:14] = .05 / (1 / 9)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            expected[i, j, :6] = 1 / 6
            expected[i, j, 0] -= 1
        expected /= 9
    torch.testing.assert_close(pool.values.grad, expected)


def test_exact_p04_losses_gradients_and_rng():
    torch.manual_seed(17)
    old, new = tiny_model(False), tiny_model(True)
    new.load_state_dict(old.state_dict())
    inputs = batch("bdd100k", "visdrone2019")
    finals = []
    for model in (old, new):
        torch.manual_seed(197)
        images, targets = prepare_batch(inputs, torch.device("cpu"))
        result = model(images, targets)
        sum(result.values()).backward()
        finals.append((result, [p.grad for p in model.parameters()], torch.get_rng_state()))
    torch.testing.assert_close(*finals, atol=0, rtol=0)


def test_mixed_and_empty_faster_rcnn_backward():
    model = tiny_model()
    mixed = batch("bdd100k", "visdrone2019", "mot20")
    for data, empty in ((mixed, False), (batch(sample("mot20", empty=True)), True)):
        model.zero_grad(set_to_none=True)
        images, targets = prepare_batch(data, torch.device("cpu"))
        losses = model(images, targets)
        sum(losses.values()).backward()
        assert all(torch.isfinite(value) for value in losses.values())
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        if empty:
            assert all(loss.item() == 0 for loss in losses.values())
            assert all(torch.count_nonzero(p.grad) == 0 for p in model.parameters())


def test_validation_keeps_vehicle_predictions_out_of_mot20_metrics(tmp_path):
    class Detector(nn.Module):
        def forward(self, images):
            return [dict(boxes=candidates()[:2], labels=torch.tensor([1, 3]), scores=torch.tensor([.9, .99]))
                    for image in images]

    sources = {source: [sample(source, empty=True, split="val")] for source in ("bdd100k", "visdrone2019")}
    for records in sources.values():
        records[0][1].update(boxes=candidates()[2:], labels=torch.tensor([1]))
    result = validate_sources(Detector(), sources, [sample("mot20", split="val")], {"workers": 0},
                              torch.device("cpu"), tmp_path, lambda margin=0: False)
    assert result["mean_mAP50_95"] == 0
    assert result["mot20"]["AP50_95"] == 1.0 and result["mot20"]["FP"] == 0
    assert result["p04"]["bdd100k"]["FP"] == 2


@pytest.mark.parametrize("size, expected_tail", [(77039, (8, 7)), (75895, (4, 3))])
def test_ddp_tail_uses_every_item_once_and_preserves_resume_order(size, expected_tail):
    data = range(size)
    config = {"seed": 42, "workers": 0}
    loaders = [rank_batches(data, config, 0, 0, rank, 2) for rank in (0, 1)]
    indices = [loader.sampler for loader in loaders]
    assert sorted(indices[0] + indices[1]) == list(data)
    assert tuple(len(index) % 8 or 8 for index in indices) == expected_tail
    for rank in (0, 1):
        assert rank_batches(data, config, 0, 32, rank, 2).sampler == indices[rank][16:]


def ddp_worker(rank, rendezvous, output):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from datetime import timedelta
    from kaggle_baselines.amp_recovery import NonfiniteGroup

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        model = DistributedDataParallel(tiny_model())
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        scaler = torch.amp.GradScaler("cpu", init_scale=8)
        seen = []
        events = []
        fixture = batch("bdd100k", "visdrone2019") if rank == 0 else batch(sample("mot20", empty=True))
        first = next(model.parameters())

        def overflow_once(grad):
            seen.append(True)
            if rank == 0 and len(seen) == 1:
                return torch.full_like(grad, float("inf"))
            return grad

        hook = first.register_hook(overflow_once)
        before = first.detach().clone()
        second = batch("mot20") if rank == 0 else fixture
        for _ in range(2):
            losses = update_group(model, optimizer, scaler, (fixture, second), {"horizontal_flip": 0},
                                  torch.device("cpu"), "fp32", lambda kind, **kw: events.append(kind))
            assert all(torch.isfinite(torch.tensor(losses)))
        hook.remove()
        assert not torch.equal(first, before)
        assert events[:3] == ["amp_overflow", "amp_retry", "amp_recovered"]
        assert scaler.get_scale() == 4
        digest = hashlib.sha256()
        for value in model.module.state_dict().values():
            digest.update(value.detach().numpy().tobytes())
        (Path(output) / f"rank{rank}.txt").write_text(digest.hexdigest(), encoding="utf-8")

        linear = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(linear.weight)
        weighted = DistributedDataParallel(linear)
        weighted_optimizer = torch.optim.SGD(weighted.parameters(), lr=.1)
        raw_targets = torch.tensor([[1.], [3.]]) if rank == 0 else torch.tensor([[5.]])
        weighted_batch = (torch.ones_like(raw_targets), raw_targets)

        def mean_loss(ddp, inputs, config, device):
            return (ddp(inputs[0]) - inputs[1]).square().mean()

        update_group(weighted, weighted_optimizer, torch.amp.GradScaler("cpu", enabled=False),
                     (weighted_batch,), {}, torch.device("cpu"), "fp32", lambda *a, **kw: None,
                     loss_fn=mean_loss)
        torch.testing.assert_close(linear.weight, torch.tensor([[.6]]))

        def invalid_forward(ddp, batch_data, config, device):
            value = training_loss(ddp, batch_data, config, device)
            return value if rank else value * float("nan")

        with pytest.raises(NonfiniteGroup, match="nonfinite_forward_loss"):
            update_group(model, optimizer, scaler, (fixture,), {"horizontal_flip": 0}, torch.device("cpu"),
                         "fp32", lambda *a, **kw: None, loss_fn=invalid_forward)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo unavailable")
def test_ddp_empty_rank_and_amp_replay(tmp_path):
    import torch.multiprocessing as mp
    mp.spawn(ddp_worker, args=((tmp_path / "rendezvous").as_uri(), str(tmp_path)), nprocs=2, join=True)
    assert (tmp_path / "rank0.txt").read_bytes() == (tmp_path / "rank1.txt").read_bytes()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_fp16_mixed_update():
    from kaggle_baselines.models import load_config
    from mot20_frcnn.loss import MODEL, make_model
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    # Reduce only the smoke fixture's resize to fit a local laptop GPU.
    config = dict(load_config(MODEL), min_size=128, max_size=160)
    model = make_model(config, pretrained=False).to(device).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    data = batch("bdd100k", "visdrone2019", "mot20")
    before = model.roi_heads.box_predictor.cls_score.weight.detach().clone()
    result = update_group(model, optimizer, scaler, (data,), config, device, "fp16", lambda *a, **kw: None)
    assert model.roi_heads.box_predictor.cls_score.weight.ne(before).any()
    assert all(torch.isfinite(torch.tensor(result)))
