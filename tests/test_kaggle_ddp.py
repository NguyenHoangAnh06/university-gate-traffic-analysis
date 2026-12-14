from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from kaggle_baselines import ddp


def test_sampler_preserves_all_images_and_resume():
    dataset = range(75_895)
    config = {"seed": 42, "workers": 0}
    ranks = [ddp.rank_loader(dataset, config, 0, 0, rank).sampler for rank in range(ddp.WORLD_SIZE)]
    assert sorted(ranks[0] + ranks[1]) == list(dataset)
    assert [len(indices) % 8 for indices in ranks] == [4, 3]
    for rank, indices in enumerate(ranks):
        resumed = ddp.rank_loader(dataset, config, 0, 32, rank)
        assert resumed.sampler == indices[16:]


def run_rank(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=45))
    try:
        device = torch.device("cpu")
        module = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.zeros_(module.weight)
        model = DistributedDataParallel(module)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scaler = torch.amp.GradScaler("cpu", init_scale=8)
        events = []

        def loss(detector, name, batch, config, device):
            inputs, targets = batch
            return (detector(inputs) - targets).square().mean()

        ddp.training_loss = loss
        calls = 0

        def overflow_once(gradient):
            nonlocal calls
            calls += 1
            if rank == 0 and calls == 1:
                return torch.full_like(gradient, float("inf"))
            return gradient

        hook = module.weight.register_hook(overflow_once)
        targets = torch.arange(1, 9).float().view(-1, 1) if rank == 0 else torch.arange(9, 17).float().view(-1, 1)
        batches = [(torch.ones_like(part), part) for part in targets.split(4)]
        _, _, _, size = ddp.update_group(model, "fcos_resnet50_fpn", optimizer, scaler, batches, {}, device,
                                         "fp32", lambda event, **fields: events.append(event))
        assert size == 16
        torch.testing.assert_close(module.weight, torch.tensor([[1.7]]))
        assert events == ["amp_overflow", "amp_retry", "amp_recovered"]
        hook.remove()

        torch.nn.init.zeros_(module.weight)
        tail = torch.arange(1, 5).float().view(-1, 1) if rank == 0 else torch.arange(5, 8).float().view(-1, 1)
        _, _, _, size = ddp.update_group(model, "fcos_resnet50_fpn", optimizer, scaler,
                                         [(torch.ones_like(tail), tail)], {}, device, "fp32",
                                         lambda *args, **kwargs: None)
        assert size == 7
        torch.testing.assert_close(module.weight, torch.tensor([[0.8]]))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_ddp_retry_and_uneven_last_batch(tmp_path):
    torch.multiprocessing.spawn(run_rank, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)
