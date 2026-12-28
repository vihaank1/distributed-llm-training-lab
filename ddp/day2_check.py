import copy
import json
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from model import TinyGPT
from train import ROOT, get_batch

def loss_on(model, x, y):
    logits=model(x)
    return F.cross_entropy(logits.flatten(0,1), y.flatten)

def main():
    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        assert dist.get_world_size() == 2, "Launch with exactly two processes."
        torch.manual_seed(42)

        train_text = (ROOT / "data/train.txt").read_text(encoding="utf-8")
        val_text = (ROOT / "data/val_fixed.txt").read_text(encoding="utf-8")
        vocab = {c: i for i, c in enumerate(sorted(set(train_text + val_text)))}
        source = torch.tensor([vocab[c] for c in train_text])

        # Both processes reconstruct the identical global batch.
        rng = torch.Generator().manual_seed(43)
        x, y = get_batch(source, block_size=128, batch_size=16, generator=rng)

        model = TinyGPT(
            vocab_size=len(vocab), block_size=128, embedding_size=128,
            num_heads=4, num_layers=4, dropout=0.0,
        ).double()
        ddp = DDP(model)
        reference = copy.deepcopy(ddp.module)

        ref_opt = torch.optim.AdamW(reference.parameters(), lr=0.001, weight_decay=0.01)
        ddp_opt = torch.optim.AdamW(ddp.parameters(), lr=0.001, weight_decay=0.01)

        # Reference: every target contributes to one full-batch mean.
        loss_on(reference, x, y).backward()

        # DDP: each rank contributes its own eight sequences.
        local_x = x.chunk(2)[rank]
        local_y = y.chunk(2)[rank]
        loss_on(ddp, local_x, local_y).backward()

        max_grad_diff = 0.0
        for expected, actual in zip(reference.parameters(), ddp.module.parameters()):
            torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-8, atol=1e-10)
            diff = (actual.grad - expected.grad).abs().max().item()
            max_grad_diff = max(max_grad_diff, diff)

        ref_opt.step()
        ddp_opt.step()

        max_weight_diff = 0.0
        with torch.no_grad():
            for expected, actual in zip(reference.parameters(), ddp.module.parameters()):
                torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-10)
                max_weight_diff = max(max_weight_diff, (actual - expected).abs().max().item())

        # Report the worst difference observed on either rank.
        errors = torch.tensor([max_grad_diff, max_weight_diff], dtype=torch.float64)
        dist.all_reduce(errors, op=dist.ReduceOp.MAX)

        if rank == 0:
            result = {
                "check": "PASS",
                "backend": "gloo",
                "device": "cpu",
                "dtype": "float64",
                "world_size": 2,
                "global_tokens": y.numel(),
                "tokens_per_rank": local_y.numel(),
                "max_gradient_difference": errors[0].item(),
                "max_weight_difference": errors[1].item(),
            }
            path = Path("benchmarks/day2_ddp_cpu.json")
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(result, indent=2), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()