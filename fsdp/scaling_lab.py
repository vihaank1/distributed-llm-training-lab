import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint

from model import TinyGPT


class Recompute(torch.nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block=block

    def forward(self, x):
        return checkpoint(self.block, x, use_reentrant=False)
    

def loss_on(model, tokens):
    logits=model(tokens[:, :-1])
    return F.cross_entropy(logits.flatten(0,1), tokens[:, 1:].reshape(-1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("cpu-check", "ddp", "fsdp"))
    p.add_argument("--cpu", action="store_true", help="Run a distributed gradient check with Gloo")
    p.add_argument("--checkpoint", action="store_true")
    p.add_argument("--batch-per-rank", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or a.batch_per_rank < 1:
        p.error("Choose a fresh output file and a positive batch size.")
    distributed = a.mode != "cpu-check"
    gpu = distributed and not a.cpu
    if gpu and (torch.cuda.device_count() < 2 or not dist.is_nccl_available()):
        p.error("GPU modes require two visible NVIDIA GPUs and NCCL.")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    rank, world = 0, 1
    device=torch.device('cpu')
    if gpu:
        device=torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_deevice=device
    if distributed:
        dist.init_process_group('nccl' if gpu else 'gloo')
        rank, world=dist.get_rank(), dist.get_world_size()
    try:
        if distributed and world != 2:
            raise ValueError('Use two workers')
        model=TinyGPT(vocab_size=94, block_size=128, embedding_size=128,
                      num_heads=4, num_layers=4, dropout=0.0)
        ref=copy.deepcopy(model)
        count=a.batch_per_rank
        tokens=torch.randint(94, (world * count, 129),
                                generator=torch.Generator().manual_seed(43))
        local=tokens[rank*count: (rank+1)*count].to(device)
        if a.checkpoint or not distributed:
            for i, block in enumerate(model.blocks):
                model.blocks[i]=Recompute(block)
        model.to(device)
        if a.mode == 'fsdp':
            from torch.distributed.fsdp import fully_shard
            from torch.distributed.device_mesh import init_device_mesh
            mesh=init_device_mesh(device.type, (world,))
            for block in model.blocks:
                fully_shard(block, mesh=mesh, reshard_after_forward=True)
            fully_shard(model, mesh=mesh, reshard_after_forward=True)
        elif a.mode == "ddp":
            model = DDP(model, device_ids=[device.index] if gpu else None)
        global_params = sum(p.numel() for p in ref.parameters())
        local_params = (sum(p.to_local().numel() for p in model.parameters())
                        if a.mode == "fsdp" else global_params)
        if a.mode == "fsdp":
            shard_total = torch.tensor(local_params, device=device)
            dist.all_reduce(shard_total)
            assert local_params < global_params and shard_total.item() == global_params
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, foreach=False)

        # reference lives on CPU to keep it out of CUDA memory measurements
        loss_on(ref, tokens).backward()
        loss_on(model, local).backward()
        largest = 0.0
        ref_params = dict(ref.named_parameters())
        checked = set()
        for name, param in model.named_parameters():
            key = name.removeprefix("module.").replace(".block.", ".")
            grad = param.grad
            if a.mode == "fsdp":
                grad = grad.full_tensor()
            actual = grad.detach().cpu()
            expected = ref_params[key].grad
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
            largest = max(largest, (actual - expected).abs().max().item())
            checked.add(key)
        assert checked == set(ref_params)
        del grad, actual, ref_params, expected, ref
        result = dict(mode=a.mode, gradient_check="PASS", max_abs_grad_error=largest,
                      device=device.type, checkpoint=a.checkpoint or not distributed, torch=str(torch.__version__),
                      world_size=world, batch_per_rank=count, sequence_length=128,
                      global_parameters=global_params, rank0_parameter_elements=local_params,
                      dtype="float32", global_tokens_per_step=128*count*world)
        if gpu:
            def update():
                opt.zero_grad(set_to_none=True)
                loss = loss_on(model, local)
                loss.backward()
                opt.step()
                return loss.detach()

            opt.step()
            for _ in range(5):
                update()
            torch.cuda.synchronize()
            dist.barrier()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for _ in range(20):
                last = update()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated() / 2**20
            assert math.isfinite(last.item())
            metrics = torch.tensor([elapsed, peak, largest], dtype=torch.float64, device=device)
            dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
            seconds, peak, largest = metrics.tolist()
            result.update(gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                          measured_steps=20, peak_allocated_MiB=peak,
                          ms_per_step=1000*seconds/20,
                          tokens_per_second=20*count*world*128/seconds,
                          max_abs_grad_error=largest)
        if rank == 0:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            with a.out.open("x") as f:
                json.dump(result, f, indent=2)
            print(json.dumps(result, indent=2))
    finally:
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()


