'''Matched 1- or 2-GPU DDP scaling trial. --batch is per GPU.'''
import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from model import TinyGPT


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch",type=int,required=True)
    a=p.parse_args()
    if a.out.exists() or a.batch < 1:
        p.error("Use a fresh output & a positive batch size.")
    if not torch.cuda.is_available():
        p.error("Run on an NVIDIA host.")
    world=int(os.environ.get("WORLD_SIZE", "1"))
    rank=int(os.environ.get("LOCAL_RANK", "0"))
    device=torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl')
    try:
        torch.manual_seed(42)
        torch.set_float32_matmul_precision('highest')
        model=TinyGPT(94,128,128,4,4,0.0).to(device)
        if world > 1:
            model=DDP(model,device_ids=[rank])
        opt=torch.optim.AdamW(model.parameters(),lr=0.001,foreach=False)
        g=torch.Generator().manual_seed(43)
        batches = [torch.randint(94,(world*a.batch,129),generator=g).chunk(world)[rank].to(device)
                   for _ in range(25)]
        def step(tokens):
            opt.zero_grad(set_to_none=True)
            logits=model(tokens[:,:-1])
            loss=F.cross_entropy(logits.flatten(0,1), tokens[:,1:].reshape(-1))
            loss.backward()
            opt.step()
            return loss.detach()
        for tokens in batches[:5]:
            step(tokens)
        if world > 1:
            dist.barrier()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        for tokens in batches[5:]:
            last = step(tokens)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-t
        stats=torch.tensor([elapsed, torch.cuda.max_memory_allocated()/2**20],
                           device=device,dtype=torch.float64)
        assert math.isfinite(last.item())
        if world > 1:
            dist.all_reduce(stats,op=dist.ReduceOP.MAX)
        seconds,peak=stats.tolist()
        if rank == 0:
            result = dict(world=world, batch_per_gpu=a.batch, gpu=torch.cuda.get_device_name(device),
                          torch=str(torch.__version__), cuda=torch.version.cuda,
                          warmup=5, measured_steps=20, global_tokens_per_step=world*a.batch*128,
                          tokens_per_sec=world*a.batch*128*20/seconds,
                          ms_per_step=seconds*50, peak_MiB=peak)
            a.out.parent.mkdir(exist_ok=True,parents=True)
            with a.out.open("x") as f:
                json.dump(result,f,indent=2)
            print(json.dumps(result,indent=2))
    finally:
        if world > 1:
            dist.destroy_process_group()

if __name__=="__main__":
    main() 
           


