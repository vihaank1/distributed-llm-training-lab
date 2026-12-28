import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.profiler import ProfilerActivity, profile, record_function

from day2_check import loss_on
from model import TinyGPT


def main():
    local_rank=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device=torch.device("cuda", local_rank)
    dist.init_process_group('nccl')

    try:
        assert dist.get_world_size() == 2
        torch.manual_seed(42)
        model=TinyGPT(
            vocab_size=94, block_size=128, embedding_size=128,
            num_heads=4, num_layers=4, dropout=0.0,
        ).to(device)
        ddp=DDP(model, device_ids=[local_rank])
        optimizer=torch.optim.AdamW(ddp.parameters(), lr=0.001)

        # Each rank looks at 8 x 128 targets
        rng=torch.Generator().manual_seed(42+local_rank)
        tokens=torch.randint(94, (8,129), generator=rng).to(device)
        x, y = tokens[:, :-1], tokens[:, 1:]

        def step():
            optimizer.zero_grad(set_to_none=True)
            with record_function("forward_and_loss"):
                loss=loss_on(ddp,x,y)
            with record_function("backward"):
                loss.backward()
            with record_function('optimizer_step'):
                optimizer.step()

        for _ in range(5):
            step()
        torch.cuda.synchronize()
        dist.barrier()

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(3):
                step()
            torch.cuda.synchronize()

        out=Path('profiling/traces')
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"day3_rank{local_rank}.json"
        prof.export_chrome_trace(str(path))
        print(f"Saved {path}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

