import argparse
import hashlib
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from model import TinyGPT
from train import ROOT, get_batch

REV = "09e9edcc34dfe773c3075bfa00ffae2d64cb3571"
SEED, B, T = 42,16,128


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("mode", choices=["check", "bench"])
    args=parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output name to preserve the prev run")
    revision=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != REV or subprocess.check_output(['git', '-C', str(ROOT), "diff", "HEAD", "--", "model.py", "train.py", "data", "generate.py"]):
        parser.error("Use a clean Phase 1 checkout at the pinned revision.")
    cuda=args.device=='cuda'
    if cuda and not torch.cuda.is_available():
        parser.error('CUDA unavailable. Select a GPU runtime or use --device cpu for checks') 
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision('highest')
    train = (ROOT / 'data/train.txt').read_text(encoding='utf-8')
    val = (ROOT / 'data/val_fixed.txt').read_text(encoding="utf-8")
    vocab={c: i for i, c in enumerate(sorted(set(train+val)))} 
    source=torch.tensor([vocab[c] for c in train])
    config=dict(vocab_size=len(vocab), block_size=T, embedding_size=128, num_heads=4, num_layers=4, dropout=0.0)
    model=TinyGPT(**config).to(args.device).train()
    opt=torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    rng=torch.Generator().manual_seed(SEED + 1)
    warmup, measured = 5, 20
    # CPU Generator kesps the workload the same across devices
    count = 1 if args.mode == 'check' else warmup + measured
    batches = []
    for _ in range(count):
        x, y = get_batch(source, T, B, rng)
        assert torch.equal(x[:, 1:], y[:, :-1])
        batches.append((x.to(args.device), y.to(args.device)))

    def loss_on(batch):
        x,y=batch
        logits=model(x)
        assert logits.shape == (B, T, len(vocab))
        return F.cross_entropy(logits.flatten(0,1), y.flatten())

    def update(batch):
        opt.zero_grad(set_to_none=True)
        loss=loss_on(batch)
        loss.backward()
        opt.step()
        return loss.detach()

    result = dict(mode=args.mode, device=args.device, phase1_revision=revision,
                  harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  torch=str(torch.__version__), python=platform.python_version(),
                  cuda_build=torch.version.cuda, hardware=torch.cuda.get_device_name() if cuda else platform.machine(),
                  config=config, batch=B, seed=SEED, dtype="float32", optimizer="AdamW",
                  lr=0.001, weight_decay=0.01, tokens_per_update=B*T,
                  parameters=sum(p.numel() for p in model.parameters()))  
    assert result['parameters'] == 832350
    if args.mode=='check':
        batch=batches[0]
        with torch.no_grad():
            initial=loss_on(batch).item()
            changed=batch[0].clone()
            changed[:, T//2:] = (changed[:, T//2:]+1) % len(vocab)
            torch.testing.assert_close(model(batch[0])[:, :T//2], model(changed)[:, :T//2],
                                       rtol=1e-5, atol=1e-5)  
            
        before=model.output_layer.weight.detach().clone()
        update(batch)
        for p in model.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
        assert not torch.equal(before, model.output_layer.weight)
        for _ in range(19):
            update(batch)
        with torch.no_grad():
            final=loss_on(batch).item()
        assert math.isfinite(initial) and final < initial, (initial, final)
        result.update(check="PASS", initial_loss=initial, final_loss=final, updates=20)
    else:
        for batch in batches[:warmup]:
            update(batch)
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for batch in batches[warmup:]:
            last = update(batch)
        if cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        assert math.isfinite(last.item())
        result.update(warmup=warmup, measured_steps=measured, measured_tokens=B*T*measured,
                      seconds=elapsed, ms_per_step=1000*elapsed/measured,
                      tokens_per_second=B*T*measured/elapsed, last_loss=last.item(),
                      peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if cuda else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

        