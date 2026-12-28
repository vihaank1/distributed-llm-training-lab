''' CPU worker experiments using local pipes '''
import argparse
import copy
import json
import multiprocessing as mp
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from model import TinyGPT, FeedForward


def setup():
    torch.set_num_threads(1)
    torch.manual_seed(42)


def check(a,b):
    torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-10)
    return (a.detach()-b.detach()).abs().max().item()


def data():
    g=torch.Generator().manual_seed(43)
    return [torch.randn(4,32,128,generator=g,dtype=torch.float64) for _ in range(2)]


def network():
    return TinyGPT(94,128,128,4,4,0.0).double()


def pipe_stage(rank,m,reader,writer):
    setup()
    model=network()
    batch=torch.randint(94, (8, 33), generator=torch.Generator().manual_seed(43))
    x, y = batch[:, :-1], batch[:, 1:]
    blocks=model.blocks
    if rank == 0:
        del blocks[2:]
        del model.final_norm, model.output_layer
    else:
        del blocks[:2]
        del model.token_embedding, model.position_embedding
    records=[]
    outputs=[]
    busy=0.0
    start=time.perf_counter()
    for xs, ys in zip(x.chunk(m), y.chunk(m)):
        if rank==1:
            boundary=torch.from_numpy(reader.recv()).requires_grad_()
        t=time.perf_counter()
        if rank==0:
            z=model.token_embedding(xs)+model.position_embedding(torch.arange(xs.size(1)))
        else:
            z=boundary
        for block in blocks:
            z=block(z)
        if rank==0:
            records.append(z)
            busy += time.perf_counter()-t
            writer.send(z.detach().numpy())
        else:
            logits=model.output_layer(model.final_norm(z))
            loss=F.cross_entropy(logits.flatten(0,1), ys.reshape(-1), reduction='sum') / y.numel()
            records.append((loss, boundary))
            outputs.append(logits.detach())
            busy += time.perf_counter()-t
    for record in reversed(records):
        if rank == 0:
            grad=torch.from_numpy(reader.recv())
        t=time.perf_counter()
        if rank == 0:
            record.backward(grad)
        else:
            loss, boundary = record
            loss.backward()
        busy+= time.perf_counter()-t
        if rank == 1:
            writer.send(boundary.grad.numpy())
    duration=time.perf_counter()-start
    # Recreate the unpartitioned oracle only after timing the pipeline
    setup()
    ref=network()
    logits=ref(x)
    F.cross_entropy(logits.flatten(0,1), y.reshape(-1)).backward()
    errors=[]
    params=dict(ref.named_parameters())
    for name, p in model.named_parameters():
        if rank == 1 and name.startswith('blocks.'):
            _, idx, rest = name.split('.', 2)
            name = f"blocks.{int(idx)+2}.{rest}"
        errors.append(check(p.grad, params[name].grad))
    opt=torch.optim.AdamW(model.parameters(), lr=.001)
    opt.step()
    torch.optim.AdamW(ref.parameters(), lr=0.001).step()
    expected = list(ref.parameters())
    count = len(list(model.parameters()))
    selected = expected[:count] if rank == 0 else expected[-count:]
    return dict(rank=rank, grad_error=max(errors),
                weight_error=max(check(p, q) for p, q in zip(model.parameters(), selected)),
                output_error=check(torch.cat(outputs), logits) if rank else None,
                seconds=duration, outside_compute_fraction=1-busy/duration)


def shard(mode, rank):
    setup()
    x, upstream=data()
    if mode == 'sequence':
        # LayerNorm normalizes features within each token
        layer=torch.nn.LayerNorm(128).double()
        local=x.chunk(2, dim=1)[rank].detach().requires_grad_()
        out=layer(local)
        out.backward(upstream.chunk(2, dim=1)[rank])
        tensors = [out, local.grad, layer.weight.grad, layer.bias.grad]
    else:
        layer=FeedForward(128).double()
        replica, part = divmod(rank, 2)
        replicas = 2 if mode == 'hybrid' else 1
        local=x.chunk(replicas)[replica].detach().requires_grad_()
        upstream=upstream.chunk(replicas)[replica]
        span=slice(256*part, 256*(part+1))
        w=layer.expand.weight[span].detach().clone().requires_grad_()
        b=layer.expand.bias[span].detach().clone().requires_grad_()
        v = layer.project.weight[:, span].detach().clone().requires_grad_()
        bias=layer.project.bias.detach().clone().requires_grad_() if part == 0 else None
        del layer
        out=F.linear(F.gelu(F.linear(local, w, b)), v, bias)
        out.backward(upstream)
        tensors=[out, local.grad, w.grad, b.grad, v.grad]
        if bias is not None:
            tensors.append(bias.grad)
    return [t.detach().numpy() for t in tensors]


def verify_shards(mode, results):
    setup()
    x, upstream=data()
    x.requires_grad_()
    layer = torch.nn.LayerNorm(128).double() if mode == "sequence" else FeedForward(128).double()
    dense = layer(x)
    dense.backward(upstream)
    rows = [[torch.from_numpy(v) for v in row] for row in results]
    if mode == "sequence":
        out, dx = [torch.cat([r[k] for r in rows], dim=1) for k in (0, 1)]
        grads = [sum(r[k] for r in rows) for k in (2, 3)]
    else:
        # Sum partial outputs/input gradients within each tensor group.
        pairs = list(zip(rows[::2], rows[1::2]))
        out, dx = [torch.cat([a[k]+b[k] for a,b in pairs]) for k in (0,1)]
        # Our global test objective is a sum, so replica contributions sum.
        grads = [sum(torch.cat((a[k], b[k]), dim=axis) for a,b in pairs)
                 for k, axis in [(2,0),(3,0),(4,1)]]
        grads.append(sum(a[5] for a,b in pairs))
    return dict(max_output_error=check(out,dense), max_input_grad_error=check(dx,x.grad),
                max_parameter_grad_error=max(check(g,p.grad) for g,p in zip(grads,layer.parameters())))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['tensor','pipeline','sequence','hybrid'])
    p.add_argument('--microbatches', type=int, choices=[1,2,4,8], default=4)
    p.add_argument('--out', type=Path, required=True)
    a=p.parse_args()
    if a.out.exists():
        p.error('Choose a fresh results path')
    ctx=mp.get_context('spawn')
    count = 4 if a.mode == 'hybrid' else 2
    if a.mode == 'pipeline':
        # One pipe carries activations forward; the other returns gradients.
        f_read, f_write = ctx.Pipe(duplex=False)
        b_read, b_write = ctx.Pipe(duplex=False)
        # Pass handles at spawn time instead of transferring handles via a queue.
        jobs=[(0, a.microbatches, b_read, f_write), (1, a.microbatches, f_read, b_write),]
    else:
        jobs=[(a.mode, i) for i in range(count)]
    launched=[]
    try:
        for job in jobs:
            read, write = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=worker, args=(a.mode,job,write))
            proc.start()
            write.close()
            launched.append((proc, read))
        results=[]
        for proc, read in launched:
            if not read.poll(120):
                raise RuntimeError(f"Worker {proc.pid} timed out, exit={proc.exitcode}")
            ok, value=read.recv()
            if not ok:
                raise RuntimeError(value)
            results.append(value)
        metrics=(dict(microbatches=a.microbatches, stages=results if a.mode=='pipeline'
                else verify_shards(a.mode, results)))
    finally:
        for proc, read in launched:
            read.close()
            proc.join(2)
            if proc.is_alive():
                proc.terminate()
                proc.join()
    result=dict(check='PASS', mode=a.mode, workers=count, device='cpu', transport='local_pipes', **metrics)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


def worker(mode,job,write):
    import traceback
    try:
        result=pipe_stage(*job) if mode=='pipeline' else shard(*job)
        write.send((True,result))
    except Exception:
        write.send((False,traceback.format_exc()))
    finally:
        write.close()


if __name__ == "__main__":
    main()
