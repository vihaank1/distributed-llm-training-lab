import argparse
import copy
import json
from pathlib import Path

import torch 
import torch.nn.functional as F
from model import FeedForward, TinyGPT


def compare(a,b):
    torch.testing.assert_close(a,b,atol=1e-10, rtol=1e-8)
    return (a.detach() - b.detach()).abs().max().item()


def tensor_check():
    ref=FeedForward(128).double()
    x=torch.randn(2, 16, 128, dtype=torch.float64, requires_grad=True)
    dense=ref(x)
    upstream=torch.randn_like(dense)
    dense.backward(upstream)
    input_copy = x.detach().clone().requires_grad_()

    def leaf(t):
        return t.detach().clone().requires_grad_()
    
    # Each shard owns 1/2 of all hidden features & their weights
    partials, shards = [], []
    for first in (0,256):
        span=slice(first, first+256)
        w1=leaf(ref.expand.weight[span])
        b1=leaf(ref.expand.bias[span])
        w2=leaf(ref.project.weight[:, span])
        hidden=F.gelu(F.linear(input_copy, w1, b1))
        partials.append(F.linear(hidden,w2))
        shards.append((span, w1, b1, w2))

    bias=leaf(ref.project.bias)
    combined=partials[0] + partials[1] + bias
    output_error=compare(combined,dense)
    combined.backward(upstream)
    errors=[compare(input_copy.grad, x.grad), compare(bias.grad, ref.project.bias.grad)]
    for span, w1, b1, w2 in shards:
        errors.extend([compare(w1.grad, ref.expand.weight.grad[span]),
                       compare(b1.grad, ref.expand.bias.grad[span]),
                       compare(w2.grad, ref.project.weight.grad[:, span])])
    return dict(hidden_features_per_shard=256, max_output_error=output_error,
                max_gradient_error=max(errors))


def pipeline_check():
    ref=TinyGPT(vocab_size=94, block_size=128, embedding_size=128,
                num_heads=4, num_layers=4, dropout=0.0).double()
    staged=copy.deepcopy(ref)
    tokens=torch.randint(94, (8,33))
    x, y = tokens[:, :-1], tokens[:, 1:]
    logits=ref(x)
    F.cross_entropy(logits.flatten(0,1), y.reshape(-1)).backward()
    records, outputs=[], []
    # Cut autograd at the same boundary
    for xs, ys in zip(x.chunk(4), y.chunk(4)):
        h=staged.token_embedding(xs)+staged.position_embedding(torch.arange(xs.size(1)))
        for block in staged.blocks[:2]:
            h=block(h)
        received = h.detach().clone().requires_grad_()
        z=received
        for block in staged.blocks[2:]:
            z=block(z)
        out=staged.output_layer(staged.final_norm(z))
        outputs.append(out.detach())
        loss=F.cross_entropy(out.flatten(0,1), ys.reshape(-1), reduction='sum') / y.numel()
        records.append((h, received, loss))

    # Drain: backpropogate through stage 2
    for sent, received, loss in reversed(records):
        loss.backward()
        sent.backward(received.grad)
    output_error=compare(torch.cat(outputs), logits)
    gradient_error=max(compare(p.grad, q.grad) for p, q in zip(ref.parameters(), staged.parameters()))
    for model in (ref, staged):
        torch.optim.AdamW(model.parameters(), lr=0.001).step()
    weight_error=max(compare(p,q) for p, q in zip(ref.parameters(), staged.parameters()))
    return dict(stages=2, microbatches=4, global_targets=y.numel(), max_output_error=output_error,
                max_gradient_error=gradient_error,max_updated_weight_error=weight_error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exercise", choices=["tensor", "pipeline"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new filename to preserve the previous run.")
    torch.manual_seed(42)
    torch.set_num_threads(1)
    metrics = tensor_check() if args.exercise == "tensor" else pipeline_check()
    report = dict(exercise=args.exercise, check="PASS", device="cpu", processes=1,
                  dtype="float64", torch=str(torch.__version__), **metrics)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))        
