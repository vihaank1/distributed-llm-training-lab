# Distributed LLM Training Lab

How does adding a second GPU change the time it takes to train a small transformer? This lab uses an 832,350-parameter TinyGPT to study two questions: whether splitting work preserves a training update, and when splitting it improves throughput.

## One A100 versus two

At a fixed batch of 16 sequences, adding a second A100 **increased** median update time from **26.19 ms to 29.37 ms**. When each GPU kept its original batch of 16, the pair processed **134,971 tokens/s**, or **1.726×** the single-GPU throughput.

| Configuration | Sequences per GPU | Targets per update | Median tokens/s | Median ms/update | Peak allocated MiB per GPU¹ | Scaling efficiency |
|---|---:|---:|---:|---:|---:|---:|
| 1 GPU · baseline | 16 | 2,048 | 78,197 | 26.19 | 114.6 | 100.0% |
| 2 GPUs · strong scaling | 8 | 2,048 | 69,733 | 29.37 | 75.0 | 44.6% |
| 2 GPUs · weak scaling | 16 | 4,096 | 134,971 | 30.35 | 119.3 | 86.3% |

¹ Maximum PyTorch tensor allocation across ranks and trials. Each rank is one training process.

**Strong scaling** asks whether more devices finish the same update sooner. Here, cutting each GPU’s batch in half saved memory per GPU, but the update took 3.18 ms longer. **Weak scaling** asks how throughput changes when work per GPU stays fixed. Here, doubling the targets per update yielded 72.6% more throughput. These timings establish the effect of batch size on this model; attributing the difference to a specific kernel or collective requires a trace.

## How the benchmark was measured

- **Hardware and software:** one host with two NVIDIA A100-SXM4-80GB GPUs, PyTorch 2.8.0+cu129, CUDA 12.9. The baseline used one GPU on that host.
- **Workload:** FP32 TinyGPT, four transformer blocks, four attention heads, width 128, context length 128, and AdamW. Each update includes forward, backward, and the optimizer step. Two-GPU runs use DistributedDataParallel with NCCL.
- **Timing:** three independent trials per configuration. Each trial runs five warmup updates and 20 measured updates. CUDA synchronization brackets the timed work. Two-GPU throughput uses elapsed time from the slower rank.
- **Scope:** synthetic tokens are placed on the devices before timing. The measurements cover training-step throughput; data loading, host-to-device transfer, and language-model quality require separate experiments.

[Read the scaling report](results-eSuGR3/scaling_report.md) · [Inspect the nine raw trials](results-eSuGR3/)

## Rebuild the results table on CPU

From the repository root, run the following in a terminal with Python 3. The report generator uses only the standard library. A fresh output directory preserves the recorded report.

```bash
out=$(mktemp -d)
cp results-eSuGR3/*.json "$out/"
python benchmarks/scaling_report.py "$out"
cat "$out/scaling_report.md"
```

## Correctness checks

The CPU exercises compare partitioned computations with an unpartitioned reference before interpreting performance.

| Exercise | What gets split | What gets checked |
|---|---|---|
| Tensor parallelism | Hidden features of the feed-forward layer | Recombined output, input gradients, and weight gradients |
| Pipeline parallelism | Four transformer blocks across two stages | Logits, gradients across the stage boundary, and weights after an AdamW update |
| Sequence parallelism | Token positions for LayerNorm | Reassembled outputs and input gradients, plus the sum of replicated parameter gradients |
| Hybrid parallelism | Two data replicas, each using two tensor shards | Outputs and gradients against the dense reference |

The worker exercises use local CPU processes and pipes. The two-A100 table measures GPU data parallelism. See [the worker implementation](tests/workers.py).

## Model dependency and GPU replay

The model comes from the [TinyGPT source revision used for the experiments](https://github.com/vihaank1/tiny-llm-from-scratch/tree/09e9edcc34dfe773c3075bfa00ffae2d64cb3571). With Git and PyTorch installed, set up a fresh checkout from the project root:

```bash
mkdir -p .deps
git clone https://github.com/vihaank1/tiny-llm-from-scratch.git .deps/tiny-llm-from-scratch
git -C .deps/tiny-llm-from-scratch checkout --detach 09e9edcc34dfe773c3075bfa00ffae2d64cb3571
export PYTHONPATH=.deps/tiny-llm-from-scratch
```

**GPU replay note:** The recorded trials used two corrections on the GPU host. The [committed trial runner](benchmarks/scaling_trial.py) still needs the `--out` argument declared with `p.add_argument("--out", type=Path, required=True)` before `parse_args()`, and the reduction operator spelled `dist.ReduceOp.MAX`. The raw JSONs and CPU report-generation command above are reproducible as checked in.
