# Distributed LLM Training Lab
 
**I gave a small transformer a second A100, and each training update got 12% slower. Then I doubled the work, and throughput rose 1.73×.**
 
This repo measures when a second GPU pays off. It also checks six ways of splitting or recomputing a transformer's work against an unsplit reference, down to gradients. You can rerun those checks on a laptop.
 
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/scaling-dark.svg">
  <img alt="Bar chart of median training throughput. One GPU: 78,197 tokens per second. Two GPUs with the same total batch: 69,733. Two GPUs with double the batch: 134,971. Perfect 2x scaling would be 156,395." src="assets/scaling-light.svg">
</picture>
 
[Results](#one-a100-versus-two) · [Correctness](#does-splitting-the-model-change-the-math) · [Run it on a CPU](#run-it-on-a-cpu) · [Method](#how-the-benchmark-was-measured) · [Known issues](#known-issues)
 
## One A100 versus two
 
| Configuration | Sequences per GPU | Median ms/update | Median tokens/s | Speedup | Scaling efficiency | Peak MiB per GPU¹ |
|---|---:|---:|---:|---:|---:|---:|
| 1 GPU, baseline | 16 | 26.19 | 78,197 | 1.000× | 100.0% | 114.6 |
| 2 GPUs, same total batch (strong scaling) | 8 | 29.37 | 69,733 | 0.892× | 44.6% | 75.0 |
| 2 GPUs, double batch (weak scaling) | 16 | 30.35 | **134,971** | **1.726×** | **86.3%** | 119.3 |
 
¹ Maximum PyTorch tensor allocation across ranks and trials.
 
**Less work per GPU barely saved time.** With two GPUs, halving each one's batch from 16 to 8 sequences cut the median update by only 0.98 ms, about 3%, and the trial ranges overlap. That small saving did not make up for the slower two-GPU update.
 
**Splitting the batch did save memory.** Peak allocation per GPU fell from 114.6 to 75.0 MiB.
 
**What this doesn't show.** The model has only 832,350 parameters, so these ratios shouldn't be read as a forecast for larger ones. The timings also don't say where the extra milliseconds went. Pinning that on communication or a specific kernel needs a profiler trace.
 
[Scaling report](results-eSuGR3/scaling_report.md) · [Nine raw trials](results-eSuGR3/)
 
## Does splitting the model change the math?
 
A fast parallel run is worthless if it computes the wrong gradient. Each check compares the split or recomputed version with an ordinary single-process reference:
 
```mermaid
flowchart LR
    S[Same weights<br/>same batch] --> R[Unsplit reference]
    S --> P[Split across workers]
    R --> C{Compare outputs,<br/>gradients, weights}
    P --> C
    C -->|within tolerance| OK[PASS]
    C -->|outside| NO[Assertion error]
```
 
| Technique | What changes | Largest recorded error | Precision | Evidence |
|---|---|---:|---|---|
| Tensor parallelism | Feed-forward hidden features, across 2 workers | 1.6 × 10⁻¹⁵ | float64 | [JSON](benchmarks/phase4-local-CEMSMw/day7_tensor.json) |
| Pipeline parallelism | 4 transformer blocks, across 2 stages | 3.7 × 10⁻¹⁴ ² | float64 | [JSON](benchmarks/step8-retry-mSvjsM/) |
| Sequence parallelism | Token positions for LayerNorm, across 2 workers | 1.8 × 10⁻¹⁴ | float64 | [JSON](benchmarks/steps8-10-6nIwoD/step9_sequence.json) |
| Hybrid parallelism | 2 data replicas × 2 tensor shards | 1.6 × 10⁻¹⁴ | float64 | [JSON](benchmarks/steps8-10-6nIwoD/step10_hybrid.json) |
| FSDP | Parameters, 416,175 of 832,350 on rank 0 | 1.4 × 10⁻⁸ | float32 | [JSON](benchmarks/day5_fsdp_cpu.json) |
| Activation checkpointing | Activations recomputed, 1 process | 0 | float32 | [JSON](benchmarks/day6_checkpoint_cpu.json) |
 
² Largest weight difference after an AdamW update, across runs with 1, 4, and 8 microbatches.
 
The first four rows use local CPU processes connected by pipes ([source](tests/workers.py)). Tensor, sequence, and hybrid check a single layer; pipeline checks the full model. FSDP and checkpointing compare full-model gradients ([source](fsdp/scaling_lab.py)). These are correctness checks, not GPU speed results.
 
## Run it on a CPU
 
You need Python 3 and Git. No GPU required.
 
```bash
git clone https://github.com/vihaank1/distributed-llm-training-lab.git
cd distributed-llm-training-lab
pip install torch numpy
 
# The model, pinned to the revision used in the experiments
git clone https://github.com/vihaank1/tiny-llm-from-scratch.git .deps/tiny-llm-from-scratch
git -C .deps/tiny-llm-from-scratch checkout --detach 09e9edcc34dfe773c3075bfa00ffae2d64cb3571
export PYTHONPATH=.deps/tiny-llm-from-scratch
```
 
Run the four worker checks. Each prints `"check": "PASS"` with its measured errors:
 
```bash
out=$(mktemp -d)
for mode in tensor pipeline sequence hybrid; do
  python tests/workers.py $mode --out "$out/$mode.json"
done
```
 
Check FSDP and DDP gradients with two CPU processes, then activation checkpointing:
 
```bash
torchrun --standalone --nproc-per-node=2 fsdp/scaling_lab.py fsdp --cpu --out "$out/fsdp.json"
torchrun --standalone --nproc-per-node=2 fsdp/scaling_lab.py ddp --cpu --out "$out/ddp.json"
python fsdp/scaling_lab.py cpu-check --out "$out/checkpoint.json"
```
 
Rebuild the A100 results table from the raw trials. This step uses only the standard library:
 
```bash
report=$(mktemp -d)
cp results-eSuGR3/*.json "$report/"
python benchmarks/scaling_report.py "$report"
diff "$report/scaling_report.md" results-eSuGR3/scaling_report.md && echo "Identical"
```
 
## How the benchmark was measured
 
- **Hardware and software:** one host with two NVIDIA A100-SXM4-80GB GPUs, PyTorch 2.8.0+cu129, CUDA 12.9. The baseline used one GPU on that host.
- **Model:** TinyGPT in FP32, with four transformer blocks, four attention heads, width 128, and context length 128.
- **Update:** forward, backward, and an AdamW step. Two-GPU runs use DistributedDataParallel with NCCL.
- **Timing:** three independent trials per configuration, each with five warmup updates and 20 measured updates. CUDA synchronization brackets the timed work, and two-GPU runs count the slower rank.
- **Scope:** synthetic tokens are already on the GPU when timing starts. Data loading, host-to-device transfer, and language-model quality are not measured.
 
## Repository map
 
| Path | What's there |
|---|---|
| [`single_gpu/`](single_gpu/) | Single-device baseline, causal-mask check, and short training check |
| [`ddp/`](ddp/) | DDP compared with a full-batch reference |
| [`profiling/`](profiling/) | NCCL trace capture |
| [`fsdp/`](fsdp/) | DDP, FSDP, and activation checkpointing |
| [`tests/`](tests/) | Tensor, pipeline, sequence, and hybrid parallelism |
| [`benchmarks/`](benchmarks/) | Scaling trial runner, report generator, and recorded CPU checks |
| [`results-eSuGR3/`](results-eSuGR3/) | Raw A100 trials and the generated report |
 
## Known issues
 
The CPU commands above run as committed. These scripts need a fix first:
 
| File | Fix |
|---|---|
| [`benchmarks/scaling_trial.py`](benchmarks/scaling_trial.py) | Add `p.add_argument("--out", type=Path, required=True)` before `parse_args()`, and change `dist.ReduceOP.MAX` to `dist.ReduceOp.MAX`. The recorded A100 trials ran with both corrections. |
| [`ddp/day2_check.py`](ddp/day2_check.py) | Change `y.flatten` to `y.flatten()` in `loss_on`. [`profiling/day3_nccl.py`](profiling/day3_nccl.py) imports this function, so it needs the fix too. |
| [`fsdp/scaling_lab.py`](fsdp/scaling_lab.py) | For GPU runs, change `torch.cuda.set_deevice=device` to `torch.cuda.set_device(device)`. |
 
