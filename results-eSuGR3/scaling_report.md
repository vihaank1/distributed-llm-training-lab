# TinyGPT training throughput

GPU NVIDIA A100-SXM4-80GB · PyTorch 2.8.0+cu129 · CUDA 12.9

FP32 AdamW, 128-token context, device-resident synthetic inputs, 5 warmup and 20 measured updates per trial. Three trials per condition. Elapsed time uses the slowest rank.

| Setup | Targets/update | Median tokens/s (range) | Median ms/update | Max allocated MiB | Throughput ratio | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| One GPU | 2048 | 78197 (73285–78492) | 26.19 | 114.6 | 1.000× | 100.0% |
| Strong scaling | 2048 | 69733 (67138–71685) | 29.37 | 75.0 | 0.892× | 44.6% |
| Weak scaling | 4096 | 134971 (131215–138610) | 30.35 | 119.3 | 1.726× | 86.3% |

Strong scaling fixes total targets per update. Weak scaling fixes targets per GPU. With two GPUs, throughput efficiency equals the throughput ratio divided by two.
