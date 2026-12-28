'''Summarize three matched trials per condition, preserving the raw evidence.'''
import json
import sys
from pathlib import Path
from statistics import median

folder = Path(sys.argv[1])
out = folder / "scaling_report.md"
conditions = [("One GPU", "one", 1, 16), ("Strong scaling", "strong", 2, 8),
              ("Weak scaling", "weak", 2, 16)]
groups = []
for label, stem, world, batch in conditions:
    rows = [json.loads((folder/f"{stem}-{i}.json").read_text()) for i in (1,2,3)]
    assert all((r["world"],r["batch_per_gpu"],r["measured_steps"])==(world,batch,20) for r in rows)
    groups.append(rows)
assert len({(r["gpu"],r["torch"],r["cuda"]) for rows in groups for r in rows})==1
hw = groups[0][0]
lines = ["# TinyGPT training throughput", "",
         f"GPU {hw['gpu']} · PyTorch {hw['torch']} · CUDA {hw['cuda']}", "",
         "FP32 AdamW, 128-token context, device-resident synthetic inputs, 5 warmup and 20 measured updates per trial. Three trials per condition. Elapsed time uses the slowest rank.", "",
         "| Setup | Targets/update | Median tokens/s (range) | Median ms/update | Max allocated MiB | Throughput ratio | Efficiency |",
         "|---|---:|---:|---:|---:|---:|---:|"]
base = median(r["tokens_per_sec"] for r in groups[0])
for (label,_,world,_), rows in zip(conditions,groups):
    rates = [r["tokens_per_sec"] for r in rows]
    rate = median(rates)
    ratio = rate/base
    lines.append(f"| {label} | {rows[0]['global_tokens_per_step']} | {rate:.0f} ({min(rates):.0f}–{max(rates):.0f}) | {median(r['ms_per_step'] for r in rows):.2f} | {max(r['peak_MiB'] for r in rows):.1f} | {ratio:.3f}× | {ratio/world:.1%} |")
lines += ["", "Strong scaling fixes total targets per update. Weak scaling fixes targets per GPU. With two GPUs, throughput efficiency equals the throughput ratio divided by two.", ""]
with out.open("x") as f:
    f.write("\n".join(lines))
print(out)
