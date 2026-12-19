"""Figures and the results table for the fidelity bonus. Written with Claude (Anthropic), see AI_USE.md.

    python bonus/plot_fidelity.py bonus/results/fidelity.json
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else "bonus/results/fidelity.json"
res = json.load(open(path))
rows = [r for r in res["rows"] if "policy" in r]
out = os.path.join(os.path.dirname(path), "..", "figures")
os.makedirs(out, exist_ok=True)
NEW = res["meta"]["protocol"]["new"]

# mean m with its 95% bootstrap CI vs budget, one line per policy (default settings only)
fig, ax = plt.subplots(figsize=(4.2, 3))
for name in ["Window", "StreamingLLM", "H2O", "MyPolicy"]:
    pts = sorted((r["budget"], r) for r in rows if r["policy"] == name and "sink=" not in r["name"])
    if not pts:
        continue
    b = [p[0] for p in pts]
    mean = [p[1]["mean"] for p in pts]
    err = [[p[1]["mean"] - p[1]["ci95"][0] for p in pts], [p[1]["ci95"][1] - p[1]["mean"] for p in pts]]
    ax.errorbar(b, mean, yerr=err, marker="o", capsize=3, label=name)
ax.set_xscale("log", base=2)
ax.set_xticks([64, 128, 256], ["64", "128", "256"])
ax.set_xlabel("cache budget B (tokens)")
ax.set_ylabel(f"mean matching prefix m (of {NEW})")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(out, "fidelity_mean_m.pdf"))

# survival: share of continuations still identical to full cache after n generated tokens
B = res["meta"].get("sweep_budget", 128)
fig, ax = plt.subplots(figsize=(4.2, 3))
for r in rows:
    if r["budget"] != 128:
        continue
    ms = r["m"]
    ax.plot(range(NEW + 1), [sum(m >= n for m in ms) / len(ms) for n in range(NEW + 1)], label=r["name"])
ax.set_xlabel("generated tokens n")
ax.set_ylabel("share still identical")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(out, "fidelity_survival_B128.pdf"))

print("| Run | B | mean m | median | 95% CI (mean) | all 256 match | time median (range), s | peak GiB |")
print("|---|---:|---:|---:|---|---:|---|---:|")
for r in res["rows"]:
    t = r.get("times_s")
    tt = f"{r['time_median_s']:.1f} ({min(t):.1f}-{max(t):.1f})" if t else ""
    if "mean" in r:
        print(f"| {r['name']} | {r.get('budget', '')} | {r['mean']:.1f} | {r['median']} | "
              f"{r['ci95'][0]:.1f}-{r['ci95'][1]:.1f} | {r['frac_full']:.2f} | {tt} | {r.get('peak_mem_gib', '')} |")
    else:
        print(f"| {r['name']} | | | | | | {tt} | {r.get('peak_mem_gib', '')} |")
print(f"figures in {os.path.normpath(out)}")
