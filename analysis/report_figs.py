"""Report figures and tables from the run outputs (not part of the ZIP: matplotlib isn't allowed in
student/). Skips anything whose input file doesn't exist yet. Written with Claude (Anthropic).

    python analysis/report_figs.py
"""
import glob
import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = "analysis/figures"
os.makedirs(OUT, exist_ok=True)
BUDGETS = [64, 128, 256]
NAMES = {"window": "Window", "Window": "Window", "StreamingLLM": "StreamingLLM", "H2O": "H2O",
         "student": "MyPolicy", "MyPolicy": "MyPolicy"}
tables = []


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def grade_rows(res):
    """{policy: {B: row}} from a grade.py result (validation.json) or our per_question summary."""
    if res is None:
        return {}
    out = {}
    for name, row in res["rows"].items():
        per_b = row.get("budgets", row)  # grade nests under "budgets", per_question doesn't
        out[NAMES.get(name, name)] = {int(b): v for b, v in per_b.items() if isinstance(v, dict)}
    return out


val = grade_rows(load("student/results/val_quality.json"))
test_res = load("validation.json")
test = grade_rows(test_res)

# F1: Acc and Q vs budget, both splits, with the 95% item-bootstrap interval on Q
if val or test:
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.6))
    for col, (split, rows) in enumerate([("cbt-val", val), ("cbt-test", test)]):
        for name in ["Window", "StreamingLLM", "H2O", "MyPolicy"]:
            if name not in rows:
                continue
            b = [x for x in BUDGETS if x in rows[name]]
            axes[2 * col].plot(b, [rows[name][x]["Acc"] for x in b], marker="o", label=name)
            q = [rows[name][x]["Q"] for x in b]
            lo = [q[i] - rows[name][x]["Q_ci95"][0] for i, x in enumerate(b)]
            hi = [rows[name][x]["Q_ci95"][1] - q[i] for i, x in enumerate(b)]
            axes[2 * col + 1].errorbar(b, q, yerr=[lo, hi], marker="o", capsize=3, label=name)
        axes[2 * col].set_title(f"Acc, {split}", fontsize=9)
        axes[2 * col + 1].set_title(f"Q (95% CI), {split}", fontsize=9)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(BUDGETS, [str(b) for b in BUDGETS])
        ax.set_xlabel("budget B")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{OUT}/f1_acc_q.pdf")

# F1: accuracy vs answer distance (cbt-val per-question records)
rec = load("analysis/val_per_question.json")
if rec:
    bins = [(0, 63), (64, 127), (128, 255), (256, 10**9)]
    labels = ["0-63", "64-127", "128-255", "256+", "absent"]
    for B in BUDGETS:
        lines = [f"\nAccuracy vs answer distance, cbt-val, B = {B} (scored questions: context >= B + 2)",
                 "| Policy | " + " | ".join(labels) + " |", "|---|" + "---:|" * len(labels)]
        counts = None
        for tag, name in [("full", "Full cache")] + [(f"{n}@{B}", n) for n in ["Window", "StreamingLLM", "H2O", "MyPolicy"]]:
            cells, ns = [], []
            for lo_hi in bins + [None]:
                qs = [q for r in rec.values() if r["ctx_len"] >= B + 2 for q in r["questions"]
                      if tag in q and (q["distance"] is None if lo_hi is None
                                       else q["distance"] is not None and lo_hi[0] <= q["distance"] <= lo_hi[1])]
                ns.append(len(qs))
                cells.append(f"{sum(q[tag]['correct'] for q in qs) / len(qs):.3f}" if qs else "-")
            counts = counts or ns
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("| n | " + " | ".join(str(n) for n in counts) + " |")
        tables += lines

# F2 + F3: throughput, latency, the 3 repeats, model vs policy GFLOPs (validation.json)
if test_res and any("throughput" in v for r in test.values() for v in r.values()):
    steps = 512
    lines = ["\nF2/F3 (validation.json): throughput at batch 64, latency at batch 1, GFLOPs per token",
             "| Policy | B | tok/s (median) | tok/s range over 3 repeats | ms/token (batch 1) | model GFLOPs | policy GFLOPs | peak GiB |",
             "|---|---:|---:|---|---:|---:|---:|---:|"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.6))
    for name in ["Window", "StreamingLLM", "H2O", "MyPolicy"]:
        if name not in test:
            continue
        b = [x for x in BUDGETS if "throughput" in test[name].get(x, {})]
        thr = [test[name][x]["throughput"] for x in b]
        lat = [test[name][x]["latency"] for x in b]
        axes[0].plot(b, [t["tokens_per_s"] for t in thr], marker="o", label=name)
        axes[1].plot(b, [t["ms_per_step"] for t in lat], marker="o", label=name)
        axes[2].plot(b, [t["model_gflops_per_token"] for t in thr], marker="o", label=f"{name} model")
        axes[2].plot(b, [t["policy_gflops_per_token"] for t in thr], marker="x", linestyle="--", label=f"{name} policy")
        for x, t, l in zip(b, thr, lat):
            reps = [64 * steps / s for s in t["times_s"]]
            lines.append(f"| {name} | {x} | {t['tokens_per_s']:.0f} | {min(reps):.0f}-{max(reps):.0f} | "
                         f"{l['ms_per_step']:.2f} | {t['model_gflops_per_token']:.3f} | "
                         f"{t['policy_gflops_per_token']:.4f} | {t['peak_mem_gib']:.2f} |")
    full = test_res.get("full_cache", {})
    if full:
        lines.append(f"| Full cache | - | {full['throughput']['tokens_per_s']:.0f} | | "
                     f"{full['latency']['ms_per_step']:.2f} | {full['throughput']['model_gflops_per_token']:.3f} | 0 | "
                     f"{full['throughput']['peak_mem_gib']:.2f} |")
    for ax, t in zip(axes, ["tokens/s, batch 64", "ms/token, batch 1", "GFLOPs/token"]):
        ax.set_title(t, fontsize=9)
        ax.set_xscale("log", base=2)
        ax.set_xticks(BUDGETS, [str(b) for b in BUDGETS])
    axes[0].legend(fontsize=7)
    axes[2].legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(f"{OUT}/f2_f3.pdf")
    tables += lines

# T1: H2O one-factor sweep at B = 256
for split in ["val", "test"]:
    files = sorted(glob.glob(f"student/results/t1/{split}_*.json"))
    if not files:
        continue
    lines = [f"\nT1 ({split}, B = 256, first 128 items): Q(256) [95% CI], R(256), Q x R",
             "| Setting | Q(256) | 95% CI | R(256) | Q x R |", "|---|---:|---|---:|---:|"]
    for f in files:
        res = json.load(open(f))
        variant = os.path.basename(f)[len(split) + 1:-5]
        for name, row in res["rows"].items():
            if name == "window" or row.get("error"):
                continue
            v = row["budgets"].get("256")
            if not v:
                continue
            label = variant if name == "student" else f"{name} (reference)"
            if variant != "base" and name != "student":
                continue
            r = v.get("R") if "throughput" in v else None
            efficiency = f"{r:.3f} | {v['Q'] * r:.3f}" if r is not None else "— | —"
            lines.append(f"| {label} {res['meta']['policy_config'] if name == 'student' else ''} | {v['Q']:.3f} | "
                         f"{v['Q_ci95'][0]:.3f}-{v['Q_ci95'][1]:.3f} | {efficiency} |")
    tables += lines

# Part 2: vanilla vs full cache vs 256-window
p2 = load("student/part2_results.json")
if p2:
    lines = ["\nPart 2 (student/part2_results.json)", "| Batch | Method | tokens/s | peak GiB | GFLOPs/token |",
             "|---:|---|---:|---:|---:|"]
    for r in p2["rows"]:
        peak = r.get("peak_mem_gib")
        lines.append(f"| {r['batch']} | {r['method']} | {r['tokens_per_s']:.1f} | "
                     f"{peak if peak is not None else 'n/a'} | {r['gflops_per_token']:.2f} |")
    tables += lines

# F1 headline numbers: Acc, Q [CI], and on test also R and the graded score = mean over B of Q * R
for split, rows, res in [("cbt-val", val, None), ("cbt-test (validation.json)", test, test_res)]:
    if not rows:
        continue
    lines = [f"\nF1 {split}: Acc, Q [95% CI]" + (", R, Q x R" if res else ""),
             "| Policy | B | Acc | Q | 95% CI | R | Q x R |", "|---|---:|---:|---:|---|---:|---:|"]
    for name in ["Window", "StreamingLLM", "H2O", "MyPolicy"]:
        if name not in rows:
            continue
        qr = []
        for B in BUDGETS:
            r = rows[name].get(B)
            if r is None:
                continue
            R = r.get("R")
            qr.append(r["Q"] * R if R is not None else None)
            lines.append(f"| {name} | {B} | {r['Acc']:.3f} | {r['Q']:.3f} | {r['Q_ci95'][0]:.3f}-{r['Q_ci95'][1]:.3f} | "
                         + (f"{R:.3f} | {r['Q'] * R:.3f} |" if R is not None else "- | - |"))
        if qr and None not in qr:
            lines.append(f"| {name} | **score** | | | | | **{sum(qr) / len(qr):.3f}** |")
    tables += lines

# MyPolicy ablation (first 256 cbt-val items) and the probe-window sweep (first 512), quality only
for title, folder, names in [("MyPolicy ablation, first 256 cbt-val items (v1 = window 8, interval 4)", "abl",
                              ["v1", "recent025", "recent075", "pool0", "pool2", "interval8"]),
                             ("Probe window / interval sweep, first 512 cbt-val items (FLOP fix)", "fix",
                              ["w8i4", "w4i4", "w4i8", "w2i4", "w1i4"])]:
    lines = [f"\n{title}", "| Setting | Q@64 | Q@128 | Q@256 | mean Q |", "|---|---:|---:|---:|---:|"]
    for n in names:
        r = load(f"student/results/{folder}/{n}.json")
        if not r:
            continue
        m = r["rows"]["MyPolicy"]
        qs = [m[str(B)]["Q"] for B in BUDGETS]
        lines.append(f"| {n} {r['meta'].get('kwargs', {}).get('MyPolicy', {})} | "
                     + " | ".join(f"{q:.3f}" for q in qs) + f" | {sum(qs) / 3:.3f} |")
    if len(lines) > 3:
        tables += lines

with open("analysis/tables.md", "w") as f:
    f.write("\n".join(tables) + "\n")
print("\n".join(tables))
print(f"\nfigures in {OUT}/, tables in analysis/tables.md")
