"""Bonus study: greedy-generation fidelity of compressed caches.

Protocol (README "Bonus points" + guidance "Bonus experiments"): the first 128 cbt-test items in
file order with >= 128 context tokens; prompt = their first 128 tokens; 16-token prefill, then the
rest of the prompt one token at a time with the policy active; then 256 greedy tokens, policy
still active, no EOS stop. m = generated tokens before the first mismatch with the full cache's
own continuation (256 = no divergence observed within the horizon).
Written with Claude (Anthropic). Codex corrected the forced-mismatch control. See AI_USE.md.

    python bonus/fidelity.py --out bonus/results/fidelity.json
"""
import argparse
import json
import os
import statistics
import time

import torch

from cpen455kv import env
from cpen455kv.cache import BudgetedKVCache, forward_cached
from cpen455kv.data import SPLIT_FILES, load_split
from cpen455kv.grade import load_config
from cpen455kv.weights import load_model, sha256
from student.policy import POLICIES

PREFILL, PROMPT, NEW = 16, 128, 256


@torch.no_grad()
def generate(model, prompts, make_policy, batch, device, dtype, force_at=None):
    """Greedy continuations [N, NEW] through the graded cache, policy active the whole time.
    force_at=k swaps the k-th generated token (1-based) for the runner-up: the known-mismatch check."""
    out = []
    for i in range(0, len(prompts), batch):
        ids = prompts[i:i + batch].to(device)
        B = ids.shape[0]
        pos = torch.arange(PROMPT + NEW, device=device)[None].expand(B, -1)
        policy = make_policy()
        policy.reset(B, device)
        cache = BudgetedKVCache(model.config, policy, B, PREFILL, PROMPT + NEW, device, dtype, strict=True)
        logits = forward_cached(model, cache, ids[:, :PREFILL], pos[:, :PREFILL], 0, prefill=True)
        for s in range(PREFILL, PROMPT):  # rest of the prompt one token at a time, policy active
            logits = forward_cached(model, cache, ids[:, s:s + 1], pos[:, s:s + 1], s - PREFILL + 1, prefill=False)
        gen = []
        for g in range(NEW):
            nxt = logits.argmax(-1, keepdim=True)
            if force_at == g + 1:
                # With tied fp16 logits topk can rank the greedy token second.
                alternatives = logits.scatter(-1, nxt, float("-inf"))
                nxt = alternatives.argmax(-1, keepdim=True)
            gen.append(nxt)
            if g + 1 < NEW:  # the last token never needs its own forward pass
                t = PROMPT + g
                logits = forward_cached(model, cache, nxt, pos[:, t:t + 1], t - PREFILL + 1, prefill=False)
        out.append(torch.cat(gen, dim=1).cpu())
    return torch.cat(out)


def match_len(ref, gen):
    """m per row: index of the first mismatch (0-based) = tokens matched before it, NEW if none."""
    diff = ref != gen
    first = diff.float().argmax(dim=1)
    return torch.where(diff.any(dim=1), first, torch.full_like(first, NEW)).tolist()


def summarise(m, n_boot=1000, seed=0):
    t = torch.tensor(m, dtype=torch.float)
    g = torch.Generator().manual_seed(seed)
    boots = t[torch.randint(len(m), (n_boot, len(m)), generator=g)].mean(dim=1).sort().values
    return dict(mean=t.mean().item(), median=statistics.median(m),
                ci95=[boots[int(0.025 * n_boot)].item(), boots[int(0.975 * n_boot) - 1].item()],
                frac_full=sum(x == NEW for x in m) / len(m))


def timed(fn, device, repeats):
    """Wall time of fn() over `repeats` runs, with the device synced, plus peak memory."""
    times = []
    env.reset_peak_memory(device)
    for _ in range(repeats):
        env.synchronize(device)
        t0 = time.perf_counter()
        fn()
        env.synchronize(device)
        times.append(time.perf_counter() - t0)
    return times, env.peak_memory_gib(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128, help="first N eligible cbt-test items in file order")
    ap.add_argument("--budgets", type=int, nargs="+", default=[64, 128, 256])
    ap.add_argument("--policies", nargs="+", default=["Window", "StreamingLLM", "H2O", "MyPolicy"])
    ap.add_argument("--sweep-budget", type=int, default=128, help="budget for the one-setting sweep")
    ap.add_argument("--sinks", type=int, nargs="+", default=[0, 1], help="H2O sink values next to the default 4")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--config", default="student/config.yaml")
    ap.add_argument("--out", default="bonus/results/fidelity.json")
    args = ap.parse_args()

    device = env.get_device()
    dtype = env.get_dtype(device)
    ckpt = env.default_ckpt()
    model = load_model(ckpt, device, dtype)
    cfg = model.config
    data_file = os.path.join(env.data_dir(), SPLIT_FILES["cbt-test"])
    items = [it for it in load_split("cbt-test") if len(it["ctx"]) >= PROMPT][:args.n]
    prompts = torch.tensor([it["ctx"][:PROMPT] for it in items])
    conf = load_config(args.config)
    refs, pols = conf.get("references") or {}, conf.get("policies") or {}
    kwargs = {"Window": {}, "StreamingLLM": refs.get("StreamingLLM", {}), "H2O": refs.get("H2O", {}),
              "MyPolicy": pols.get("MyPolicy", {})}

    def run(name, make, ref, force_at=None, time_it=True):
        t0 = time.time()
        gen = generate(model, prompts, make, args.batch, device, dtype, force_at)
        row = dict(name=name, m=match_len(ref, gen) if ref is not None else None)
        if row["m"] is not None:
            row.update(summarise(row["m"]))
        if time_it:  # timing repeats on the first batch only, the same prompts for every policy
            first = prompts[:args.batch]
            row["times_s"], row["peak_mem_gib"] = timed(
                lambda: generate(model, first, make, args.batch, device, dtype), device, args.repeats)
            row["time_median_s"] = statistics.median(row["times_s"])
        print(f"{name:28s} mean m {row.get('mean', float('nan')):6.1f}  full {row.get('frac_full', 0):.2f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        return row, gen

    full_make = lambda: POLICIES["FullCache"](None, cfg)
    full_row, ref = run("FullCache", full_make, None)
    rows = [full_row]
    # sanity checks: an independent full-cache run must match everywhere, a forced
    # runner-up at token 10 must give m = 9 everywhere
    for name, force_at, expected in [("check: full vs full", None, NEW),
                                     ("check: forced mismatch at 10", 10, 9)]:
        row, _ = run(name, full_make, ref, force_at=force_at, time_it=False)
        failures = sum(m != expected for m in row["m"])
        if failures:
            raise RuntimeError(f"{name}: {failures} items had a matching prefix other than {expected}")
        rows.append(row)
    for name in args.policies:
        for B in args.budgets:
            make = lambda cls=POLICIES[name], B=B, kw=kwargs[name]: cls(B, cfg, **kw)
            row, _ = run(f"{name}@{B}", make, ref)
            rows.append(dict(row, policy=name, budget=B, kwargs=kwargs[name]))
    for sink in args.sinks:  # the one setting we change: H2O's attention sinks
        kw = dict(kwargs["H2O"], sink=sink)
        make = lambda kw=kw: POLICIES["H2O"](args.sweep_budget, cfg, **kw)
        row, _ = run(f"H2O@{args.sweep_budget} sink={sink}", make, ref)
        rows.append(dict(row, policy="H2O", budget=args.sweep_budget, kwargs=kw))

    meta = dict(protocol=dict(prefill=PREFILL, prompt=PROMPT, new=NEW, argmax=True, eos_stop=False,
                              bootstrap=dict(resamples=1000, seed=0)),
                n_items=len(items), item_ids=[it["id"] for it in items], batch=args.batch, repeats=args.repeats,
                device=device, dtype=str(dtype), torch=torch.__version__, ckpt=os.path.basename(ckpt),
                ckpt_sha256=sha256(ckpt), data_file=os.path.basename(data_file), data_sha256=sha256(data_file),
                time=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(meta=meta, rows=rows, full_cache_tokens=ref.tolist()), f)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
