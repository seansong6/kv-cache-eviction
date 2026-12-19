"""Per-question quality on one split, for the F1 distance plot, the ablation and the failure case.

Same harness calls as cpen455kv.grade's quality step (evaluate_quality + metrics.quality), so
the Acc / Q / Q_ci95 numbers match grade's, but we also keep every question's prediction and
option scores, which grade.py throws away. Written with Claude (Anthropic), see AI_USE.md.

    python student/results/per_question.py --split cbt-val --summary student/results/val_quality.json \
        --records analysis/val_per_question.json
"""
import argparse
import json
import os
import time

import torch

from cpen455kv import env, metrics
from cpen455kv.data import load_split
from cpen455kv.grade import load_config
from cpen455kv.harness import evaluate_quality
from cpen455kv.weights import load_model, sha256
from student.policy import POLICIES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="cbt-val")
    ap.add_argument("--limit", type=int, default=0, help="first N items in file order (0 = all)")
    ap.add_argument("--budgets", type=int, nargs="+", default=[64, 128, 256])
    ap.add_argument("--rows", nargs="+", default=["Window", "StreamingLLM", "H2O", "MyPolicy"])
    ap.add_argument("--config", default="student/config.yaml", help="policies.MyPolicy overrides the defaults")
    ap.add_argument("--batch", type=int, default=32, help="64 swaps on a 16 GB Mac")
    ap.add_argument("--summary", required=True)
    ap.add_argument("--records", default=None)
    args = ap.parse_args()

    device = env.get_device()
    dtype = env.get_dtype(device)
    ckpt = env.default_ckpt()
    model = load_model(ckpt, device, dtype)
    cfg = model.config
    items = load_split(args.split, limit=args.limit or None)
    conf = load_config(args.config)
    refs, pols = conf.get("references") or {}, conf.get("policies") or {}
    # the settings grade.py would use: references for the baselines, policies for MyPolicy
    kwargs = {"Window": {}, "StreamingLLM": refs.get("StreamingLLM", {}), "H2O": refs.get("H2O", {}),
              "MyPolicy": pols.get("MyPolicy", {})}

    records = {it["id"]: dict(ctx_len=len(it["ctx"]),
                              questions=[dict(answer=q["answer"], distance=q["distance"]) for q in it["questions"]])
               for it in items}

    def keep(tag, results):  # pred, correct and the 10 option log-likelihoods, per question
        for r in results:
            for q, rq in zip(records[r["id"]]["questions"], r["questions"]):
                q[tag] = dict(pred=rq["pred"], correct=rq["correct"], scores=[round(s, 4) for s in rq["scores"]])

    t0 = time.time()
    full = evaluate_quality(model, items, lambda: POLICIES["FullCache"](None, cfg), args.batch, device, dtype)
    keep("full", full)
    n_q = sum(len(r["questions"]) for r in full)
    print(f"{len(items)} items, full cache {time.time() - t0:.0f}s", flush=True)

    summary = dict(meta=dict(split=args.split, n_items=len(items), limit=args.limit, budgets=args.budgets,
                             rows=args.rows, kwargs={r: kwargs[r] for r in args.rows}, batch=args.batch,
                             device=device, dtype=str(dtype), torch=torch.__version__,
                             ckpt=os.path.basename(ckpt), ckpt_sha256=sha256(ckpt),
                             time=time.strftime("%Y-%m-%d %H:%M:%S")),
                   full_cache_accuracy=sum(q["correct"] for r in full for q in r["questions"]) / n_q, rows={})
    for name in args.rows:
        summary["rows"][name] = {}
        for B in args.budgets:
            make = lambda cls=POLICIES[name], B=B, kw=kwargs[name]: cls(B, cfg, **kw)
            t0 = time.time()
            st = evaluate_quality(model, items, make, args.batch, device, dtype)
            q = metrics.quality(full, st, metrics.active_from(make()), metrics.scored_from(make()))
            summary["rows"][name][str(B)] = q
            keep(f"{name}@{B}", st)
            print(f"{name}@{B}: Acc {q['Acc']:.3f} Q {q['Q']:.3f} CI {q['Q_ci95'][0]:.3f}-{q['Q_ci95'][1]:.3f} "
                  f"n {q['n_active']} ({time.time() - t0:.0f}s)", flush=True)

    with open(args.summary, "w") as f:
        json.dump(summary, f, indent=1, default=float)
    if args.records:  # big (per-question scores), so it lives outside student/ and the ZIP
        os.makedirs(os.path.dirname(args.records) or ".", exist_ok=True)
        with open(args.records, "w") as f:
            json.dump(records, f)
    print(f"wrote {args.summary}" + (f" and {args.records}" if args.records else ""))


if __name__ == "__main__":
    main()
