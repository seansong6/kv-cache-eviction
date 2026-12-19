"""Failure case for the report: a question full cache answers correctly and MyPolicy gets wrong.

1. Pick a candidate from the per-question records (full right, MyPolicy wrong, answer in context).
2. Replay that story through the graded harness with MyPolicy logging when the answer's last
   mention was evicted (step, layer, heads) and its score against the cut-off at that moment.
3. Controlled intervention: same run with the mention's positions protected, plus a control that
   protects the same number of random positions instead.
Written with Claude (Anthropic). Codex added raw attention, the score-based cutoff and run metadata. See AI_USE.md.

    python analysis/failure_case.py --budget 128 [--item cbt-ne-validation-0123]
"""
import argparse
import json
import os
import random
import re

import torch

from cpen455kv import env
from cpen455kv.data import SPLIT_FILES, encoder, load_split
from cpen455kv.harness import evaluate_batch
from cpen455kv.policy_base import FullCache
from cpen455kv.weights import load_model
from student.policy import MyPolicy


def mention_span(ctx, answer):
    """Token indices (first, last) of the last whole-word mention of `answer`, like data.answer_distance."""
    enc = encoder()
    text = enc.decode(ctx)
    found = list(re.finditer(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", text))
    if not found:
        return None
    start_b = len(text[:found[-1].start()].encode("utf-8"))
    end_b = len(text[:found[-1].end()].encode("utf-8"))
    first, off = None, 0
    for i, tok in enumerate(ctx):
        off += len(enc.decode_single_token_bytes(tok))  # byte offset where token i ends
        if first is None and off > start_b:
            first = i
        if off >= end_b:
            return first, i
    return None


class Logged(MyPolicy):
    """MyPolicy that can protect chosen positions and logs when watched positions get evicted."""

    def __init__(self, budget, cfg, watch=(), protect=(), **kw):
        super().__init__(budget, cfg, **kw)
        self.watch, self.protect, self.log = list(watch), torch.tensor(sorted(protect), dtype=torch.long), []

    def scores(self, layer, k, v, pos, probe):
        def record_probe(window):
            attention = probe(window)
            self.last_attention = attention[0, :, -1, :]
            return attention

        s = super().scores(layer, k, v, pos, record_probe if self.watch else probe)
        if len(self.protect):  # the intervention: these positions always win the top-k
            s = s.masked_fill(torch.isin(pos, self.protect.to(pos.device)), float("inf"))
        self._last = s
        return s

    def on_step(self, layer, k, v, pos, step, probe):
        idx = super().on_step(layer, k, v, pos, step, probe)
        if idx is None or not self.watch:
            return idx
        kept = pos.gather(-1, idx)[0]  # [H, M] positions this layer keeps, single story
        s, p0 = self._last[0], pos[0]
        for p in self.watch:
            lost = ((p0 == p).any(-1) & ~(kept == p).any(-1)).nonzero().flatten().tolist()
            for h in lost:
                selected = kept[h]
                by_score = (selected >= self.sink) & (selected <= p0[h].max() - self.recent)
                cut = s[h].gather(0, idx[0, h])[by_score].min().item() if by_score.any() else None
                self.log.append(dict(step=step, layer=layer, head=h, pos=p,
                                     score=s[h][p0[h] == p].item(), cutoff=cut,
                                     last_query_attention=self.last_attention[h][p0[h] == p].item()))
        return idx


def run(model, item, policy, device, dtype):
    r = evaluate_batch(model, [item], policy, device, dtype)[0]["questions"][0]
    return dict(pred=r["pred"], correct=r["correct"], scores=[round(x, 3) for x in r["scores"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="analysis/val_per_question.json")
    ap.add_argument("--split", default="cbt-val")
    ap.add_argument("--budget", type=int, default=128)
    ap.add_argument("--item", default=None)
    ap.add_argument("--out", default="analysis/failure_case.json")
    args = ap.parse_args()
    B = args.budget

    rec = json.load(open(args.records))
    tag = f"MyPolicy@{B}"
    cands = [(iid, q["distance"]) for iid, r in rec.items() if r["ctx_len"] >= B + 2 for q in r["questions"]
             if tag in q and q["full"]["correct"] and not q[tag]["correct"] and q["distance"] is not None]
    cands.sort(key=lambda c: -c[1])  # far mentions first: those are the ones eviction can lose
    print(f"{len(cands)} candidates at B = {B}; farthest: {cands[:5]}")
    iid = args.item or cands[0][0]

    raw = next(json.loads(line) for line in open(os.path.join(env.data_dir(), SPLIT_FILES[args.split]))
               if json.loads(line)["id"] == iid)
    item = next(it for it in load_split(args.split) if it["id"] == iid)
    q = raw["questions"][0]
    span = mention_span(item["ctx"], q["answer"])
    watch = list(range(span[0], span[1] + 1))
    print(f"item {iid}: answer {q['answer']!r}, last mention at positions {watch} of {len(item['ctx'])}")

    device, dtype = env.get_device(), env.get_dtype(env.get_device())
    model = load_model(env.default_ckpt(), device, dtype)
    cfg = model.config
    full = run(model, item, FullCache(None, cfg), device, dtype)
    logged = Logged(B, cfg, watch=watch)
    mine = run(model, item, logged, device, dtype)
    fix = run(model, item, Logged(B, cfg, protect=watch), device, dtype)
    rng = random.Random(0)
    others = [p for p in range(16, len(item["ctx"]) - 1) if p not in watch]
    ctrl_pos = sorted(rng.sample(others, len(watch)))
    ctrl = run(model, item, Logged(B, cfg, protect=ctrl_pos), device, dtype)

    first_drop = {}
    for e in logged.log:  # first time each (layer, head) lost a mention token
        first_drop.setdefault((e["layer"], e["head"]), e)
    out = dict(item=iid, budget=B, device=device, dtype=str(dtype), split=args.split,
               checkpoint=env.file_sha256(env.default_ckpt()),
               checkpoint_state=env.checkpoint_state_sha256(env.default_ckpt()), probe_window=logged.window,
               answer=q["answer"], options=q["options"], gold=q["options"].index(q["answer"]),
               mention_positions=watch, ctx_len=len(item["ctx"]), distance=item["questions"][0]["distance"],
               full=full, mypolicy=mine, protect_mention=fix, control_positions=ctrl_pos, protect_random=ctrl,
               evictions=len(logged.log), heads_that_lost_it=len(first_drop),
               first_drops=sorted(first_drop.values(), key=lambda e: e["step"])[:20])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    names = q["options"]
    for label, r in [("full cache", full), ("MyPolicy", mine), ("MyPolicy + mention protected", fix),
                     ("MyPolicy + random protected", ctrl)]:
        print(f"{label:30s} picks {names[r['pred']]!r:14s} correct={r['correct']}  "
              f"gold ll {r['scores'][out['gold']]:.2f}  picked ll {r['scores'][r['pred']]:.2f}")
    print(f"mention evicted in {len(first_drop)} of {cfg.n_layer * cfg.n_head} (layer, head) pairs; wrote {args.out}")


if __name__ == "__main__":
    main()
