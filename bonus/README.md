# Bonus: greedy-generation fidelity

How many generated tokens does a compressed cache reproduce before its greedy continuation first
differs from the full cache's? Compared for Window, StreamingLLM, H2O and MyPolicy at B = 64,
128 and 256, plus one setting changed (H2O attention sinks: 0, 1, 4 at B = 128).

Claude helped write the generation and plotting code. Codex reviewed the saved controls, corrected the forced-token selection and drafted the discussion. See [AI_USE.md](../AI_USE.md).

## Hypothesis

This is a retrospective hypothesis. At a fixed budget, a policy that keeps heavily attended old tokens should reproduce more of the full-cache continuation than a recency window. The difference should be easiest to see at 128 slots, where the prompt just fits and the first generated tokens force eviction.

## Protocol

- **Model:** unchanged GPT-2-medium (`checkpoints/gpt2-medium.pt`), the same checkpoint, dtype,
  device and batch size (64) for every run. The checkpoint sha256 is in `results/fidelity.json`
  → `meta`.
- **Items:** the first 128 `cbt-test` items in file order with at least 128 context tokens. The
  IDs and the data file's sha256 are in `meta`.
- **Prompt:** the first 128 tokens of each item.
- **Ingestion:** a 16-token prefill, then the rest of the prompt one token at a time with the
  policy active, through the harness's own `BudgetedKVCache` + `forward_cached`. Full cache uses
  the same schedule.
- **Generation:** 256 greedy (argmax) tokens, policy still active, no stop at EOS. Independent
  continuations, not teacher-forced.
- **Fidelity:** with the first mismatch at generated token d (numbered from 1), m = d − 1. If all
  256 match, m = 256, reported as "no divergence observed within the horizon".
- **Statistics:** mean and median m, a 95% item-bootstrap interval for the mean (1,000
  resamples, seed 0), and the share of continuations matching all 256.
- **Timing:** wall time of generating the first 64 prompts, 3 repeats (median and range), and
  peak memory.
- **Checks:**
  - full cache vs an independent full-cache run must give m = 256 for every item
  - forcing the runner-up token at position 10 must give m = 9 for every item

## Commands

From the repo root, after `source .venv/bin/activate && source scripts/env.sh`:

```bash
python bonus/fidelity.py --out bonus/results/fidelity.json
python bonus/plot_fidelity.py bonus/results/fidelity.json
```

## Results

`results/fidelity.json` is the final Sockeye run with the submitted two-query MyPolicy; `results/fidelity_w8i4.json` is the earlier run with the eight-query probe. Both runs used the original forced-token selection, because the corrected script in this folder was not yet on the cluster. In both, the full-cache repeat matched all 256 tokens on all 128 prompts, and the forced-mismatch check gave the expected prefix of 9 on 125 prompts; the other three matched all 256 (tied fp16 logits ranked the greedy token second). The corrected script excludes the greedy token explicitly and stops if either control fails.

| Policy | B = 64 | B = 128 | B = 256 |
|---|---:|---:|---:|
| Window | 0.0 | 2.0 | 138.1 |
| StreamingLLM | 0.2 | 12.7 | 149.8 |
| H2O | 11.3 | 76.1 | 248.6 |
| MyPolicy (two queries) | 9.2 | 87.6 | 252.9 |

Mean matching prefix m over the 128 prompts (all 256 tokens is the maximum). Per-run intervals, medians, full-match shares, timing and memory are in `results/fidelity.json` and `figures/`.

## Ablation: attention sinks

With H2O at 128 slots, protecting 0, 1 and 4 sinks gave mean matching prefixes of 85.7, 77.4 and 76.1 tokens. The respective 95% intervals were 68.5–103.1, 61.0–94.6 and 58.8–92.9. The point estimates favor zero sinks on these prompts, but the per-setting intervals leave the size of the paired difference unresolved.

## Interpretation

At 128 slots the two-query MyPolicy matched a mean of 87.6 tokens (95% interval 70.5–106.2), versus 76.1 for H2O (58.8–92.9) and 2.0 for Window (2.0–2.1). The eight-query version had matched 100.5 (82.2–119.2). H2O nevertheless matched all 256 tokens on 21 of 128 prompts, compared with 11 for MyPolicy. A longer average prefix and a higher chance of a completely identical continuation reward different parts of the prefix-length distribution.

## Limitation

The experiment follows one greedy continuation per prompt and stops after 256 tokens. A full match at that point gives only a lower bound on when the first difference would occur, and a single different word ends the prefix even if the story still makes sense. The forced-mismatch control failed on three prompts in both saved runs, so those three prompts' check does not confirm the measurement.

## Next experiment

First repeat the two controls on the same 128 prompts with the corrected script. Then compare the two- and eight-query versions on the same longer continuations, holding budget, device, dtype and prompts fixed. Report the paired difference in mean matching length and the fraction still matching at each horizon to see whether either advantage persists.
