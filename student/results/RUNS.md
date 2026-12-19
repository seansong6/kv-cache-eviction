# How every result was produced

All runs: Tesla V100-SXM2-32GB (UBC ARC Sockeye), fp16, locked environment
(`source .venv/bin/activate && source scripts/env.sh`), unchanged `checkpoints/gpt2-medium.pt`.
Each output file records its own device, dtype, torch version and checkpoint sha256 in `meta`.
Written with Claude (Anthropic), see AI_USE.md.

| Result | Command | Output |
|---|---|---|
| Part 2 | `python -m cpen455kv.part2_bench --strict-env --out student/part2_results.json` | `student/part2_results.json` |
| F1-test, F2, F3 (submitted) | `python -m cpen455kv.grade --strict-env --split cbt-test --out validation.json` | `validation.json` |
| F1-val + per-question records | `python student/results/per_question.py --split cbt-val --batch 64 --summary student/results/val_quality.json --records <records>.json` | `student/results/val_quality.json` |
| T1, timed on val | `CPEN455_POLICY=H2O python -m cpen455kv.grade --strict-env --split cbt-val --limit 128 --budgets 256 --config student/results/t1/<v>.yaml --reference-module cpen455kv.policy_base --out student/results/t1/val_<v>.json` (base: no `--config`/`--reference-module`) | `student/results/t1/val_*.json` |
| T1, quality on test | same with `--split cbt-test --skip-timing`, out `test_<v>.json` | `student/results/t1/test_*.json` |
| MyPolicy ablation | `python student/results/per_question.py --split cbt-val --limit 256 --rows MyPolicy --batch 64 --config student/results/abl/<v>.yaml --summary student/results/abl/<v>.json` | `student/results/abl/` |
| Probe rows / interval sweep | same with `--limit 512`, configs in `student/results/fix/` | `student/results/fix/` |
| Bonus | see `bonus/README.md` | `bonus/results/` |

T1 variants `<v>`: interval1, interval32, window1, window32, sink0, sink1, tova (base = config.yaml defaults).
Ablation variants: v1 (as run: window 8, interval 4), recent025, recent075, pool0, pool2, interval8.
Sweep variants: w8i4, w4i4, w4i8, w2i4, w1i4. `validation_w8i4` results from the pre-fix policy are not submitted.

The report's tables and figures were built from these JSON files with a matplotlib script kept
outside the ZIP (matplotlib is not an allowed import under `student/`).
