# AI-use disclosure

List every AI tool you used for this project (for example ChatGPT, Claude, Copilot) and what
you used it for. Paste or summarise the important prompts and responses, and how you checked
the output. Also mention the assistance in the main text of your report and include the
prompt-response summaries in a report appendix. If you used no AI tools, write `none` on its
own line below.

| Tool | What for | Which files or report sections | Prompt-response summary | How you checked it |
|---|---|---|---|---|
| Claude (Claude Code, Opus) | Explaining the project handout | none (background) | Asked for an explainer of the project; got a page summarising the tasks, metrics (Q, R, Score) and rubric | Compared with README.md and guidance/grading.md |
| Claude | Tutoring: LLM basics, causal masking, prefill vs decode, the KV cache, eviction policies, [B, H, L, D] shapes | Background for Part 1 and the report | Asked to be taught the background up to the KV cache; got lessons with small worked examples and check questions | Checked against the L8/L9 slides and nanogpt/model.py |
| Claude | Environment setup | none | Asked where and how to install; got the uv, clone and test commands | Ran setup and the public tests |
| Claude | Literature search and exploratory measurements | Model design | Asked which methods fit the harness. Claude discussed H2O, StreamingLLM, TOVA, SnapKV, PyramidKV and KIVI, replayed attention on ten validation stories and compared Window with full-cache decoding. | The hand-off records these as exploratory measurements. The graded comparisons have separate result files. |
| Claude | Submission planning | Project hand-off and report outline | Asked for a hand-off covering the ZIP, NeurIPS format and experiment commands. | Compared the checklist with the project README and `cpen455kv/check.py`. |
| Claude | Experiment setup, analysis and bonus code | Colab notebook, `sockeye/`, `student/results/`, `analysis/`, `bonus/` | Asked for help running experiments off the laptop. Claude prepared the Colab workflow, Sockeye job scripts, per-question evaluation, plotting, failure-case replay and fidelity code. The draft also records an initial Part 2 run on the Mac. | The Sockeye job log identifies the compute platform. The saved Part 2 JSON records a Tesla V100-SXM2-32GB, fp16 and the GPT-2-medium checkpoint hash. The custom analysis scripts also produce JSON. |
| Claude | Leaderboard FLOP rejection and report results | `student/policy.py` (default probe window 8 → 2), `sockeye/fix.slurm`, `sockeye/rerun.slurm`, `analysis/report_figs.py`, report Table 1, Figure 1, FLOP-limit and hidden-benchmark paragraphs, Appendix C | Asked why the leaderboard returned "more GFLOPs than the full cache" and to add the new results to the report. Claude counted GFLOPs per setting with the harness counter (0.7517 vs 0.7478 at B=256), ran a five-setting probe comparison on 512 validation items, set window 2, and wrote the tables and two paragraphs | Re-ran the FLOP count for the final default at all budgets (98.5/96.6/95.6% of full cache), the tests, and checked every table number against the saved JSON outputs |
| OpenAI Codex | Model equations and computation graph | `report/main.tex` | Asked to add concise equations and a graph and compile the report with Tectonic. Codex wrote the equations, drew the figure in LaTeX, and populated the interim full-split tables from the explicitly labeled eight-query run. | Checked the probe length, pooling order, protection rules and eviction size against `student/policy.py`. |


