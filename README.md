# KV cache eviction for GPT-2

A KV cache for GPT-2-medium, and a policy for choosing which tokens to keep when the cache is full. Course project for CPEN 455 (Deep Learning) at UBC, 2026.

**[Report (PDF)](report.pdf)** · **[Project page](https://seansong6.github.io/projects/kv-cache-eviction/)**

## Results

Share of full-cache accuracy each policy keeps, on up to 2,494 fill-in-the-blank questions from the Children's Book Test:

| Policy | 64 tokens | 128 tokens | 256 tokens | Score |
|---|---:|---:|---:|---:|
| Window (most recent only) | 0.133 | 0.139 | 0.293 | 0.188 |
| StreamingLLM | 0.461 | 0.462 | 0.580 | 0.456 |
| H2O | 0.595 | 0.784 | 0.928 | 0.769 |
| **MyPolicy** | 0.589 | 0.807 | 0.956 | **0.781** |

Score averages accuracy kept × relative speed over the three cache sizes. On the course's hidden benchmark the order flipped: MyPolicy scored 0.441 and H2O scored 0.473.

The cache itself makes batched generation 5.14× faster than no cache (batch 16, Tesla V100).

## How MyPolicy works

It starts from [H2O](https://arxiv.org/abs/2306.14048), which keeps the tokens that have received the most attention, and changes three things:

- **Neighbours share scores,** so a name split into several tokens is more likely to stay whole.
- **Recent tokens get half the cache** at every size, not a fixed 32.
- **It scores with two recent queries, not eight,** which keeps it under the full cache's compute.

## Where to look

| Path | What it is |
|---|---|
| [`student/kv_cache.py`](student/kv_cache.py) | KV cache and cached generation |
| [`student/policy.py`](student/policy.py) | H2O and MyPolicy |
| [`student/my_tests/`](student/my_tests) | Regression tests for the bugs planted in the starter code |
| [`student/results/`](student/results) | Raw results and the command behind each table |
| [`analysis/`](analysis), [`bonus/`](bonus) | Figures, the failure case, and a generation-fidelity experiment |
| [`AI_USE.md`](AI_USE.md) | AI-use log submitted with the project |

## Run it

```bash
bash scripts/setup_t4.sh          # add --cpu on a laptop without a GPU
source .venv/bin/activate
source scripts/env.sh
python -m pytest tests student/my_tests -q
```

Two course checks are expected to fail here. One needs my written concept answers, which I left out, and the other only passes while `AI_USE.md` is blank.

## Credits

The course team supplied the harness, data, tests and starter code (`cpen455kv/`, `nanogpt/`, `tests/`, `data/`, `scripts/`). Their original README is in [COURSE_README.md](COURSE_README.md), and the upstream repo is [DSL-Lab/CPEN455-Project-2026W1](https://github.com/DSL-Lab/CPEN455-Project-2026W1). The model code is based on [nanoGPT](https://github.com/karpathy/nanoGPT). Course code and nanoGPT are MIT licensed, and the Children's Book Test data is GNU FDL 1.3.
