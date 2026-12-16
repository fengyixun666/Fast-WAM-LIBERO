# Fast-WAM on LIBERO

[中文](README_CN.md) · [Evaluation protocol](docs/evaluation.md) · [Reproduction guide](docs/reproduction.md) · [Attention paths](docs/architecture.md) · [Upstream](https://github.com/yuantianyuan01/FastWAM)

**1,943 successes in 2,000 rollouts (97.15%).** This independent reproduction uses released Fast-WAM weights. It investigates a narrower question with a second, switchable checkpoint. How often does generating future frames change the outcome of a manipulation task, and what does it cost at inference time?

![Paired LIBERO outcomes. Of 200 matched trials, six improved, five regressed and 189 stayed the same. Cached-text model latency was 132.19 ms vs 424.31 ms.](assets/overview.svg)

## Inspect the evidence

Python 3.10+ and the standard library are sufficient. Run from the repository root.

```bash
python -m fastwam_eval
python -m tools.explore
python -m unittest discover -s tests
```

Open **`outputs/report.html`** locally. Select Goal or Long, switch between denoising, replanning and model variants, and select a trial to see the task and direction of change. The file works offline. For machine-readable summaries use `python -m fastwam_eval --json`.

The commands recompute the published results from [task outcomes](data/tasks.csv) and [timing measurements](data/timing.csv). To run new rollouts or measure latency with local weights, see [the model-side instructions](docs/reproduction.md).

## Two questions, two protocols

### How well does the released policy perform?

The main checkpoint was evaluated on 40 tasks with 50 initializations per task. The analysis counts each suite, task and trial index once. This matters here because the recording directory contained 19 extra copies of existing trial IDs.

| Suite | Successes | Failures | Success rate |
|---|---:|---:|---:|
| Spatial | 487 / 500 | 13 | 97.4% |
| Object | 499 / 500 | 1 | 99.8% |
| Goal | 483 / 500 | 17 | 96.6% |
| Long | 474 / 500 | 26 | 94.8% |
| **All** | **1,943 / 2,000** | **57** | **97.15%** |

The repository also includes a 400-rollout pilot and 1,800 ablation rollouts. Those reuse tasks and initialization indices. The main score uses only the first table's 2,000 trials.

### Does explicit video generation change the result?

Hold the **Optional-IDM checkpoint** fixed. On the same 200 Goal and Long indices, switch from first-frame conditioning to explicit video generation. The latter solved six previously failed trials and failed five previously solved ones. The net change was **one success**. Small differences here warrant repeat runs with more seeds.

| Optional-IDM path | Goal | Long | Total | Cached-text call |
|---|---:|---:|---:|---:|
| First frame | 97 | 95 | 192 / 200 | 132.19 ms |
| Generate video | 97 | 96 | 193 / 200 | 424.31 ms |

The **3.21×** ratio uses a separate, single-A800 model benchmark. It includes the work each inference path performs. The two paths use different compilation options. The result cannot isolate a universal cost per video frame.

## Where time goes

| Original Fast-WAM, 10 denoising steps | Reference | Optimized | Ratio |
|---|---:|---:|---:|
| Visual and action core, repeated vision → KV reuse plus compilation | 850.69 ms | 75.78 ms | 11.23× |
| Model call with pre-encoded text, KV reuse in both modes | 484.85 ms | 92.38 ms | 5.25× |

The second row starts from a faster baseline. Both omit simulation and robot execution. The measurements quantify upstream optimizations. The [new profiler](tools/profile_latency.py) measures model calls and stores individual samples. It defaults to a preview. The historical core comparison used a separate component harness.

## Explore a mechanism

```bash
python tools/attention_mask.py --layers 2 --open-current
python tools/plan_libero.py --preset steps-5 --suite libero_goal --task 3
python tools/profile_latency.py --variant optional-idm
```

The first command demonstrates how opening a single attention edge can create a two-layer path from future video into actions. The others print plans without starting GPU work. See [architecture and code locations](docs/architecture.md) for the distinction between training and inference.

[Data provenance and credits](PROVENANCE.md) · [Fast-WAM paper](https://arxiv.org/abs/2603.16666) · [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
