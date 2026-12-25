[![Fast-WAM on LIBERO. 1,943 of 2,000 successful rollouts across 40 tasks.](assets/libero-study.svg)](https://fengyixun666.github.io/Fast-WAM-LIBERO/)

**[Project overview ↗](https://fengyixun666.github.io/Fast-WAM-LIBERO/)**　 / 　**[Explore results ↗](https://fengyixun666.github.io/Fast-WAM-LIBERO/report.html)**　 / 　**[Watch videos ↗](https://fengyixun666.github.io/Fast-WAM-LIBERO/showcase.html)**　 / 　[中文](README.md)

# Is future video worth generating before each action plan?

I reproduced Fast-WAM on **2,000 rollouts** across four LIBERO suites. I then used a separate Optional-IDM checkpoint to isolate two inference modes and paired their outcomes by initial state. Explicit video prediction yielded **one additional success in 200 pairs**, with **3.21×** the mean latency per model call.

## Two 9/10 scores hide different failures

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/mug-pudding.mp4"><img src="assets/media/paired.gif" width="840" alt="White mug and chocolate pudding. Rows are initializations 2 and 9. The two modes fail on opposite trials."></a>
</p>

*Place the mug on the plate, then the pudding to its right. The first-frame policy succeeds in the top row, the video-conditioned policy in the bottom row. Click any preview for the full clip.*

The two reversals cancel out on Long task 6. To see how often that happened, I joined the Goal and Long outcomes by suite, task and initialization ID.

## Eleven pairs changed outcome

Both modes used the same Optional-IDM checkpoint and a sampling shift of 1. The robot executes ten actions from each 32-action plan before observing again.

| Inference path | Goal | Long | Total | Mean model call |
|---|---:|---:|---:|---:|
| Current frame | 97/100 | 95/100 | **192/200** | **132.19 ms** |
| Generate future video first | 97/100 | 96/100 | **193/200** | **424.31 ms** |

**I would start with the first-frame policy.** Both modes succeeded in 187 pairs and failed in two. Explicit video prediction recovered six failures, lost five successes and cost roughly 292 ms more per call. Repeating the eleven affected initializations would help identify which gains persist.

*Separate A800 runs with cached text and ten action denoising steps. [Profiling details](docs/engineering.md).*

![Paired outcomes and mean latency](assets/overview.svg)

[![Accelerated preview of 11 paired runs](assets/media/changes.gif)](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/changes.mp4)

*All 11 reversals in 66 seconds. [Chapter index](docs/media.md) · [Task-level results](data/tasks.csv)*

## How the action expert can skip future video

![Action expert](assets/attention.svg)

The 5B video expert learns to predict visual changes. The 1B action expert uses the current observation. Their hidden states meet in attention. Each row of the native training mask shows which groups a query can read.

| Query | Current · 98 tokens | Future · 196 | Action · 32 |
|---|:---:|:---:|:---:|
| Current | ✓ | — | — |
| Future | ✓ | ✓ | — |
| Action | ✓ | — | ✓ |

Allow the current frame to read the future and a two-layer path can leak future information into actions. The [mask tracer](tools/attention_mask.py) makes this dependency testable. Optional-IDM trains with two conditioning masks so that a single checkpoint supports both inference modes. [Architecture](docs/architecture.md)

## Reproducing LIBERO and profiling the model

I ran 50 trials per task with the original checkpoint and `sigma_shift=5.0`. The policy completed **1,943 of 2,000 rollouts (97.15%)**. Long accounted for 26 of 57 failures.

<details>
<summary>Why did 2,000 rollouts produce 2,019 videos?</summary>

The evaluator saves individual videos but records results after a full task. When I resumed with four workers, Spatial task 4 restarted after 19 trials. Joining on suite, task and trial ID identified the extra recordings for indices 0–18. Scores come from the final task records.

[Audit script](tools/audit_recordings.py) · [Video manifest](data/recordings.csv) · [Protocol](docs/evaluation.md)

</details>

![Start and end frames from four suites](assets/media/suites.jpg)

### Visual reuse and compilation

I used CUDA events on an A800 with five warm-ups and 20 measurements per function. The native checkpoint generated 32 actions with ten denoising steps.

| Change | Scope | Mean latency | Speedup |
|---|---|---:|---:|
| Recompute visuals → reuse first-frame K/V | Video and action core | 850.69 → 468.34 ms | **1.82×** |
| Compile the cached path | Same core | 468.34 → 75.78 ms | **6.18×** |
| Compile action denoising | Ten action updates | 426.20 → 59.57 ms | **7.16×** |
| Compile with K/V active on both sides | Full model call with cached text | 484.85 → 92.38 ms | **5.25×** |

A single visual pass supplies the K/V tensors for all ten action updates. Compilation optimizes each pass and can reduce launch overhead through CUDA Graphs. Combining caching and compilation accelerated the core **11.23×**. [Measurements](data/timing.csv) · [Profiler](tools/profile_latency.py) · [Run history](docs/engineering.md)

## 1,400 additional trials on Goal and Long

Denoising determines how often the model refines a plan. Replanning determines how many actions the robot takes before looking again. I varied both parameters and the sampling shift in separate sweeps. Seven settings each used 200 trials. The reference reused the same two suites from the pilot.

![Denoising and replanning sweeps](assets/tradeoffs.svg)

- **Denoising.** Five steps took **62.69 ms** per call with cached text and completed 192/200 trials. Ten steps took 92.38 ms and completed 191/200.
- **Replanning.** Executing 5, 10, 16 or 32 actions per observation yielded 91.0%, **95.5%**, 93.0% and 89.0% success respectively.
- **Sampling shift.** Shifts 5.0 and 1.0 completed 191 and 190 trials. I kept the original checkpoint's 5.0 setting.

## Two moka pots on the stove

[![Accelerated four-way moka pot comparison](assets/media/moka-pots.gif)](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/moka-pots.mp4)

*Trials 4 and 8. The first-frame policy runs on the left. Watch where the second pot ends up.*

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/prediction.mp4"><img src="assets/media/prediction.gif" width="510" alt="Two moka pots on the stove. Prediction above, simulation below."></a>
</p>

*Trial 5. Forecasts above, simulator observations below. Each prediction window compares up to three frames at offsets 0, 4 and 8. The mean PSNR of 30.55 dB includes the current observation. The simulator judges placement.*

## Recompute the results

[Setup and checkpoints](docs/reproduction.md) · [Run history](docs/engineering.md) · [Attention paths](docs/architecture.md) · [Video index](docs/media.md)

```bash
python -m fastwam_eval
python -m tools.audit_recordings
python -m tools.attention_mask --layers 2 --open-current
python -m tools.explore
python -m unittest discover -s tests
```

Use Python 3.10+ with the standard library. Open `outputs/report.html` locally to inspect individual results, or [showcase.html](showcase.html) to replay the videos. [Upstream](https://github.com/yuantianyuan01/FastWAM) · [Paper](https://arxiv.org/abs/2603.16666) · [Contributions](PROVENANCE.md)
