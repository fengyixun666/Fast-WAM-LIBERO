# Fast-WAM · LIBERO reproduction and inference ablations

I reproduced Fast-WAM on **40 LIBERO tasks and 2,000 rollouts, with 97.15% success**. I profiled action generation, paired outcomes across two planning modes and ran 1,400 additional trials to study sampling and replanning.

[Benchmark reproduction](#benchmark-reproduction)　·　[Latency breakdown](#latency-breakdown)　·　[Variant comparison](#variant-comparison)　·　[Hyperparameter ablations](#hyperparameter-ablations)

**[Project overview ↗](https://fengyixun666.github.io/Fast-WAM-LIBERO/)**　 / 　**[Explore results ↗](https://fengyixun666.github.io/Fast-WAM-LIBERO/report.html)**　 / 　**[Watch videos ↗](https://fengyixun666.github.io/Fast-WAM-LIBERO/showcase.html)**　 / 　[中文](README.md)

[![Fast-WAM on LIBERO. 1,943 of 2,000 successful rollouts across 40 tasks.](assets/libero-study.svg)](https://fengyixun666.github.io/Fast-WAM-LIBERO/)

## Benchmark reproduction

I checked the native 5B video / 1B action MoT, the 3×3 block attention mask and the checkpoint’s `sigma_shift=5.0`. I distributed tasks across A800s, using four GPUs on resume. Each suite contains ten tasks with 50 trials per task.

| LIBERO suite | Spatial | Object | Goal | Long | Total |
|---|---:|---:|---:|---:|---:|
| Completed | 487/500 | 499/500 | 483/500 | 474/500 | **1,943/2,000** |
| Success | 97.4% | 99.8% | 96.6% | 94.8% | **97.15%** |

[Table 2 of the paper](https://arxiv.org/html/2603.16666v1#S4.T2) reports 97.6%. Long accounted for 26 of the 57 failures. Three tasks (Goal 3, Long 4 and Long 6) accounted for 22. All 57 failures reached the action limit. I counted the 400 pilot, 400 variant and 1,400 ablation rollouts separately.

![LIBERO](assets/media/suites.jpg)

### Three timeouts, three different failures

| Replay | Observation | What the two cameras show |
|---|---|---|
| [▶ Goal 3 · 17](https://fengyixun666.github.io/Fast-WAM-LIBERO/showcase.html?lang=en#drawer) | Task order | The robot lifts the bowl before opening the drawer and holds it above the closed cabinet. |
| [▶ Goal 9 · 16](https://fengyixun666.github.io/Fast-WAM-LIBERO/showcase.html?lang=en#bottle) | Empty grasp | The bottle stays upright on the table while the empty gripper hovers over the rack until timeout. |
| [▶ Long 6 · 10](https://fengyixun666.github.io/Fast-WAM-LIBERO/showcase.html?lang=en#occlusion) | Self-occlusion | After placing the mug, the forearm blocks the pudding in the fixed view. Only a corner remains in the wrist view. Repeated adjustments end without a grasp. |

I checked each subtask against the frames, from meeting the grasp preconditions to actually lifting the object and reacquiring the next target.

### How the action expert can skip future video

![Action expert](assets/attention.svg)

The 5B video expert learns to predict visual changes. The 1B action expert uses the current observation. Their hidden states meet in attention. Each row of the native training mask shows which groups a query can read.

| Query | Current · 98 tokens | Future · 196 | Action · 32 |
|---|:---:|:---:|:---:|
| Current | ✓ | — | — |
| Future | ✓ | ✓ | — |
| Action | ✓ | — | ✓ |

Allow the current frame to read the future and a two-layer path can leak future information into actions. The [mask tracer](tools/attention_mask.py) makes this dependency testable. [Architecture](docs/architecture.md)

<details>
<summary>Why did 2,000 rollouts produce 2,019 videos?</summary>

The evaluator saves individual videos but records results after a full task. When I resumed with four workers, Spatial task 4 restarted after 19 trials. Joining on suite, task and trial ID identified the extra recordings for indices 0–18. Scores come from the final task records.

[Audit script](tools/audit_recordings.py) · [Video manifest](data/recordings.csv) · [Protocol](docs/evaluation.md)

</details>

<details>
<summary>Reproduction issues</summary>

| Symptom | Diagnosis and verification |
|---|---|
| LIBERO installed but import failed | The editable installer generated an empty package mapping. Compatibility mode restored imports outside the source tree. All four suites loaded and offscreen rendering passed. |
| Read-only cache error at step 31 | The first 30 steps settle the scene. Step 31 triggers policy compilation. Moving the Triton and Inductor caches to writable directories allowed the Spatial smoke test to finish. |
| Task times covered different suites | Restricting both runs to Goal and Long gives 92.91 seconds per task at ten steps and 88.34 at five. Model latency was measured separately. |

</details>

## Latency breakdown

I used CUDA events on an A800 with five warm-ups and 20 measurements per function. The native checkpoint generated 32 actions with ten denoising steps.

| Change | Scope | Mean latency | Speedup |
|---|---|---:|---:|
| Recompute visuals → reuse first-frame K/V | Video and action core | 850.69 → 468.34 ms | **1.82×** |
| Compile the cached path | Same core | 468.34 → 75.78 ms | **6.18×** |
| Compile action denoising | Ten action updates | 426.20 → 59.57 ms | **7.16×** |
| Compile with K/V active on both sides | Full model call with cached text | 484.85 → 92.38 ms | **5.25×** |

A single visual pass supplies the K/V tensors for all ten action updates. Compilation optimizes each pass and can reduce launch overhead through CUDA Graphs. Combining caching and compilation accelerated the core **11.23×**. [Measurements](data/timing.csv) · [Profiler](tools/profile_latency.py) · [Run history](docs/engineering.md)

### Time per stage

| Execution | Text | VAE | Visual K/V prefill | Action loop | Model call with cached text |
|---|---:|---:|---:|---:|---:|
| Eager | 26.06 | 8.27 | 42.14 | 426.20 | 484.85 |
| torch.compile | 26.54 | 8.14 | 16.21 | 59.57 | **92.38** |

Independent means in ms. Both paths use the visual cache. Action denoising remained the largest measured component, motivating the step sweep below.

## Variant comparison

**What does predicting future video buy?** Optional-IDM alternates between two conditioning masks during training. Its two inference paths share one checkpoint. I ran 100 pairs on Goal and 100 on Long, **400 rollouts** in total.

Both modes used the same Optional-IDM checkpoint and a sampling shift of 1. The robot executes ten actions from each 32-action plan before observing again.

| Inference path | Goal | Long | Total | Mean model call |
|---|---:|---:|---:|---:|
| Current frame | 97/100 | 95/100 | **192/200** | **132.19 ms** |
| Generate future video first | 97/100 | 96/100 | **193/200** | **424.31 ms** |

**I would start with the first-frame policy.** Both modes succeeded in 187 pairs and failed in two. Explicit video prediction recovered six failures, lost five successes and cost roughly 292 ms more per call. Repeating the eleven affected initializations would help identify which gains persist.

*Separate A800 runs with cached text and ten action denoising steps. [Profiling details](docs/engineering.md).*

The 5B backbone processes 98 visual tokens once in the first-frame path. The video path processes 294 tokens for ten denoising steps plus one cache prefill, a **33× token count**. The same-checkpoint latency ratio was **424.31 / 132.19 ≈ 3.21×**. The 4.59× ratio uses the separate native checkpoint at 92.38 ms.

### Two 9/10 scores hide different failures

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/mug-pudding.mp4"><img src="assets/media/paired.gif" width="840" alt="White mug and chocolate pudding. Rows are initializations 2 and 9. The two modes fail on opposite trials."></a>
</p>

*Place the mug on the plate, then the pudding to its right. The first-frame policy succeeds in the top row, the video-conditioned policy in the bottom row. Click any preview for the full clip.*

The two reversals cancel out on Long task 6. To see how often that happened, I joined the Goal and Long outcomes by suite, task and initialization ID.

![Paired outcomes and mean latency](assets/overview.svg)

[![Accelerated preview of 11 paired runs](assets/media/changes.gif)](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/changes.mp4)

*All 11 reversals in 66 seconds. [Chapter index](docs/media.md) · [Task-level results](data/tasks.csv)*

### Two moka pots on the stove

[![Accelerated four-way moka pot comparison](assets/media/moka-pots.gif)](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/moka-pots.mp4)

*Trials 4 and 8. The first-frame policy runs on the left. Watch where the second pot ends up.*

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/prediction.mp4"><img src="assets/media/prediction.gif" width="510" alt="Two moka pots on the stove. Prediction above, simulation below."></a>
</p>

*Trial 5. Forecasts above, simulator observations below. Each prediction window compares up to three frames at offsets 0, 4 and 8. The mean PSNR of 30.55 dB includes the current observation. The simulator judges placement.*

## Hyperparameter ablations

Denoising determines how often the model refines a plan. Replanning determines how many actions the robot takes before looking again. I varied both parameters and the sampling shift in separate sweeps. Seven settings each used 200 trials. The reference reused the same two suites from the pilot.

![Denoising and replanning sweeps](assets/tradeoffs.svg)

- **Denoising.** Five steps took **62.69 ms** per call (1.47×, 96.0% success) with cached text and completed 192/200 trials. Ten steps took 92.38 ms and completed 191/200.
- **Replanning.** Executing 5, 10, 16 or 32 actions per observation yielded 91.0%, **95.5%**, 93.0% and 89.0% success respectively.
- **Sampling shift.** Shifts 5.0 and 1.0 completed 191 and 190 trials. I kept the original checkpoint's 5.0 setting.

| Sweep | Values | Successes per 200 trials |
|---|---|---|
| Denoising steps | 2 / 5 / 10 / 20 | 190 / **192** / 191 / 191 |
| Replanning interval | 5 / 10 / 16 / 32 | 182 / **191** / 186 / 178 |
| Sampling shift | 1.0 / 5.0 | 190 / **191** |

### Recompute the results

[Evaluation command planner](tools/plan_libero.py) · [Setup and checkpoints](docs/reproduction.md) · [Run history](docs/engineering.md) · [Attention paths](docs/architecture.md) · [Video index](docs/media.md)

```bash
python -m fastwam_eval
python -m tools.audit_recordings
python -m tools.attention_mask --layers 2 --open-current
python -m tools.explore
python -m unittest discover -s tests
```

Use Python 3.10+ with the standard library. Open `outputs/report.html` locally to inspect individual results, or [showcase.html](showcase.html) to replay the videos. [Upstream](https://github.com/yuantianyuan01/FastWAM) · [Paper](https://arxiv.org/abs/2603.16666) · [Contributions](PROVENANCE.md)
