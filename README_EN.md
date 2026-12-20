# Fast-WAM on LIBERO

[中文](README.md) · [Engineering log](docs/engineering.md) · [Video index](docs/media.md) · [Attention paths](docs/architecture.md) · [Reproduction guide](docs/reproduction.md)

I reproduced the four LIBERO suites with released Fast-WAM weights, reaching **1,943 successes in 2,000 trials (97.15%)**. A separate comparison uses the same Optional-IDM checkpoint for both inference paths to measure what explicit video generation costs and which outcomes change.

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/mug-pudding.mp4"><img src="assets/media/paired.gif" width="840" alt="White mug and chocolate pudding. Rows are initializations 2 and 9. The two modes fail on opposite trials."></a>
</p>

*Long task 6. Left column uses the first frame. Right column generates video. Each cell shows the external and wrist cameras. The preview samples simulation frames. HELD marks the final frame of an episode that finished earlier.*

[All 11 changed pairs · 66 s](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/changes.mp4) · [Mug and pudding](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/mug-pudding.mp4) · [Full moka pot comparison](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/moka-pots.mp4) · [Prediction and simulator](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/prediction.mp4)

## Two 9/10 scores, two different failures

Long task 6 requires placing the white mug on the plate and the chocolate pudding to its right. The two modes used the same ten initialization indices. Each failed once.

- **Trial 2** succeeded with first-frame conditioning. The generated-video path reached the 700-step limit.
- **Trial 9** reversed that outcome. The generated-video path succeeded and the first-frame path timed out.

Across 200 matched Goal and Long trials, video generation turned **six failures into successes and five successes into failures**. The other 189 outcomes stayed the same.

**All 11 changed outcomes.** Each pair shares a task and initialization. Click the preview for the full 66-second reel.

[![Accelerated preview of 11 paired runs](assets/media/changes.gif)](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/changes.mp4)

![A matched outcome matrix for 200 rollouts with a separate latency comparison](assets/overview.svg)

The two modes completed **192/200 and 193/200 trials**. In a separate A800 benchmark with pre-encoded text, the mean call times were 132.19 and 424.31 ms. The video path took **3.21× as long**. Compilation settings also differed between the two paths. A net gain of one trial is insufficient to establish a reliable improvement.

## Main LIBERO evaluation

The original Fast-WAM checkpoint ran on four suites with ten tasks per suite and 50 trials per task. The images show the first and last recorded frames of one successful trial per suite. Each column reports the full 500-trial result.

![Examples from Spatial, Object, Goal and Long](assets/media/suites.jpg)

Long accounted for **26 of the 57 failures**. The main score comes from completed task records. The 400 pilot trials and 1,800 ablation trials are reported separately.

[Task results](data/tasks.csv) · [Run history and restart behavior](docs/engineering.md) · [Scoring protocol](docs/evaluation.md)

### Reproduction issues

| Symptom | Diagnosis and verification |
|---|---|
| LIBERO installed but import failed | The editable installer generated an empty package mapping. Compatibility mode restored imports outside the source tree. All four suites loaded and offscreen rendering passed. |
| Read-only cache error at step 31 | The first 30 steps settle the scene. Step 31 triggers policy compilation. Moving the Triton and Inductor caches to writable directories allowed the Spatial smoke test to finish. |
| Task times covered different suites | Restricting both runs to Goal and Long gives 92.91 seconds per task at ten steps and 88.34 at five. Model latency was measured separately. |

<details>
<summary>Run history · Why 2,000 trials produced 2,019 videos</summary>

The evaluator saves videos after each trial and writes a task result after all 50 trials. Before the switch to four workers, Spatial task 4 had already produced 19 videos. The task restarted at trial 0, leaving two recordings for each index from 0 to 18. The original score was computed from the task records.

[Recording index](data/recordings.csv) · [Audit script](tools/audit_recordings.py)

</details>

## Inference latency and ablations

| Configuration change | Measurement | Mean on one A800 |
|---|---|---:|
| Repeated vision → KV reuse and compilation | Original checkpoint, 10 steps, visual and action core | 850.69 → 75.78 ms |
| Eager → compiled, KV reused in both | Original checkpoint, cached-text model call | 484.85 → 92.38 ms |
| First frame → generated video | One Optional-IDM checkpoint, cached-text model call | 132.19 → 424.31 ms |

The **11.23×** core ratio combines caching and compilation. The **5.25×** model-call ratio starts from a baseline that already uses KV reuse. Both exclude simulation. The sweeps below vary denoising steps and replanning intervals separately.

![Denoising steps and replanning intervals on 200 matched Goal and Long trials](assets/tradeoffs.svg)

## Forecasts and simulator observations

**Two moka pots · rollouts.** Rows show trials 4 and 8. The first-frame policy is on the left and explicit video prediction on the right.

[![Accelerated four-way moka pot comparison](assets/media/moka-pots.gif)](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/moka-pots.mp4)

**Same task · forecast and simulated observation**

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/prediction.mp4"><img src="assets/media/prediction.gif" width="510" alt="Two moka pots on the stove. Prediction above, simulation below."></a>
</p>

*Long task 8, trial 5. Top row is predicted video. Bottom row is the simulator. Each row contains the external and wrist views.*

The policy replans after ten actions. With a stride of four, each full evaluation window contains the current image and observations after actions four and eight. The **30.55 dB** clip average includes the current image. The simulator determines task completion.

## Recompute the tables and explore failure cases

Use Python 3.10+ from the repository root. These commands need only the standard library.

```bash
python -m fastwam_eval
python -m tools.audit_recordings
python -m tools.explore
python -m tools.attention_mask --layers 2 --open-current
python -m unittest discover -s tests
```

- Open `outputs/report.html`, choose Long and inspect task 6. Task and trial IDs start at zero.
- Open [showcase.html](showcase.html) in a local copy of the repository for the video gallery.
- The [command planner](tools/plan_libero.py) and [model profiler](tools/profile_latency.py) default to previews. Running new experiments requires the [upstream environment and weights](docs/reproduction.md).

The [upstream Fast-WAM project](https://github.com/yuantianyuan01/FastWAM) provides the model, weights, KV reuse and compiler paths. I worked on simulation setup, ablations, latency profiling and outcome validation. [Contributions and sources](PROVENANCE.md) · [Paper](https://arxiv.org/abs/2603.16666)
