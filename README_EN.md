# Fast-WAM on LIBERO

[中文](README.md) · [Engineering log](docs/engineering.md) · [Video index](docs/media.md) · [Attention paths](docs/architecture.md) · [Reproduction guide](docs/reproduction.md)

I evaluated released Fast-WAM weights across **40 tasks and 2,000 rollouts**, reaching **97.15%** success. I then asked a narrower question with a switchable checkpoint. When the policy generates future video before predicting actions, which tasks does it solve differently, and what does the extra computation cost?

<p align="center">
  <a href="assets/media/mug-pudding.mp4"><img src="assets/media/paired.gif" width="840" alt="White mug and chocolate pudding. Rows are initializations 2 and 9. The two modes fail on opposite trials."></a>
</p>

*Long task 6. Left column uses the first frame. Right column generates video. Each cell shows the external and wrist cameras. The preview samples simulation frames. HELD marks the final frame of an episode that finished earlier.*

[All 11 changed pairs · 66 s](assets/media/changes.mp4) · [Mug and pudding](assets/media/mug-pudding.mp4) · [Full moka pot comparison](assets/media/moka-pots.mp4) · [Prediction and simulator](assets/media/prediction.mp4)

## Both modes scored 9/10 on the same task. They failed different trials.

I kept the Optional-IDM checkpoint, sampling shift and initialization indices fixed. The task above requires placing the white mug on the plate and the chocolate pudding to its right. Two matched cases disappear in the average.

- **Trial 2** succeeded with first-frame conditioning. The generated-video path reached the 700-step limit.
- **Trial 9** reversed that outcome. The generated-video path succeeded and the first-frame path timed out.

I repeated the pairing across all 200 Goal and Long trials. With video generation, **six failures became successes and five successes became failures**. In a separate cached-text benchmark on one A800, the mean model call rose from 132.19 to 424.31 ms.

![A matched outcome matrix for 200 rollouts with a separate latency comparison](assets/overview.svg)

The net difference was one success, from 192 to 193, at **3.21× the measured call latency**. Compiler settings also differed between execution paths. I would need further seeds and task-stratified tests to identify consistent benefits.

## How I verified the main result

I used the original checkpoint and 50 initializations per task. The top and bottom rows show the first and last recorded views of one successful example per suite. The numbers aggregate each full suite.

![Examples from Spatial, Object, Goal and Long](assets/media/suites.jpg)

I found **2,019 videos** for a 2,000-rollout benchmark. A task had saved individual videos before a change in worker count. Continuing the evaluation left duplicate recordings for 19 Spatial task 4 trials. I checked the task results by suite, task and trial index and counted **1,943 / 2,000**. I report the 400 pilot and 1,800 ablation rollouts separately.

[Trial IDs and outcomes](data/tasks.csv) · [From import failures to parallel restarts](docs/engineering.md) · [Scoring protocol](docs/evaluation.md)

### Three failures that changed my procedure

| Symptom | How I traced it |
|---|---|
| LIBERO was installed but the interpreter could not import it | I found an empty editable-package mapping. I switched to compatibility mode and verified import from outside the source tree, then checked offscreen rendering. |
| A read-only cache failed at step 31 | The first 30 steps settle the scene. The next step enters compiled policy inference. I moved Triton and Inductor caches to writable paths and reran one Spatial task. |
| Five denoising steps initially looked slower than ten | I had compared two suites with a four-suite average. On Goal and Long alone, mean time per task changed from 92.91 to 88.34 seconds. Separate model profiling removed rollout length from the comparison. |

Run `python -m tools.audit_recordings` on the [video index](data/recordings.csv) to reproduce all 19 duplicate keys. Eleven of those pairs had different frame counts.

## Three comparisons with different baselines

| What I changed | What I timed | Mean on one A800 |
|---|---|---:|
| Repeated vision → KV reuse and compilation | Original checkpoint, 10 steps, visual and action core | 850.69 → 75.78 ms |
| Eager → compiled, KV reused in both | Original checkpoint, cached-text model call | 484.85 → 92.38 ms |
| First frame → generated video | One Optional-IDM checkpoint, cached-text model call | 132.19 → 424.31 ms |

The **11.23×** core ratio combines caching and compilation. The **5.25×** model-call ratio starts from a baseline already using KV reuse. Both exclude simulation. I varied denoising steps and replanning intervals in separate comparisons, keeping the evaluation subset consistent.

![Denoising steps and replanning intervals on 200 matched Goal and Long trials](assets/tradeoffs.svg)

## How far ahead was the model evaluated?

<p align="center">
  <a href="assets/media/prediction.mp4"><img src="assets/media/prediction.gif" width="510" alt="Two moka pots on the stove. Prediction above, simulation below."></a>
</p>

*Long task 8, trial 5. Top row is predicted video. Bottom row is the simulator. Each row contains the external and wrist views.*

I traced frame alignment in the evaluator. With ten actions executed before replanning and a stride of four, each full clip compares the current frame and observations after actions four and eight. The **30.55 dB** clip average includes the current frame. Concatenating windows shows a sequence of short forecasts. I used the simulator's success predicate for task completion.

## Recompute the tables and explore failure cases

Use Python 3.10+ from the repository root. These commands need only the standard library.

```bash
python -m fastwam_eval
python -m tools.explore
python -m tools.attention_mask --layers 2 --open-current
python -m unittest discover -s tests
```

- Open `outputs/report.html`, choose Long and inspect task 6. Task and trial IDs start at zero.
- Open [showcase.html](showcase.html) in a local copy of the repository for the video gallery.
- The [command planner](tools/plan_libero.py) and [model profiler](tools/profile_latency.py) default to previews. Running new experiments requires the [upstream environment and weights](docs/reproduction.md).

I used the [upstream Fast-WAM](https://github.com/yuantianyuan01/FastWAM) architecture, checkpoints, KV reuse and compiler paths. My work covers environment setup, experiment design and execution, profiling, auditing and visualization. I used AI assistance for implementation and debugging. [Provenance](PROVENANCE.md) · [Paper](https://arxiv.org/abs/2603.16666)
