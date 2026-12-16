# Evaluation protocol and data provenance

The primary result is **1,943 successes in 2,000 LIBERO rollouts (97.15%)** with the original released Fast-WAM checkpoint. The accompanying data also covers a 400-rollout pilot and nine 200-rollout comparisons. Those additional runs reuse task and initialization indices.

## Recompute the tables

From the repository root, use Python 3.10 or later. The analyzer reads two CSV files with the standard library. It performs no model loading, rendering, networking or file writes.

```bash
python -m fastwam_eval
python -m fastwam_eval --json
python -m fastwam_eval --data-dir data --json
python -m unittest discover -s tests
```

The JSON includes a complete summary per run under `runs`, the matched comparison arms under `ablations`, two separate paired checks, and stage measurements and ratios under `timing`. The Python entry point is `fastwam_eval.analyze(data_dir)`. With no argument it uses the bundled data. Invalid input produces an error on stderr and exit status 2 in the CLI.

## Source and scope

The results come from completed simulation runs with public weights. This evaluation used [FastWAM at 7faa711](https://github.com/yuantianyuan01/FastWAM/tree/7faa71108368fbb3b6885649f112af607427a2d4) and [LIBERO at 8f1084e](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01). The original evaluation environment used Python 3.10.22, PyTorch 2.7.1+cu128, MuJoCo 3.3.2, robosuite 1.4.1 and NumPy 1.26.4. The simulation and timing measurements involved GPU execution. Recomputing the published summaries only requires a CPU.

- [tasks.csv](../data/tasks.csv) retains the outcome counts and failed trial indices from per-task result JSONs. The export checked the original success and failure lists against the complete set of indices, verified task and suite totals, and kept each run once. The pilot was also linked under the ablation output tree. That alias contributes zero additional trials.
- Task durations are rounded to four decimal places in seconds. The optional video score is the mean of the stored episode scores for that task. The table excludes local paths, timestamps, worker assignments and model files. [Selected examples](media.md) are provided separately.
- [timing.csv](../data/timing.csv) contains independently measured means from three profiling sessions. The 10-step compiled row for each variant also appeared in its step sweep. Identical rows were collapsed once per configuration.
- A separate audit found 2,019 main-run video files for 2,000 distinct trial keys. Spatial task 4 had repeated recordings for indices 0–18. The task JSONs determine success counts. Video filenames and frame lengths cannot adjudicate whether the policy solved the task.

The public data supports checking arithmetic, pairing and coverage. A per-task failure list cannot independently confirm the simulator's success predicate, video content, individual inference traces or the origin of a changed trial label.

## Recording audit

I preserved suite, task, trial, success flag and encoded frame count in [recordings.csv](../data/recordings.csv). Run `python -m tools.audit_recordings` to compare all 2,019 entries against the 2,000 main-run keys. I use this independent index for duplicate detection. The main result comes from the task records.

## Rollout protocol

The upstream [LIBERO evaluator](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py) resets the simulator to the trial's indexed initial state and waits 30 dummy steps. The budget after settling is 400 actions for Spatial, Object and Goal, and 700 for Long. A rollout succeeds when the environment signals completion within its budget.

Inputs include two camera views resized to 224 by 224 and concatenated horizontally, an instruction and an eight-dimensional proprioceptive state. At each replan the model predicts 32 seven-dimensional actions. The policy executes a prefix before requesting the next block, unless the environment has already terminated. The default prefix length and the default number of Euler denoising steps both happen to be 10. They control separate parts of the experiment.

The recorded configuration uses seed 42, CPU initial action noise, bf16 model inference, binary gripper commands, action compilation enabled and no action ensembling. The original checkpoint uses an explicit inference shift of 5. Optional-IDM uses 1. Both optional paths use the same checkpoint. Public [checkpoint names and model details](https://huggingface.co/yuanty/fastwam) are listed below.

| Run key | Checkpoint or change | Tasks | Trials per task | Rollouts |
|---|---|---:|---:|---:|
| `main` | `libero_uncond_2cam224.pt`, default settings | 40 | 50 | 2,000 |
| `pilot` | Same as main | 40 | 10 | 400 |
| `steps_2`, `steps_5`, `steps_20` | Change Euler steps only | 20 each | 10 | 600 |
| `replan_5`, `replan_16`, `replan_32` | Change prefix length only | 20 each | 10 | 600 |
| `shift_1` | Change shift only | 20 | 10 | 200 |
| `optional_first` | `libero_optional_idm_2cam224.pt`, first-frame path | 20 | 10 | 200 |
| `optional_idm` | Same optional weights, predicted future and visualization | 20 | 10 | 200 |

### Matched comparisons

Each sweep covers Goal and Long only. The shared reference is **191/200** from those suites in the pilot. The pilot across all four suites scores 389/400. Mean task duration on the matched reference is 92.91 seconds, versus 81.54 seconds across all four suites. Task duration includes simulation and recording, and the visualization arm also decodes video.

Pairing uses the exact tuple `(suite, task_id, trial_id)` within a comparison. A gain is a reference failure followed by a candidate success on that key. A loss is the reverse. The analyzer rejects unequal key sets. Two useful checks are independent of the shared reference.

| Reference | Candidate | Paired | Gains | Losses | Net |
|---|---|---:|---:|---:|---:|
| Optional first frame | Optional IDM | 200 | 6 | 5 | +1 |
| Full pilot | First 10 indices per main task | 400 | 2 | 2 | 0 |

Comparing the two Optional-IDM paths yields **192/200 vs. 193/200**. The CLI sweep table measures both rows against the original pilot subset. One additional success provides weak evidence for a general accuracy improvement. The pilot repeat shows that aggregate agreement can hide changes in individual cases. Pairing by index does not guarantee identical rendering, states reached later in a rollout, or bitwise repeatability.

The 95% Wilson interval for the main run treats binary outcomes as independent under a common success probability. Approximately **96.33%–97.79%** is a descriptive reference. Repeated trials within a task, scene selection and simulator version effects limit that interpretation. The interval does not establish equivalence to a separate benchmark result.

## Timings and derived ratios

The profiler used an NVIDIA A800-SXM4-40GB, batch size 1, bf16, one fixed instruction, a synthetic input image and zero proprioception. CUDA Events recorded 20 timed calls after five warmups per measurement. These are warm model benchmarks. They exclude model loading, first-time compilation, simulator steps, external image preprocessing and recording. The export contains means only, so it cannot support recomputing tail percentiles.

The no-cache microbenchmark reprocesses current-frame features during every Euler step. Cached core time is the **sum of two separately measured means**, visual KV prefill plus the complete action loop. The comparisons below use ten Euler steps with the original checkpoint, which skips future video denoising.

| Scope | Reference (ms) | Candidate (ms) | Ratio |
|---|---:|---:|---:|
| Eager core, introduce KV reuse | 850.69 | 468.34 | 1.82× |
| Core with KV, enable compilation | 468.34 | 75.78 | 6.18× |
| Action loop only, enable compilation | 426.20 | 59.57 | 7.16× |
| Core, introduce both optimizations | 850.69 | 75.78 | 11.23× |
| Cached-text model call, enable compilation with KV in both arms | 484.85 | 92.38 | 5.25× |

Ratios use unrounded means. The combined ratio factors into the first two core comparisons. The action-only ratio has a different denominator. The compiler path can combine several optimizations, and these measurements do not isolate a CUDA Graph effect. The full call includes text encoding, while the cached call takes precomputed text context. Both include the current image and state. Whole-call times are measured directly and can differ from the sum of stage means.

At identical optional weights, mean compiled cached-text latency moves from 132.19 to 424.31 ms, or **3.21×** the first-frame cost. The optional slow-path model benchmark generates future latents. The evaluation run additionally decodes predictions for visualization. A block-call rate cannot be interpreted as a measured control-loop frequency.

### Interpreting clip PSNR

With a replan prefix of 10 and a video stride of 4 actions, each full comparison clip includes the current frame and observations after actions 4 and 8. Early termination shortens the clip. The evaluator concatenates the two RGB views and resizes the reference to the prediction resolution when necessary. It computes per-frame `10 log10(255² / max(MSE, 1e-8))`, then averages frames within clips, clips within episodes, and episodes within tasks. All tasks in this arm have the same number of episodes. The mean is **30.55 dB**. It includes the current frame, so a future-only estimate would require additional data. Background pixels can dominate this metric even when contact dynamics are wrong.

## External input contract

Pass a directory containing the two files below to evaluate another complete run of the same design. Use UTF-8 CSV, exact header order, one line per record and a decimal point for numeric values. Record order is immaterial. The analyzer validates the fixed matrix independently of the measured scores. A partial sweep fails validation to prevent accidental changes to denominators.

**tasks.csv**

| Field | Contract |
|---|---|
| `run` | One of the 11 keys above. |
| `suite` | `libero_spatial`, `libero_object`, `libero_goal` or `libero_10` (Long). Only main and pilot include Spatial and Object. |
| `task_id` | Zero-based integer from 0 through 9. The first three columns form the unique key. |
| `trials`, `successes` | Integer trial count fixed by run and observed integer win count. |
| `failed_trials` | Distinct zero-based indices separated by spaces. Leave empty for all wins. The remaining trial indices are successes. |
| `task_seconds` | Positive elapsed seconds for this task across all its trials. |
| `clip_psnr_db` | Nonnegative mean dB for `optional_idm` only. Leave empty elsewhere. |

**timing.csv**

| Field | Contract |
|---|---|
| `variant`, `execution`, `steps` | Unique triple. Each of `fastwam`, `optional_first`, `optional_idm` needs both `eager` and `compiled` at 10 steps. Also include compiled Fast-WAM at 2, 5 and 20 steps. |
| `text_ms`, `vae_ms`, `video_ms`, `prefill_ms`, `action_ms` | Stage means in milliseconds. Use zero for skipped video generation. Only `optional_idm` has a positive video time. |
| `cached_ms`, `full_ms` | Mean model call with pre-encoded text and mean model call including text encoding. |
| `no_kv_core_ms` | Required only for the ten-step eager Fast-WAM row. Leave empty elsewhere. |

All durations must be finite and positive except the explicit zero for skipped video generation. For compatible measurements keep the settings above fixed. CSV validation cannot verify the hardware or initialization procedure used by an external producer.
