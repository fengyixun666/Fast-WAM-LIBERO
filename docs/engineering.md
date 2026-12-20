# Fast-WAM reproduction notes

[简体中文](engineering.zh-CN.md) · [Overview](../README_EN.md) · [Evaluation protocol](evaluation.md) · [Reproduction guide](reproduction.md)

I evaluated the released Fast-WAM checkpoint across four LIBERO suites and compared inference paths, denoising steps and replanning intervals. The original run summary reported the following success rates in percent.

```text
=== Results Table ===
libero_spatial libero_object libero_goal libero_10 Overall
         97.40         99.80       96.60     94.80   97.15
```

The recording audit and trial-by-trial analysis were conducted after the runs. The policy, attention masks, visual KV reuse, compiler paths and persistent workers come from the upstream project.

## Inside one model call

I kept the native checkpoint and ten action steps fixed. The video expert sees the same observation, instruction and proprioception throughout a plan. I measured the effect of computing visual keys and values once per layer, then enabled compilation with that cache in place.

![Visual prefill and repeated action updates](../assets/attention.svg)

**Two first-frame baselines.** The native checkpoint and Optional-IDM first-frame mode share the same prediction routine with 98 visual tokens and ten action steps. Native ran on GPU 5 in 92.38 ms and Optional first-frame on GPU 0 in 132.19 ms. Action denoising took 59.57 and 84.27 ms respectively. Attributing the 39.81 ms gap requires interleaved measurements on the same device. For the video-generation comparison I use the 132.19 ms baseline from the same Optional checkpoint.

## 1. Resolving the LIBERO import

The installer listed LIBERO as installed, but `import libero.libero` raised `ModuleNotFoundError: No module named 'libero'` before the simulator could initialize.

The generated editable finder contained empty package and namespace maps. [LIBERO's package discovery](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/setup.py#L14-L18) uses `find_packages()`. At this revision, the outer `libero/` lacks an `__init__.py`, while the inner `libero/libero/` has one. Compatibility mode adds the repository root through a `.pth` entry, letting Python resolve the outer namespace.

The following command uses the evaluation interpreter with dependencies already installed.

```bash
python -m pip install --no-deps --no-build-isolation \
  --config-settings editable_mode=compat -e "$LIBERO_ROOT"
```

An import test outside the checkout reached [LIBERO's configuration initialization](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/__init__.py#L5-L35). The next error concerned the configuration directory permissions, confirming the interpreter could now locate the package.

After relocating the checkouts, both editable registrations, simulator asset paths and the project root in the environment check needed updating. The smoke test loaded four suites, advanced five dummy actions and checked offscreen rendering. A separate test exercised the first policy call.

## 2. A read-only cache at step 31

The checkpoint and normalization statistics loaded successfully. At step 31, the process tried to write to a read-only `.triton` path.

The [simulation configuration](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/configs/sim_libero.yaml#L22-L38) sets `num_steps_wait=30`. During these first 30 iterations the [episode loop](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L498-L516) sends dummy actions. The first policy request triggers compilation at step 31.

The fix routes compiler caches and the Matplotlib configuration to a writable directory. Set `RUN_DIR` before running these commands.

```bash
export MUJOCO_GL=egl
export TRITON_CACHE_DIR="$RUN_DIR/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$RUN_DIR/cache/inductor"
export MPLCONFIGDIR="$RUN_DIR/cache/matplotlib"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$MPLCONFIGDIR"
```

A rerun of Spatial task 0 succeeded. The **102.10 seconds** in the task log include simulation and initial compilation. The smoke test sits outside the 4,200 experimental records.

Use `python -m tools.plan_libero --preset smoke` to inspect the waiting period and compilation settings. Verifying cache access requires an actual policy call.

## 3. Resuming with four workers

The single-worker run had completed four tasks when the evaluation switched to four workers using the same output directory. These entries come from the two scheduler logs on December 10.

```text
[2026-12-10 07:00:07] completed=4/40 pending=35 active_workers=1
[2026-12-10 07:00:20] completed=4/40 pending=40 active_workers=4
[2026-12-10 07:02:20] completed=4/40 pending=32 active_workers=4
```

The new queue initially contained all 40 tasks. Workers checked for completed outputs after picking up a task. Together they skipped four completed tasks and finished the remaining 36.

| Evaluator code | What survives a restart |
|---|---|
| [The per-trial loop](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L629-L657) | Each completed trial can already have an MP4 on disk. |
| [The task writer](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L766-L791) | The final task JSON appears through a temporary write and atomic replacement after the task finishes. |
| [The worker loop](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L812-L828) | A worker checks for an existing result after taking a task. It can skip a completed task or restart an unfinished one from its first trial. |

Spatial task 4 already had recordings for trial indices 0–18 at the switch. The task result file did not yet exist, so the task ran again from trial 0. Each of those 19 indices has two recordings. Every duplicate pair has two success labels, and 11 pairs have different frame counts.

**The original task summary already reported 1,943 successes.** The later inventory audit illustrates what counting files would have done to the denominator.

| Check | Successful | Total | Fraction |
|---|---:|---:|---:|
| Recording labels, including repeats | 1,962 | 2,019 | 97.18% |
| Task results used in the original evaluation | 1,943 | 2,000 | **97.15%** |

The overall difference is only 0.03 percentage points, but file counting gives Spatial task 4 a weight of 69 trials instead of 50. The [task table](../data/tasks.csv) shows **47/50**, with failures at indices 19, 20 and 27.

Each configuration needs a separate output directory. The upstream [result lookup](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L708-L710) matches filenames without checking weights, shift or replanning interval. The [public validator](../fastwam_eval/records.py) checks task IDs and trial counts. The audit identifies trials by `(run, suite, task_id, trial_id)`.

![Initial and final observations from the four suites](../assets/media/suites.jpg)

Run `python -m tools.audit_recordings` to compare the [recording index](../data/recordings.csv) with the task table. Equal frame counts alone cannot establish identical content.

## 4. Optional-IDM memory errors and profiling

The two memory errors occurred at different stages. One attempt failed during model construction. Another ran out of memory during warmup of the compiled visual prefill.

The [upstream IDM branch](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam_idm.py#L539-L550) uses `fullgraph=True`. The original action path also requests [reduce-overhead mode](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam.py#L1098-L1117). A later edit aligned the local IDM profiler with the upstream IDM settings.

The job history places the successful retry and its measurement file **before that edit**. Available memory was not controlled across attempts, so the cause of the successful retry remains unresolved.

### Why the speedups differ

The original checkpoint used ten Euler steps. Each measurement includes 20 CUDA Event samples after five warmups. The no-cache core benchmark repeats visual processing at every step with an already encoded image. The cached core time sums the separately measured means for visual prefill and the action loop.

| Measurement | Reference | Candidate | Speedup |
|---|---:|---:|---:|
| Core, introducing visual KV reuse in eager mode | 850.69 ms | 468.34 ms | 1.82× |
| Same cached core, enabling compilation | 468.34 ms | 75.78 ms | 6.18× |
| Action loop alone, enabling compilation | 426.20 ms | 59.57 ms | 7.16× |
| Model call with pre-encoded text and KV in both paths | 484.85 ms | 92.38 ms | 5.25× |

The **11.23×** ratio compares 850.69 and 75.78 ms of core computation. The **5.25×** ratio compares model calls with KV reuse on both sides. Ratios use the [unrounded means](../data/timing.csv). The measurements exclude simulator execution and do not isolate graph replay from other compiler optimizations.

The [portable profiler](../tools/profile_latency.py) measures whole model calls. Its default command, `python -m tools.profile_latency --variant optional-idm`, prints a plan.

## 5. Comparing inference paths with the same weights

The 92.38 ms result uses the original checkpoint. The 424.31 ms result uses Optional-IDM. For a within-checkpoint comparison, I fixed the Optional-IDM weights and set the sampling shift to 1.

The [two Optional-IDM paths](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam_optional_idm.py#L77-L120) succeeded in **192 and 193 of the 200 matched Goal and Long trials**, respectively. Separate cached-text benchmarks measured **132.19 and 424.31 ms** per compiled call, a ratio of **3.21×**. Simulation also included work such as decoding the video for visualization.

Pairing by initialization index shows that the two 9/10 scores on Long task 6 correspond to different failures. The first-frame path failed on trial 9 and the video path on trial 2. Across both suites, video generation gained six trials and lost five. A one-trial net difference warrants repeat runs before drawing a general conclusion.

**Task timing depends on the suite mix.** The four-suite pilot averaged 81.54 seconds per task. The five-step ablation averaged 88.34 seconds on Goal and Long alone. Restricting the pilot to the same suites gives a baseline of 92.91 seconds. The separate model-call benchmark measures the latency change from 92.38 to 62.69 ms without variation in episode length.

[![Two opposite outcomes on Long task 6](../assets/media/paired.gif)](../assets/media/mug-pudding.mp4)

![Two comparisons using the same task subset](../assets/tradeoffs.svg)

### Inspect the same evidence

```bash
python -m fastwam_eval
python -m fastwam_eval --json
python -m tools.explore
python -m unittest discover -s tests
```

Open `outputs/report.html`, select Long and inspect task 6, trials 2 and 9. Columns identify tasks and rows identify initializations.
