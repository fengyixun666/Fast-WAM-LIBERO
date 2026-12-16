# I ran 2,000 LIBERO trials. Why did I have 2,019 videos?

[简体中文](engineering.zh-CN.md) · [Overview](../README_EN.md) · [Evaluation protocol](evaluation.md) · [Reproduction guide](reproduction.md)

My first count gave me 1,962 successful recordings. My final result was **1,943 successful trials out of 2,000**. The difference came from where the evaluator saves a video, where it commits a task, and what happens if I change the worker pool between those two writes.

I used released Fast-WAM weights. The upstream project supplied the policy, attention masks, visual cache, compiled inference and persistent evaluator. I set up the simulation, planned and ran the comparisons, instrumented inference, and audited the results. These are five places where checking the boundary between two components changed my diagnosis.

## 1. A successful editable install left Python with no module to import

I could see an installed LIBERO distribution, but `import libero.libero` raised `ModuleNotFoundError: No module named 'libero'`. Installing more simulation dependencies would have been premature. The import failed before the simulator could start.

I inspected the generated editable finder. Its package and namespace maps were both empty. That gave me a specific clue to check against [LIBERO's package discovery](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/setup.py#L14-L18). The pinned checkout calls `find_packages()`. The outer `libero/` directory lacks an `__init__.py`, while the inner `libero/libero/` has one. With the repository root on the import path, Python can resolve the outer directory as a namespace package. The finder generated in my environment had no mapping to make that happen.

I kept the upstream tree unchanged and reinstalled the checkout with the compatibility setting below, using the interpreter that would run the evaluator. I had already prepared the dependencies separately.

```bash
python -m pip install --no-deps --no-build-isolation \
  --config-settings editable_mode=compat -e "$LIBERO_ROOT"
```

I checked the resulting `.pth` entry and repeated the import outside the checkout, where the current working directory could no longer hide a broken install. The next error was a useful sign of progress. I had reached [LIBERO's configuration initialization](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/__init__.py#L5-L35), which needed a writable destination.

Later, when I relocated the checkouts, I updated both editable registrations, the simulation asset paths and the environment check's project root. I verified that the four suites loaded and inspected a rendered image after five dummy steps. That covered package discovery, asset resolution and headless rendering. The compiled policy still had not run. The import fix applies to the specific packaging combination I encountered. I would inspect the generated mapping again before using it with a different build backend.

## 2. The first 30 steps worked. The first policy call failed.

I initially had a confusing combination of symptoms. The two experts and the checkpoint loaded, the simulation advanced, and then the progress counter stopped at step 31 with an `OSError` reporting a read-only filesystem. The failing path ended in `.triton`.

The [simulation configuration](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/configs/sim_libero.yaml#L22-L38) sets a 30-step settling period. In the [episode loop](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L498-L516), those iterations send dummy actions and immediately continue. The first request for a policy action reaches the compiler only after that loop branch stops firing. That single number identified the transition from environment setup to policy execution.

I redirected compiler caches into a writable experiment directory and gave Matplotlib its own configuration directory. I also set EGL before importing the simulation stack. These are the environment settings I now use for a fresh run directory.

```bash
export MUJOCO_GL=egl
export TRITON_CACHE_DIR="$RUN_DIR/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$RUN_DIR/cache/inductor"
export MPLCONFIGDIR="$RUN_DIR/cache/matplotlib"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$MPLCONFIGDIR"
```

I repeated Spatial task 0 and checked the saved task result. The single trial succeeded in **102.10 seconds of task time**. The first policy call accounted for much of the visible wait. The task timer includes work beyond compilation, so I kept that number out of the warm latency table. I also excluded this one-trial smoke test from the 4,200 comparison records.

A portable check for this boundary is `python -m tools.plan_libero --preset smoke`. It prints the proposed invocation, including the wait period and compilation flag. Verifying actual cache writes requires running the upstream evaluator in a prepared environment.

## 3. Changing the worker pool exposed two different units of persistence

I started the 50-trial evaluation with one worker. Four tasks were complete when I moved to four workers and reused the same output directory. At first the manager reported four completed tasks and a pending queue containing all 40. I needed to know whether that meant all four would run twice.

I followed the writes in the upstream evaluator.

| What I traced | What survives an interruption |
|---|---|
| [The per-trial loop](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L629-L657) | Each completed trial can already have an MP4 on disk. |
| [The task writer](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L766-L791) | The final task JSON appears through a temporary write and atomic replacement after the task finishes. |
| [The worker loop](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L812-L828) | A worker checks for an existing result after taking a task. It can skip a completed task or restart an unfinished one from its first trial. |

The queue length alone could not tell me how much work remained. I checked both the task records and the recording names. Every repeated key belonged to **Spatial task 4, trial IDs 0–18**. Each pair agreed on success, but 11 pairs had different frame counts. Trial 16, for example, had recordings of 131 and 120 frames. Deduplicating by file hash or duration would miss that logical duplicate.

I used `(run, suite, task_id, trial_id)` as the outcome key. For each source task I checked that its success and failure lists were disjoint and together covered the expected indices. I retained the completed task result once. For the separate frame-count audit I took the newer recording matching the outcome for each key.

| Check | Successful | Total | Fraction |
|---|---:|---:|---:|
| Recording labels before deduplication | 1,962 | 2,019 | 97.18% |
| Completed trial records used for evaluation | 1,943 | 2,000 | 97.15% |

The aggregate moved by only 0.03 percentage points. A more revealing check is the row for `main,libero_spatial,4` in [tasks.csv](../data/tasks.csv). It has **47/50**, with failures 19, 20 and 27. Keeping the extra recordings would have given that one task a larger weight than its peers.

I now separate output roots by configuration. The upstream [result lookup](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L708-L710) checks a filename pattern, which cannot prove the old weights, shift and replan settings match a new invocation. The [public validator](../fastwam_eval/records.py) rejects duplicated task keys and incomplete trial counts. The two compact tables preserve the task score and the duplicate keys. Equal frame counts alone cannot establish that two recordings have identical content.

![Initial and final observations from the four suites](../assets/media/suites.jpg)

I retained a [minimal recording index](../data/recordings.csv). Run `python -m tools.audit_recordings` to enumerate duplicates and cross-check the task results.

## 4. A retry succeeded before my proposed memory fix

An Optional-IDM benchmark ran out of memory during warmup of the compiled visual prefill. Another attempt had failed earlier during model construction. I separated these traces because they reached different parts of the program.

I considered the extra memory associated with graph capture and compared my stage profiler with [the upstream IDM branch](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam_idm.py#L539-L550). That branch uses `fullgraph=True` without requesting the native branch's [reduce-overhead mode](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam.py#L1098-L1117). I later aligned the IDM stage wrapper with that choice.

The order matters. On checking the job history I found a successful retry and a completed measurement file **before** that edit. I cannot credit the edit with resolving the failure. I also lack a controlled comparison of free memory across attempts. The surviving wrapper alone cannot establish the exact flags used for every historical stage measurement.

That experience changed how I report speedups. For the original checkpoint, I measured ten Euler steps with CUDA Events after five warmups and retained the mean of twenty samples per measurement. The visual inputs were already encoded for the no-cache core comparison. That baseline reruns the visual expert inside each Euler step. The cached comparison adds one independently timed prefill to one timed action loop.

| Quantity I measured | Reference | Candidate | Speedup |
|---|---:|---:|---:|
| Core, introducing visual KV reuse in eager mode | 850.69 ms | 468.34 ms | 1.82× |
| Same cached core, enabling compilation | 468.34 ms | 75.78 ms | 6.18× |
| Action loop alone, enabling compilation | 426.20 ms | 59.57 ms | 7.16× |
| Model call with pre-encoded text and KV in both paths | 484.85 ms | 92.38 ms | 5.25× |

**11.23×** uses the first core reference and the compiled core estimate, with ratios computed from the [unrounded means](../data/timing.csv). Multiplying 1.82 by 7.16 would drop visual prefill from just one side of the comparison. For a caller that already caches text, I quote **5.25×**. Neither result isolates graph replay from other compiler optimizations or measures the complete simulation loop.

The [portable profiler](../tools/profile_latency.py) targets whole model calls. Its default command, `python -m tools.profile_latency --variant optional-idm`, prints a plan. I keep the earlier component-level measurements separate from this adapter.

## 5. Two policies scored 9/10 on the same task and failed different trials

My first latency comparison put **92.38 ms** beside **424.31 ms**. It mixed the original checkpoint and an Optional-IDM checkpoint. I wanted to know what changed when I switched future generation within a single set of weights.

I compared the [two Optional-IDM paths](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam_optional_idm.py#L77-L120) on the same 200 Goal and Long trial indices with shift 1. Their compiled cached-text call times were **132.19 and 424.31 ms**, a ratio of **3.21×**. These timings came from the standalone model benchmark. The slow rollout run also decoded visualizations.

Long task 6 made the value of pairing concrete. Both policies scored 9/10. The first-frame path missed trial 9, while the video path missed trial 2. Across both suites, video generation recovered six misses and lost five earlier successes. That gives **192/200 → 193/200**. I see a measurable cost and a one-trial net difference. I would need more repetitions and harder task slices before treating the accuracy difference as reliable.

I found a second comparison error when examining the five-step sweep. The four-suite pilot averaged **81.54 s per task**, while the five-step run averaged **88.34 s** on just Goal and Long. Restricting the pilot to those same tasks gives **92.91 s**. The apparent direction reverses. I use the paired subset for success counts and the isolated **92.38 → 62.69 ms** measurements for model latency. Task time also varies with episode length.

[![Two opposite outcomes on Long task 6](../assets/media/paired.gif)](../assets/media/mug-pudding.mp4)

![Two comparisons using the same task subset](../assets/tradeoffs.svg)

### Inspect the same evidence

```bash
python -m fastwam_eval
python -m fastwam_eval --json
python -m tools.explore
python -m unittest discover -s tests
```

I built the [offline explorer](../tools/explore.py) so I could move from an aggregate to a counterexample. In `outputs/report.html` the default comparison shows the two Optional-IDM paths. Selecting Long and inspecting the task 6 column exposes the two opposing outcomes. The [tests](../tests/test_explorer.py) check the displayed outcome matrix against the [analysis module](../fastwam_eval/metrics.py). These commands use the published measurements and require no simulator or model weights.
