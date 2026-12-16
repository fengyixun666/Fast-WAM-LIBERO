# Running the upstream experiments

The [task outcomes](../data/tasks.csv) and [timing means](../data/timing.csv) come from earlier experiments with released weights. The two small tools here are **new adapters** to the same upstream interfaces. Their commands and timing logic were tested offline. The published measurements were collected with a different harness. No new rollout or GPU number is attributed to these adapters.

## Preview on any CPU

Run these at the root of this repository with Python 3.10 or newer. No installed packages, weights or GPU are needed.

```bash
python tools/plan_libero.py
python tools/plan_libero.py --preset steps-5 --suite libero_goal --task 3
python tools/plan_libero.py --preset main --all-tasks
python tools/profile_latency.py --variant optional-idm
python -B -S -m unittest discover -s tests -p test_upstream_tools.py -v
```

[The planner](../tools/plan_libero.py) prints POSIX shell commands. It has no execution option. [The profiler](../tools/profile_latency.py) prints a JSON plan by default. Only the explicit `--run` path loads PyTorch, Hydra and the upstream model. The tests check the planned task keys and trial counts against all 260 rows in the public task table. Fake events exercise timing and aggregation.

## Prepare a separate environment for real runs

These steps require local copies of the following upstream projects.

| Project | Target revision | Used for |
| --- | --- | --- |
| FastWAM, The FastWAM Authors, MIT | `7faa71108368fbb3b6885649f112af607427a2d4` | Model and evaluator |
| LIBERO, Lifelong Robot Learning | `8f1084e3132a39270c3a13ebe37270a43ece2a01` | Simulation, task descriptions, initial states and assets |

Check the revisions independently. The target revision in the profiler report identifies the API it expects. The adapter does not authenticate a local checkout or verify the weight files. Use trusted code, Hydra configurations and checkpoints. Observe the corresponding model and dataset terms. The tools download no assets and run no training.

The original measurements used Linux, Python 3.10.22 and one NVIDIA A800 40 GB per evaluation process. The following are key versions from that environment.

| Layer | Versions |
| --- | --- |
| Compute | PyTorch 2.7.1+cu128, torchvision 0.22.1+cu128, torchcodec 0.4.0+cu128, cuDNN package 9.7.1.26 |
| Model | transformers 4.49.0, tokenizers 0.21.4, safetensors 0.5.3, einops 0.8.1, hydra-core 1.3.2, omegaconf 2.3.0 |
| Simulation | MuJoCo 3.3.2, robosuite 1.4.1, gym 0.25.2, bddl 1.0.1 |
| Arrays and video | NumPy 1.26.4, opencv-python 4.11.0.86, imageio 2.37.0, imageio-ffmpeg 0.6.0, PyAV 15.1.0 |

Install the remaining runtime dependencies declared by the pinned upstream projects in an isolated environment. The historical setup kept NumPy 1.26.4 despite FastWAM declaring 2.2.6. Installing the projects with `--no-deps` preserves an already prepared environment, including that exception. Linux EGL support and an FFmpeg build usable by the video libraries are needed for rollouts.

The following examples use Bash. Set `FASTWAM_ROOT` and `LIBERO_ROOT` to absolute checkout paths. Export a writable directory as `LIBERO_CONFIG_PATH` for the LIBERO configuration. Set `CUDA_VISIBLE_DEVICES` to one allocated device before running any generated command. If your environment already exposes one device, keep its existing mapping.

```bash
python -m pip install --no-deps --no-build-isolation -e "$FASTWAM_ROOT"
python -m pip install --no-deps --no-build-isolation --config-settings editable_mode=compat -e "$LIBERO_ROOT"
export MUJOCO_GL=egl
python -c "import libero.libero"
```

The first LIBERO import can prompt for a dataset location. Inspect `config.yaml` in the configured directory and verify the local BDDL, initial state and asset paths. Verify that `python` uses the intended editable packages. Provide writable Triton and Inductor cache directories for compiled runs.

### Local checkpoint layout

Place the applicable files under the upstream FastWAM checkout. The base and Optional-IDM branches use different release files. The simulation evaluator also needs the corresponding statistics file. The standalone profiler benchmarks normalized actions directly.

```text
checkpoints/
  fastwam_release/
    libero_uncond_2cam224.pt
    libero_uncond_2cam224_dataset_stats.json
    libero_optional_idm_2cam224.pt
    libero_optional_idm_2cam224_dataset_stats.json
  DiffSynth-Studio/Wan-Series-Converted-Safetensors/
    Wan2.2_VAE.safetensors
    models_t5_umt5-xxl-enc-bf16.safetensors
  Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/
    tokenizer.json
    tokenizer_config.json
    special_tokens_map.json
    spiece.model
```

Both adapters use `sim_libero`. It loads the text encoder and skips loading a separate pretrained video DiT before applying the release checkpoint. The printed evaluation commands set local-only DiffSynth and Hugging Face options. The profiler sets these options before importing the model and checks local asset paths first.

## Single-task evaluation and ablations

Print the smoke command with `python tools/plan_libero.py`, review it, then run that line **from the FastWAM checkout**. It evaluates one Spatial trial. Inspect the resulting task JSON and rendered video under `reproduction/smoke/libero_spatial/`. The planner defaults to task 0 of the first eligible suite. Add `--suite libero_10 --task 7` to select one Long task or `--all-tasks` to enumerate all ten tasks per selected suite. The single-task evaluator can overwrite an earlier result for the same task. Use a fresh working copy or preserve an existing output directory before repeating a preset.

| Preset | Suites | Trials per task | Override relative to the pilot |
| --- | --- | ---: | --- |
| `main` | Spatial, Object, Goal, Long | 50 | Expanded coverage, 2,000 trials |
| `pilot` | Spatial, Object, Goal, Long | 10 | Base checkpoint, 10 denoising steps, replan after 10 actions, shift 5 |
| `steps-2`, `steps-5`, `steps-20` | Goal, Long | 10 | Denoising steps |
| `replan-5`, `replan-16`, `replan-32` | Goal, Long | 10 | Actions consumed before replanning |
| `shift-1` | Goal, Long | 10 | Inference shift 1 |
| `optional-first` | Goal, Long | 10 | Optional-IDM checkpoint, shift 1, first-frame branch |
| `optional-idm` | Goal, Long | 10 | Same Optional-IDM checkpoint and shift, future-video visualization enabled |

The recorded evaluation used seed 42, BF16, 30 initial wait steps, a 32-action prediction horizon, CPU action noise, binary gripper actions, no action ensemble and compiled inference. Long is `libero_10`. Pair the nine ablations with the **200 Goal and Long pilot trials** by suite, task index and trial index. The planner's hyphenated preset names map to underscores in the task CSV.

The historical run reused workers. This planner emits one independent invocation of `experiments/libero/eval_libero_single.py` per task. It does not aggregate those task files or schedule jobs. Startup costs and random state can differ. An important detail in the pinned evaluator, lines 406–437, is that visualization routes the slow Optional-IDM evaluation through `infer_joint`. The separate model benchmark below calls `infer_action` on both branches. Task duration includes simulation and recording.

## Time one model call

From this repository, with the local model environment ready, choose a fresh JSON filename. This command **runs on a GPU**.

```bash
python tools/profile_latency.py --run --upstream "$FASTWAM_ROOT" \
  --variant fastwam --mode both --steps 10 --warmup 5 --iterations 20 \
  --output fastwam-10.json
```

For the original sweep use `--mode compiled` and 2, 5 or 20 steps in separate invocations. For the Optional-IDM comparison use `--variant optional-first` and `--variant optional-idm` with 10 steps. Specify a distinct output for each run. The latter supplies nine video frames to the model, derived from 32 action steps and a four-to-one action-to-video ratio.

Each measurement uses batch one, a synthetic BF16 image of shape `[1,3,224,448]`, zero proprioception of shape `[1,8]` and one fixed task prompt. The new profiler seeds the random stream once before creating its input. The original input image was random without this explicit input seed. For each path, a shape and finiteness check and warm-ups precede the timed calls. CUDA events and synchronization yield one sample per invocation. JSON retains the individual samples, mean, median and sample standard deviation in milliseconds.

- `prompt` supplies text on every call. `cached_text` supplies precomputed embeddings and the text mask. Both retain visual processing, action generation and the upstream action return path.
- Model loading, compilation warm-up, environment rendering and action execution lie outside these measurements. A model-call rate alone cannot establish closed-loop frequency.
- The historical 10-step cached-text comparison measured 484.852 ms eager and 92.381 ms compiled, about 5.25×. The separate 11.23× figure compares repeated visual processing to the sum of compiled visual prefill and action-loop means. This portable profiler measures the call-level comparison only. It does not recreate the historical no-cache core baseline or isolate CUDA Graph effects.
- The original timing harness measured several stages before its model calls. Different warm-up order, hardware and compilation caches can affect new results. Keep new measurements separate from the archived means.
