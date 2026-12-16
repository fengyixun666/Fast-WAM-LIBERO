"""Preview or explicitly run a local, single-GPU FastWAM model-call benchmark.

Targets the infer_action interface by The FastWAM Authors (MIT, 2026).
The original experiment used a separate, more extensive component profiler.
"""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import fmean, median, stdev
import sys

if __package__:
    from .plan_libero import RECIPES
else:
    from plan_libero import RECIPES

TARGET = "7faa71108368fbb3b6885649f112af607427a2d4"
PROMPT = "pick up the black bowl between the plate and the ramekin and place it on the plate"
VARIANTS = {"fastwam": "main", "optional-first": "optional-first", "optional-idm": "optional-idm"}


def plan(variant, steps, mode, warmup, iterations):
    spec = RECIPES[VARIANTS[variant]]
    return {
        "target_revision": TARGET,
        "variant": variant,
        "task": spec.weights + "_1e-4",
        "checkpoint": f"checkpoints/fastwam_release/{spec.weights}.pt",
        "branch": spec.branch or None,
        "sigma_shift": spec.shift,
        "steps": steps,
        "modes": ["eager", "compiled"] if mode == "both" else [mode],
        "warmup": warmup,
        "iterations": iterations,
        "input_seed": 42,
        "prompt": PROMPT,
        "image_shape": [1, 3, 224, 448],
        "proprio_shape": [1, 8],
        "action_shape": [32, 7],
        "precision": "bf16",
        "units": "ms",
    }


def local_checkpoint(root, spec):
    shared = "checkpoints/DiffSynth-Studio/Wan-Series-Converted-Safetensors/"
    tokenizer = "checkpoints/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/"
    required = [
        "configs/sim_libero.yaml", f"configs/task/{spec['task']}.yaml",
        "src/fastwam/runtime.py", spec["checkpoint"],
        shared + "Wan2.2_VAE.safetensors", shared + "models_t5_umt5-xxl-enc-bf16.safetensors",
        *(tokenizer + f for f in ("tokenizer.json", "tokenizer_config.json", "spiece.model", "special_tokens_map.json")),
    ]
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing local FastWAM files: " + ", ".join(missing))
    return root / spec["checkpoint"]


def inputs(spec, compiled, image, proprio, encoded=None):
    args = {
        "input_image": image, "proprio": proprio, "action_horizon": spec["action_shape"][0],
        "num_inference_steps": spec["steps"], "sigma_shift": spec["sigma_shift"],
        "compile_action_infer": compiled, "rand_device": "cpu",
    }
    if encoded is None:
        args["prompt"] = spec["prompt"]
    else:
        args.update(prompt=None, context=encoded[0], context_mask=encoded[1])
    if spec["branch"]:
        args["action_infer_mode"] = spec["branch"]
        if spec["branch"] == "idm":
            args["num_video_frames"] = 9
    return args


def measure(cuda, fn, warmup, iterations):
    for _ in range(warmup):
        fn()
    cuda.synchronize()
    samples = []
    for _ in range(iterations):
        start = cuda.Event(enable_timing=True)
        end = cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        cuda.synchronize()
        value = float(start.elapsed_time(end))
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Unexpected event duration")
        samples.append(value)
    return {"mean_ms": fmean(samples), "median_ms": median(samples),
            "sample_std_ms": stdev(samples) if iterations > 1 else None, "samples_ms": samples}


def benchmark(root, spec):
    checkpoint = local_checkpoint(root, spec)
    os.environ.update(DIFFSYNTH_SKIP_DOWNLOAD="true", DIFFSYNTH_MODEL_BASE_PATH=str(root / "checkpoints"),
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled")
    sys.path[:0] = [str(root / "src"), str(root)]
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expose exactly one BF16-capable CUDA device for this benchmark.")
    with initialize_config_dir(config_dir=str(root / "configs"), version_base="1.3"):
        cfg = compose(config_name="sim_libero", overrides=["task=" + spec["task"]])
    if not cfg.model.skip_dit_load_from_pretrain or not cfg.model.load_text_encoder:
        raise ValueError("Expected the upstream released-checkpoint evaluation configuration")
    if int(cfg.data.train.num_frames) != 33 or int(cfg.data.train.action_video_freq_ratio) != 4:
        raise ValueError("Unexpected action or video horizon")
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cuda")
    model.load_checkpoint(str(checkpoint))
    model = model.to("cuda").eval()

    torch.manual_seed(spec["input_seed"])
    image = torch.randn(spec["image_shape"], dtype=torch.bfloat16, device="cuda")
    proprio = torch.zeros(spec["proprio_shape"], dtype=torch.bfloat16, device="cuda")
    results = {}
    with torch.no_grad():
        encoded = model.encode_prompt(spec["prompt"])
        for mode in spec["modes"]:
            results[mode] = {}
            for name, text in (("prompt", None), ("cached_text", encoded)):
                args = inputs(spec, mode == "compiled", image, proprio, text)
                # Check the upstream return contract once, outside the recorded samples.
                sample = model.infer_action(**args)["action"]
                if list(sample.shape) != spec["action_shape"] or not torch.isfinite(sample).all().item():
                    raise ValueError("Expected finite [32, 7] actions")
                results[mode][name] = measure(
                    torch.cuda, lambda: model.infer_action(**args), spec["warmup"], spec["iterations"]
                )
    return {"config": spec, "torch_version": str(torch.__version__), "measurements": results}


def positive(value):
    x = int(value)
    if x < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return x


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="fastwam")
    parser.add_argument("--steps", type=positive, default=10)
    parser.add_argument("--mode", choices=("eager", "compiled", "both"), default="both")
    parser.add_argument("--warmup", type=positive, default=5)
    parser.add_argument("--iterations", type=positive, default=20)
    parser.add_argument("--upstream", type=Path, help="Path to a trusted FastWAM checkout with local checkpoints.")
    parser.add_argument("--output", type=Path, help="New JSON file. The containing directory must exist.")
    parser.add_argument("--run", action="store_true", help="Load local model weights and run CUDA measurements.")
    args = parser.parse_args(argv)
    spec = plan(args.variant, args.steps, args.mode, args.warmup, args.iterations)
    if not args.run:
        print(json.dumps({"dry_run": True, "config": spec}, indent=2))
        return
    if not args.upstream or not args.output:
        parser.error("--run needs --upstream and --output")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Choose a new file under an existing output directory.")
    report = benchmark(args.upstream.resolve(), spec)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
