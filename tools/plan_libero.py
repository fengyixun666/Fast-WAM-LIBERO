"""Print single-process evaluation commands for FastWAM 7faa711. Never execute them.

The upstream evaluator and model are by The FastWAM Authors (MIT, 2026).
This independent planner reconstructs the recorded LIBERO experiment matrix.
"""

import argparse
from dataclasses import dataclass
import shlex

BASE = "libero_uncond_2cam224"
OPTIONAL = "libero_optional_idm_2cam224"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
ABLATION_SUITES = SUITES[2:]


@dataclass(frozen=True)
class Recipe:
    trials: int = 10
    suites: tuple = ABLATION_SUITES
    denoise: int = 10
    replan: int = 10
    shift: float = 5.0
    branch: str = ""

    @property
    def weights(self):
        return OPTIONAL if self.branch else BASE


RECIPES = {
    "smoke": Recipe(1, SUITES),
    "main": Recipe(50, SUITES),
    "pilot": Recipe(10, SUITES),
    **{f"steps-{k}": Recipe(denoise=k) for k in (2, 5, 20)},
    **{f"replan-{k}": Recipe(replan=k) for k in (5, 16, 32)},
    "shift-1": Recipe(shift=1.0),
    "optional-first": Recipe(shift=1.0, branch="first_frame"),
    "optional-idm": Recipe(shift=1.0, branch="idm"),
}


def command(preset, suite, task):
    spec = RECIPES[preset]
    if suite not in spec.suites or task not in range(10):
        raise ValueError("Suite or task falls outside the selected recipe")
    stem = f"checkpoints/fastwam_release/{spec.weights}"
    args = [
        "env", "MUJOCO_GL=egl", "DIFFSYNTH_SKIP_DOWNLOAD=true",
        "DIFFSYNTH_MODEL_BASE_PATH=./checkpoints", "HF_HUB_OFFLINE=1",
        "TRANSFORMERS_OFFLINE=1", "LIBERO_WORKER_MODE=0",
        "python", "experiments/libero/eval_libero_single.py",
        f"task={spec.weights}_1e-4", f"ckpt={stem}.pt", "seed=42", "mixed_precision=bf16",
        f"EVALUATION.dataset_stats_path={stem}_dataset_stats.json",
        f"EVALUATION.output_dir=./reproduction/{preset}",
        f"EVALUATION.task_suite_name={suite}", f"EVALUATION.task_id={task}",
        f"EVALUATION.num_trials={spec.trials}", "EVALUATION.num_steps_wait=30",
        "EVALUATION.action_horizon=32", "EVALUATION.rand_device=cpu",
        "EVALUATION.compile_action_infer=true", "EVALUATION.binarize_gripper=true",
        "EVALUATION.use_action_ensembler=false", "EVALUATION.text_cfg_scale=1.0",
        f"EVALUATION.sigma_shift={spec.shift}",
        f"EVALUATION.num_inference_steps={spec.denoise}",
        f"EVALUATION.replan_steps={spec.replan}",
        f"EVALUATION.visualize_future_video={str(spec.branch == 'idm').lower()}",
    ]
    if spec.branch:
        args.append(f"+EVALUATION.action_infer_mode={spec.branch}")
    return args


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=RECIPES, default="smoke")
    parser.add_argument("--suite", choices=SUITES, help="Default: first suite in the selected protocol.")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--task", type=int, choices=range(10), help="Task index (default 0).")
    scope.add_argument("--all-tasks", action="store_true", help="Print all tasks in scope, one command per line.")
    args = parser.parse_args(argv)
    spec = RECIPES[args.preset]
    if args.suite and args.suite not in spec.suites:
        parser.error("Ablations cover libero_goal and libero_10 only.")
    suites = (args.suite,) if args.suite else spec.suites
    tasks = range(10) if args.all_tasks else (args.task or 0,)
    for suite in suites if args.all_tasks else suites[:1]:
        for task in tasks:
            print(shlex.join(command(args.preset, suite, task)))


if __name__ == "__main__":
    main()
