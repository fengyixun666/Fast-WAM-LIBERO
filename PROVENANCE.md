# Provenance and scope

This is an independent evaluation project. The model architecture, checkpoints, inference optimizations and simulator belong to the respective upstream projects.

| Component | Reference | Role here |
|---|---|---|
| Fast-WAM | [Source at 7faa711](https://github.com/yuantianyuan01/FastWAM/tree/7faa71108368fbb3b6885649f112af607427a2d4) · [paper](https://arxiv.org/abs/2603.16666) | Released weights and implementation used for the experiments |
| LIBERO | [Source at 8f1084e](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) | Task definitions, initial states and success predicates |
| This repository | [Methods](docs/evaluation.md) · [execution guide](docs/reproduction.md) | Measurement and ablation design, data reconciliation, analysis, visualization and portable utilities |

I derived the CSVs and [selected videos](docs/media.md) from my runs. The clips retain simulator observations and model predictions, with explicit labels for held frames. Source simulator assets, the full archive of recordings, checkpoints, personal logs and environment-specific job launchers are excluded. The scripts used to collect the historical measurements were adapted for this release. The new interfaces have offline tests. A fresh simulation or GPU trace can differ from the archived observations. I used AI tools to assist implementation, analysis and documentation.

The [upstream Fast-WAM license](third_party/FastWAM-MIT.txt) is reproduced for attribution and applies to the upstream material. Consult the original projects separately for simulator, task and weight terms. No license to redistribute the weights or training data is granted here.
