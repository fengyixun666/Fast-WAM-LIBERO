# Fast-WAM 复现实验记录

[English](engineering.md) · [项目概览](../README.md) · [评测口径](evaluation.md) · [复跑说明](reproduction.md)

我用上游公开权重完成了 LIBERO 四套件评测，另外对照了两条推理路径、去噪步数和重规划间隔。下表摘自主评测结束时的汇总日志，数值为各套件的成功率（%）。

```text
=== Results Table ===
libero_spatial libero_object libero_goal libero_10 Overall
         97.40         99.80       96.60     94.80   97.15
```

评测、续跑与计时记录整理如下。录像索引和同编号试次的配对分析是在实验结束后补做的。模型、掩码、KV 复用、编译路径及常驻评测进程来自上游。

## 把一次模型调用拆开看

第一轮计时先固定原版权重和 10 步动作去噪。视频专家只用当前帧、任务和本体条件，动作在迭代，视觉条件保持固定。于是我把每层的视觉 K/V 只计算一次，测量省下多少重复计算。第二轮保留这份缓存，单独打开编译，检查动作去噪的收益。

![视觉预填与动作去噪的依赖关系](../assets/attention.svg)

**两个容易混淆的首帧时间。** 原版和 Optional-IDM 的首帧模式调用同一套推理函数，都是 98 个视觉 token，动作去噪 10 步。原版在 GPU 5 上测得 92.38 ms，Optional 首帧在 GPU 0 上测得 132.19 ms。动作去噪分项分别为 59.57 和 84.27 ms。要解释这 39.81 ms 的整次调用差距，还需同卡交替计时。比较是否值得生成未来视频时，首帧基线采用同一 Optional 权重的 132.19 ms。

## 1　LIBERO 的可编辑安装

安装记录中已有 LIBERO，但 `import libero.libero` 仍报 `ModuleNotFoundError: No module named 'libero'`。错误发生在仿真器初始化之前。

可编辑安装生成的查找器里，普通包和命名空间的映射都为空。[LIBERO 的安装脚本](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/setup.py#L14-L18) 调用 `find_packages()`，该版本外层 `libero/` 目录没有 `__init__.py`，内层 `libero/libero/` 才有。兼容安装方式通过 `.pth` 将仓库根目录加入模块搜索路径，Python 就能解析外层命名空间。

在依赖已准备好的实验环境中，使用运行评测的同一个解释器重新安装。

```bash
python -m pip install --no-deps --no-build-isolation \
  --config-settings editable_mode=compat -e "$LIBERO_ROOT"
```

在源码目录外重试导入，程序已进入 [LIBERO 的配置初始化](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/__init__.py#L5-L35)，随后才遇到配置目录写权限问题。离开源码目录做这一步，可以排除当前目录恰好使包可见的情况。

工作目录迁移后，需同步更新可编辑安装、仿真资产和自检脚本中的项目路径。环境自检覆盖四个套件、五个空动作和离屏相机渲染。首次调用策略还会触发编译，需要另测。

## 2　第 31 步的缓存写入错误

仿真运行到第 31 步时，写入 `.triton` 目录触发了只读文件系统错误。此时模型与统计量都已加载。

[仿真配置](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/configs/sim_libero.yaml#L22-L38) 中 `num_steps_wait=30`。[单局循环](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L498-L516) 在前 30 步发送空动作，等待场景稳定。第 31 步第一次请求策略预测，才需要写入编译缓存。

修复时将 Triton、Inductor 和 Matplotlib 的缓存或配置目录指向可写的实验目录。下例中的 `RUN_DIR` 需要提前指定。

```bash
export MUJOCO_GL=egl
export TRITON_CACHE_DIR="$RUN_DIR/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$RUN_DIR/cache/inductor"
export MPLCONFIGDIR="$RUN_DIR/cache/matplotlib"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$MPLCONFIGDIR"
```

重跑 Spatial 任务 0 后，单局评测通过。任务日志耗时 **102.10 秒**，包括首次编译和仿真执行。这次环境验证没有计入 4,200 条实验记录。

运行 `python -m tools.plan_libero --preset smoke` 可查看等待步数和编译开关。要验证缓存能否写入，需在上游环境中实际跑到首次预测。

## 3　从单进程切换到四进程续跑

主评测按任务存档。单进程运行时已完成 4 个任务，切换到 4 个进程后沿用原结果目录。以下为 12 月 10 日切换前后的调度日志节选。

```text
[2026-12-10 07:00:07] completed=4/40 pending=35 active_workers=1
[2026-12-10 07:00:20] completed=4/40 pending=40 active_workers=4
[2026-12-10 07:02:20] completed=4/40 pending=32 active_workers=4
```

新进程启动时，队列包含全部 40 个任务。工作进程取到任务后再检查结果文件，所以 `pending=40` 包含了已完成的 4 个任务。最终 4 个进程共跳过 4 个任务，完成剩余 36 个。

| 评测器源码 | 文件写入与续跑规则 |
|---|---|
| [单局循环](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L629-L657) | 每结束一局，就可能已经保存一份 MP4。 |
| [任务结果写入](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L766-L791) | 整个任务完成后，先写临时文件，再原子替换为最终 JSON。 |
| [工作进程循环](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L812-L828) | 领到任务后才检查结果文件。已经完整落盘的任务可以跳过，进行到一半的任务则会从首局重新开始。 |

**录像为什么多出 19 段？** 切换前，Spatial 任务 4 已保存试次 0–18 的录像，整项任务的 JSON 尚未写出。续跑时该任务从试次 0 重新开始，前 19 个编号各留下两份录像。两批文件均标为成功，其中 11 对帧数不同。

**主评测在结束时就已按任务 JSON 统计，成功 1,943 轮。** 下表把原始成绩与后续录像索引统计并列，说明直接按文件名计数会带来多大偏差。

| 统计口径 | 成功 | 总数 | 比例 |
|---|---:|---:|---:|
| 录像文件标签，含重复记录 | 1,962 | 2,019 | 97.18% |
| 主评测任务结果 | 1,943 | 2,000 | **97.15%** |

两种统计只差约 0.03 个百分点，但直接按录像计数会把 Spatial 任务 4 的权重从 50 轮放大到 69 轮。该任务在[任务结果表](../data/tasks.csv)中为 **47/50**，失败编号为 19、20 和 27。

复跑不同配置时应使用独立输出目录。[检查旧结果的函数](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L708-L710) 只按文件名匹配，不能核对已有文件的权重、采样偏移和重规划间隔。[校验程序](../fastwam_eval/records.py) 会检查任务编号与试次数，后续复核按 `(run, suite, task_id, trial_id)` 对齐。

![按套件复核四个成功样本的首末帧](../assets/media/suites.jpg)

运行 `python -m tools.audit_recordings` 可比较[录像索引](../data/recordings.csv)与任务表，列出所有重复编号和相应帧数。核对键为套件、任务和试次编号。

## 4　Optional-IDM 显存报错与计时范围

两条显存溢出日志对应不同阶段。一次发生在模型构建期间，另一次出现在编译后视觉预填充的预热阶段。

[上游 IDM 实现](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam_idm.py#L539-L550) 使用 `fullgraph=True`，[原生动作路径](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam.py#L1098-L1117) 还指定了 `reduce-overhead`。本地分段计时脚本后来对齐了上游 IDM 配置。运行记录显示，**这次修改之前，重试已经成功并写出测量结果**。两次尝试没有控制可用显存，现有记录无法确定是哪项变化让重试通过。

### 为什么有两种加速比？

原版模型固定 10 步 Euler 去噪，每项预热 5 次，再用 CUDA Event 测量 20 次并取均值。无缓存基线已经拿到首帧 VAE 编码，但每步都会重算视觉专家。缓存路径的核心时间取视觉预填充和动作循环两项独立计时均值之和。

| 测量范围 | 基准 | 对照 | 加速比 |
|---|---:|---:|---:|
| 即时执行下引入视觉 KV 复用 | 850.69 ms | 468.34 ms | 1.82× |
| 对已经使用 KV 的核心计算开启编译 | 468.34 ms | 75.78 ms | 6.18× |
| 单独比较动作循环的编译前后 | 426.20 ms | 59.57 ms | 7.16× |
| 文本已编码、两边均复用 KV 的整次模型调用 | 484.85 ms | 92.38 ms | 5.25× |

**11.23×** 对应核心计算从 850.69 降至 75.78 ms。**5.25×** 对应预编码文本下的模型调用，两端均已复用 KV。前者同时计入视觉复用和编译的收益。比值按[未舍入的均值](../data/timing.csv)计算，均不含仿真器执行，也未单独测量 CUDA Graph 重放的贡献。

仓库内的[测速工具](../tools/profile_latency.py)测量完整模型调用。执行 `python -m tools.profile_latency --variant optional-idm` 默认只打印运行计划。

## 5　同权重对照与试次配对

原版模型调用为 **92.38 ms**，Optional-IDM 显式视频路径为 **424.31 ms**。这两个数字对应不同权重。为了比较同一个模型的两种推理方式，我把权重固定为 Optional-IDM，采样偏移固定为 1。

在 Goal 和 Long 上，[两条推理路径](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam_optional_idm.py#L77-L120) 分别完成 **192/200 和 193/200**。独立计时中，编译并预编码文本后，平均调用耗时分别为 **132.19 和 424.31 ms**，后者是前者的 **3.21 倍**。仿真执行还包含视频解码等额外工作。

逐试次配对显示，Long 任务 6 的两条路径都是 9/10。首帧路径只在试次 9 失败，生成视频的路径只在试次 2 失败。合并两个套件，显式视频路径有 6 次转好、5 次转差。这 11 组场景是下一轮重复测试的优先样本。

**计时比较还要统一任务集合。** 默认配置的四套件预跑平均每任务 81.54 秒，5 步去噪只测了 Goal 和 Long，平均 88.34 秒。把默认配置也限定在这两个套件后，基线为 92.91 秒。由于实际轨迹长度也影响任务总时间，模型调用延迟另用独立计时的 **92.38 → 62.69 ms** 表示。

[![同一白杯任务下的两个结果翻转](../assets/media/paired.gif)](../assets/media/mug-pudding.mp4)

![相同分母下的去噪与重规划消融](../assets/tradeoffs.svg)

### 从汇总回到某一局

```bash
python -m fastwam_eval
python -m fastwam_eval --json
python -m tools.explore
python -m unittest discover -s tests
```

打开 `outputs/report.html`，选择 Long，查看任务 6 的试次 2 和 9。图中每列代表任务，每行代表同一初始化编号。
