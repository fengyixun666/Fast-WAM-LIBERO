# 我跑了 2,000 次 LIBERO 评测，为什么目录里有 2,019 段录像？

[English](engineering.md) · [项目概览](../README.md) · [评测口径](evaluation.md) · [复跑说明](reproduction.md)

我先数录像，文件名里标着成功的有 1,962 段。最后我报告的是 **1,943 / 2,000，成功率 97.15%**。要解释这 19 次差异，我得把三件事放在一起看。评测器什么时候写视频，什么时候才承认一个任务已经完成，中间换一批工作进程会留下什么。

这次我用的是 Fast-WAM 公开权重。模型、注意力掩码、视觉缓存、编译推理和常驻评测进程来自上游。我负责搭建仿真环境、设计和执行对照、分段计时、核对结果。复盘时我沿着调用顺序查了五处问题，每次先确认程序最后成功做完了哪一步。

## 1　安装成功，解释器却找不到 LIBERO

环境里已经有 LIBERO 的安装记录，执行 `import libero.libero` 却抛出 `ModuleNotFoundError: No module named 'libero'`。此时仿真器还没开始初始化，我先把检查范围收到了 Python 的模块查找过程。

我打开可编辑安装生成的查找器，发现普通包映射和命名空间映射都是空的。再看 [LIBERO 的安装脚本](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/setup.py#L14-L18)，它调用 `find_packages()`。这个版本最外层的 `libero/` 没有 `__init__.py`，内层 `libero/libero/` 才有。只要仓库根目录在模块搜索路径中，Python 就能按命名空间包找到外层目录。而这次生成的查找器没有把源码映射进去。

我保留上游源码，在已经装好依赖的独立环境中，用运行评测的同一个解释器重新注册可编辑包。

```bash
python -m pip install --no-deps --no-build-isolation \
  --config-settings editable_mode=compat -e "$LIBERO_ROOT"
```

我检查了生成的 `.pth` 文件，又离开源码目录重试导入。这样能排除当前工作目录恰好把包暴露给 Python 的情况。这次报错位置变了，程序已经进入 [LIBERO 的配置初始化](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/__init__.py#L5-L35)，开始尝试写配置文件。新报错说明包查找问题已经解决，接下来要检查配置目录的写权限。

后来迁移工作目录时，我同步更新了两个可编辑包的映射、仿真资产路径和自检脚本定位工程根目录的方式。四套任务集能加载，环境能推进五个空动作，我也检查了离屏渲染出来的相机画面。到这里能确认导入、资产和渲染正常，策略的编译路径还没测到。换一版打包工具后，这个兼容选项是否仍有必要，得重新看实际生成的映射。

## 2　仿真走完了 30 步，第一次调用策略就停了

视觉专家、动作专家和统计量已经加载，仿真进度条也在走。到了第 31 步，程序报文件系统只读，路径末尾是 `.triton`。为什么恰好是这一步？

我把[仿真配置](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/configs/sim_libero.yaml#L22-L38)中的 `num_steps_wait=30` 和[单局循环](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L498-L516)对上，才发现前 30 步每次发完空动作就直接进入下一轮循环。直到进度条第 31 步，动作队列才第一次请求模型预测，触发编译。这里的数字恰好标出了代码路径的切换点。

我把 Triton、Inductor 缓存重定向到可写的实验目录，单独设置了 Matplotlib 的配置位置。为了复跑时更容易检查，我把这些目录放到同一个运行目录下面，并在导入仿真组件前指定 EGL。

```bash
export MUJOCO_GL=egl
export TRITON_CACHE_DIR="$RUN_DIR/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$RUN_DIR/cache/inductor"
export MPLCONFIGDIR="$RUN_DIR/cache/matplotlib"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$MPLCONFIGDIR"
```

我重跑 Spatial 的任务 0，单局成功。原始任务记录的总用时是 **102.10 秒**。首次请求占了进度条上很长的一段等待时间，但任务计时还包含仿真等工作。我没有把 102.10 秒当成纯编译时长，也没有把这次冒烟运行算入 4,200 条对照记录。

现在运行 `python -m tools.plan_libero --preset smoke` 可以查看实际要传给评测器的等待步数和编译开关。它只打印命令。缓存目录能否写入，仍需在装好上游代码的环境里走到首次真实预测。

## 3　从单进程切到多进程，续跑的粒度暴露了出来

我先用一个进程跑每任务 50 局的正式评测，完成四个任务后，切到四个进程共用原来的结果目录。启动日志里同时出现“已完成 4 个任务”和“队列里有 40 个任务”。如果直接相加，任务总数也对不上。我沿着落盘顺序核对了三处源码。

| 我检查的位置 | 中断时会留下什么 |
|---|---|
| [单局循环](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L629-L657) | 每结束一局，就可能已经保存一份 MP4。 |
| [任务结果写入](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L766-L791) | 整个任务完成后，先写临时文件，再原子替换为最终 JSON。 |
| [工作进程循环](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L812-L828) | 领到任务后才检查结果文件。已经完整落盘的任务可以跳过，进行到一半的任务则会从首局重新开始。 |

这解释了为什么单看队列长度判断不了还剩多少工作。我把录像按套件、任务和试次编号分组。所有重复记录都落在 **Spatial 任务 4 的第 0–18 号试次**。19 对文件的成功标记全部相同，其中 11 对长度不同。比如试次 16 的两份录像分别有 131 和 120 帧。若用文件哈希或视频长度去重，至少这一对会被漏掉。

我给每条结果加上实验组，采用 `(run, suite, task_id, trial_id)` 作为唯一键。每个任务的成功编号和失败编号必须互斥，两者合起来刚好覆盖该任务全部试次。计分只使用完整的任务结果。另做视频帧数审计时，我才从符合该局结果标记的录像中取文件名时间较新的一份。

| 统计口径 | 成功 | 总数 | 比例 |
|---|---:|---:|---:|
| 直接读取全部录像文件名中的成功标记 | 1,962 | 2,019 | 97.18% |
| 按完整任务记录统计实际试次 | 1,943 | 2,000 | 97.15% |

这次总体比例看起来只差约 0.03 个百分点，但每个任务的权重已经变了。[逐任务表](../data/tasks.csv)里的 `main,libero_spatial,4` 实际是 **47/50**，失败编号为 19、20、27。若把多出来的成功录像算进去，同一任务就贡献了 69 个样本，其他任务却都只有 50 个。

我为每种配置分别指定输出目录。上游[检查旧结果的函数](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/experiments/libero/eval_libero_single.py#L708-L710)按文件名匹配，无法凭文件名确认旧权重、调度偏移和重规划长度是否与当前配置相同。这个仓库的[校验程序](../fastwam_eval/records.py)会拒绝重复任务键和不完整的试次计数。两份表可以复算计分和重复试次。帧数相同的文件是否逐帧一致，需要回到原始视频核验。

![按套件复核四个成功样本的首末帧](../assets/media/suites.jpg)

我保留了[逐条录像索引](../data/recordings.csv)。运行 `python -m tools.audit_recordings` 会列出重复键并与主实验结果交叉核对。

## 4　我还没改编译参数，显存报错的那一组已经跑通了

有一次 Optional-IDM 测速在编译后的视觉预填充预热时显存不足。还有一次失败发生得更早，模型尚在构建。两个堆栈到达的位置不同，我把它们分开排查。

我怀疑图捕获的额外内存需求，于是把自己的分段计时代码与[上游 IDM 实现](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam_idm.py#L539-L550)逐项对照。IDM 路径指定了 `fullgraph=True`，没有像[原生动作路径](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam.py#L1098-L1117)那样额外请求 `reduce-overhead`。我后来把 IDM 分段计时的编译选项改成与上游一致。

重新查任务日志和测量文件的时间后，我发现成功重试发生在这次代码修改**之前**。因此这次修改不能解释那次恢复。两次尝试的可用显存也没有做受控对照，保留下来的最新版计时脚本无法单独证明历史上每个测量阶段究竟用了哪些编译参数。

同样的谨慎也适用于加速比。我在原版权重上测十步 Euler 去噪，每项先预热五次，再用 CUDA Event 计时二十次并取均值。无缓存的核心基线已经拿到首帧 VAE 编码，每一步仍会重算视觉专家。缓存路径的核心时间则由分别测量的视觉预填充均值与动作循环均值相加得到。

| 我测的范围 | 基准 | 对照 | 加速比 |
|---|---:|---:|---:|
| 即时执行下引入视觉 KV 复用 | 850.69 ms | 468.34 ms | 1.82× |
| 对已经使用 KV 的核心计算开启编译 | 468.34 ms | 75.78 ms | 6.18× |
| 单独比较动作循环的编译前后 | 426.20 ms | 59.57 ms | 7.16× |
| 文本已编码、两边均复用 KV 的整次模型调用 | 484.85 ms | 92.38 ms | 5.25× |

**11.23×** 来自 850.69 和 75.78 两个核心时间，计算使用[未舍入的均值](../data/timing.csv)。如果把 1.82 乘以 7.16，后一个比值就漏掉了视觉预填充。对于已经缓存文本的模型调用，我会报 **5.25×**。这些计时没有隔离 CUDA Graph 重放本身的贡献，也没有覆盖完整仿真控制循环。

现在仓库里的[独立测速工具](../tools/profile_latency.py)测整次模型调用。默认执行 `python -m tools.profile_latency --variant optional-idm` 只会列出计划。历史分段计时和后来整理的工具有各自的测量范围。

## 5　同一任务都是 9/10，两条策略却各自输在不同的一局

我最初把 **92.38 ms** 和 **424.31 ms** 放在一起比较。前者来自原版检查点，后者来自 Optional-IDM。要回答同一套参数显式生成未来视频要付出多大代价，我还需要另一个基准。

我固定 Optional-IDM 权重和 shift 1，在 Goal 与 Long 共 200 个相同初始化编号上比较[两条推理路径](https://github.com/yuantianyuan01/FastWAM/blob/7faa71108368fbb3b6885649f112af607427a2d4/src/fastwam/models/wan22/fastwam_optional_idm.py#L77-L120)。独立测速中，编译并预先编码文本后，模型调用均值分别是 **132.19 和 424.31 ms**，后者耗时约为前者的 **3.21 倍**。在仿真评测里，慢路径还要把预测画面解码用于可视化。

Long 任务 6 最能说明逐局配对的价值。两条路径都是 9/10。首帧路径只输在试次 9，生成视频的路径只输在试次 2。把两套任务合起来看，生成视频挽回了 6 次失败，同时丢掉了原先成功的 5 次，最终是 **192/200 → 193/200**。我能量出明显的计算代价，成功率则只差一局。要判断这点差异是否可靠，还需要重复实验并单独检查更难的任务子集。

我在五步去噪对照中还碰到了另一个口径问题。四套件预跑平均每任务 **81.54 秒**，五步组只跑了 Goal 和 Long，平均 **88.34 秒**。把预跑也筛到这两个套件后，基线变成 **92.91 秒**，快慢关系反了。任务用时还受每局实际长度影响，所以我用相同子集比较成功数，用单独测出的 **92.38 → 62.69 ms** 说明模型延迟变化。

[![同一白杯任务下的两个结果翻转](../assets/media/paired.gif)](../assets/media/mug-pudding.mp4)

![相同分母下的去噪与重规划消融](../assets/tradeoffs.svg)

### 从汇总回到某一局

```bash
python -m fastwam_eval
python -m fastwam_eval --json
python -m tools.explore
python -m unittest discover -s tests
```

我把逐局对照做成了[离线浏览页](../tools/explore.py)。生成后打开 `outputs/report.html`，默认就是 Optional-IDM 的同权重比较。切换到 Long，在任务 6 这一列能找到上面一胜一负的两局。[测试](../tests/test_explorer.py)把页面中的结果矩阵与[统计模块](../fastwam_eval/metrics.py)逐组核对。以上命令只读取公开结果，不需要加载仿真环境或模型权重。
