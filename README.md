# Fast-WAM · 世界动作模型仿真复现与推理消融分析

我在 LIBERO 上复现了 Fast-WAM 的公开权重，完成 **40 项任务、2,000 轮评测，成功率 97.15%**。随后拆解单次推理耗时，配对比较显式未来预测的收益，并用 1,400 轮消融选择去噪步数和重规划间隔。

[基准复现](#基准复现)　·　[延迟拆解](#延迟拆解)　·　[变体对比](#变体对比)　·　[超参消融](#超参消融)

**[项目在线展示 ↗](https://fengyixun666.github.io/Fast-WAM-LIBERO/)**　 / 　**[直接看实验 ↗](https://fengyixun666.github.io/Fast-WAM-LIBERO/report.html)**　 / 　**[播放录像 ↗](https://fengyixun666.github.io/Fast-WAM-LIBERO/showcase.html)**　 / 　[English](README_EN.md)

[![Fast-WAM 在 LIBERO 的 40 项任务中完成 1,943 / 2,000 轮，成功率 97.15%](assets/libero-study.svg)](https://fengyixun666.github.io/Fast-WAM-LIBERO/)

## 基准复现

我对齐了原版 5B 视频专家与 1B 动作专家的 MoT 结构、3×3 分组注意力掩码和采样参数。设置 `sigma_shift=5.0`，在 A800 上分任务并行评测，续跑阶段使用 4 张卡。每个套件 10 个任务，每个任务 50 轮。

| LIBERO 套件 | Spatial | Object | Goal | Long | 总计 |
|---|---:|---:|---:|---:|---:|
| 完成轮数 | 487/500 | 499/500 | 483/500 | 474/500 | **1,943/2,000** |
| 成功率 | 97.4% | 99.8% | 96.6% | 94.8% | **97.15%** |

[论文表 2](https://arxiv.org/html/2603.16666v1#S4.T2) 报告 97.6%。主评测的 57 次失败都用完了动作预算，Long 占 26 次。仅 Goal 3、Long 4 和 Long 6 三项就占了 22 次。另做的 400 轮预跑、400 轮变体对比和 1,400 轮超参消融单独统计。

![LIBERO](assets/media/suites.jpg)

### 同样是超时，任务停在了哪一步？

| 试次录像 | 失败现象 | 全局与腕部画面 |
|---|---|---|
| [▶ Goal 3 · 17](https://fengyixun666.github.io/Fast-WAM-LIBERO/showcase.html#drawer) | 顺序颠倒 | 抽屉还没拉开，机械臂就先拿起碗，最后举着碗停在柜子上方。 |
| [▶ Goal 9 · 16](https://fengyixun666.github.io/Fast-WAM-LIBERO/showcase.html#bottle) | 抓空悬停 | 酒瓶仍立在桌面上，空夹爪却移到酒架上方，一直悬停到超时。 |
| [▶ Long 6 · 10](https://fengyixun666.github.io/Fast-WAM-LIBERO/showcase.html#occlusion) | 小臂自遮挡 | 白杯上盘后，小臂挡住了全局视角中的布丁。腕部画面里只露出盒子一角，机械臂反复调整，没能抓起布丁。 |

我把长任务拆开回看，逐步核对上一步是否完成、物体有没有跟着夹爪移动、下一个目标是否还看得见。

### 为什么只看首帧也能出动作？

![Action expert](assets/attention.svg)

训练时，5B 视频专家学习预测未来，1B 动作专家学习生成动作。两个专家在注意力层交换信息。下面三行是我核对的读取关系，行表示谁在读，列表示能读到谁。

| 原版训练掩码 | 当前画面 · 98 个 token | 未来画面 · 196 个 token | 动作 · 32 个 token |
|---|:---:|:---:|:---:|
| 当前画面 | ✓ | — | — |
| 未来画面 | ✓ | ✓ | — |
| 动作 | ✓ | — | ✓ |

当前画面只读自身，动作从当前画面取视觉信息，所以推理时可以跳过未来帧。若放开第一行的未来列，动作在第二层就可能经由当前画面间接读到未来。仓库里的 [掩码追踪工具](tools/attention_mask.py) 可以切换这条连接，逐层检查信息从哪里来。

[架构详解](docs/architecture.md)

<details>
<summary>复现日志 · 2,000 轮评测为什么留下 2,019 份录像？</summary>

录像逐轮写入，成功数等一个任务的 50 轮跑完后统一保存。切换到四进程续跑时，Spatial 任务 4 刚跑完 19 轮。这个任务从头重跑，编号 0–18 各留下两份录像。我按套件、任务和试次编号核对，评分以最终任务记录为准。

[录像审计脚本](tools/audit_recordings.py) · [试次索引](data/recordings.csv) · [评测协议](docs/evaluation.md)

</details>

<details>
<summary>复现中的三个问题</summary>

| 问题 | 处理与验证 |
|---|---|
| 安装后仍无法导入 LIBERO | 可编辑安装生成的包映射为空。改用兼容模式后，在源码目录之外验证导入，并检查四套任务加载与离屏渲染 |
| 第 31 步报缓存目录只读 | 前 30 步用于等待环境稳定，第 31 步首次触发策略编译。将 Triton 和 Inductor 缓存改到可写目录后，Spatial 单任务运行成功 |
| 不同配置的任务用时难以直接比较 | 将默认配置和 5 步去噪组都限定到 Goal 和 Long，平均每任务用时分别为 92.91 和 88.34 秒。模型调用延迟另行测量 |

</details>

## 延迟拆解

我用 CUDA Event 逐段测量图像编码、视觉预填和动作去噪，追踪一次生成 32 个动作点的时间。下表固定原版权重和 10 步去噪，每项预热 5 次后测 20 次。

| 改动 | 计时范围 | 平均耗时 | 加速 |
|---|---|---:|---:|
| 每步重算画面 → 缓存首帧 K/V | 视频和动作核心计算 | 850.69 → 468.34 ms | **1.82×** |
| 复用 K/V，再开启编译 | 同一核心计算 | 468.34 → 75.78 ms | **6.18×** |
| 开启编译，复用 K/V | 仅 10 步动作去噪 | 426.20 → 59.57 ms | **约 7.16×** |
| 启用编译前后，均复用 K/V | 完整模型调用，文本已编码 | 484.85 → 92.38 ms | **5.25×** |

**首帧 KV Cache** 让视频专家只运行一次。动作专家在 10 步去噪中始终读取同一份视觉特征。**torch.compile** 优化每一步的计算，reduce-overhead 模式还能通过 CUDA Graph 批量提交 GPU 操作。两项优化合计让核心计算提速 **11.23 倍**。[分项数据](data/timing.csv) · [计时脚本](tools/profile_latency.py) · [续跑复盘](docs/engineering.zh-CN.md)

### 一次调用的时间花在哪里

| 执行方式 | 文本编码 | VAE 编码 | 首帧 K/V 预填 | 动作去噪 | 文本已缓存的整次调用 |
|---|---:|---:|---:|---:|---:|
| Eager | 26.06 | 8.27 | 42.14 | 426.20 | 484.85 |
| torch.compile | 26.54 | 8.14 | 16.21 | 59.57 | **92.38** |

单位为毫秒，各项独立计时。两组都用了首帧 KV Cache。编译后，完整调用中耗时最多的仍是动作去噪，这也是后面单独扫描去噪步数的原因。

## 变体对比

**生成未来视频，能多完成多少次任务？** 同一个 Optional-IDM 检查点支持两条路径。训练时按样本随机选择动作可以读取首帧或整段条件视频，推理时就可以在两种模式间切换。Goal 和 Long 各 100 对初始场景，共 **400 轮**。

两组采样偏移均为 1.0。每次预测 32 个动作点，执行前 10 个后重新观察。

| 推理方式 | Goal | Long | 合计 | 单次模型调用 |
|---|---:|---:|---:|---:|
| 首帧直接预测动作 | 97/100 | 95/100 | **192/200** | **132.19 ms** |
| 先生成未来视频 | 97/100 | 96/100 | **193/200** | **424.31 ms** |

187 对两边都成功，2 对两边都失败。加入视频预测后，**6 次由失败转为成功，5 次由成功转为失败**。每次调用平均多花约 292 ms，200 轮净增 1 次成功。在这组任务上，我会优先使用首帧模式，再对这 11 个初始场景重复评测。

*计时条件为单张 A800、预先编码指令文本、10 步动作去噪。两种模式独立计时，详情见[实验日志](docs/engineering.zh-CN.md)。*

**多出的计算在哪里？** 首帧模式让 5B 主干读一次 98 个视觉 token。显式模式对 294 个 token 做 10 步视频去噪，随后再读一次整段来构建 K/V。按累计处理的视觉 token 数计算，`294 × 11 / 98 = 33`。同权重实测延迟比是 **424.31 / 132.19 ≈ 3.21 倍**。若以原版 Fast-WAM 的 92.38 ms 作参照，则是跨权重的 4.59 倍。

### 两种模式各成功 9 次，失败的却是不同场景

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/mug-pudding.mp4"><img src="assets/media/paired.gif" width="840" alt="白杯与布丁任务中，两条推理路径在试次 2 和 9 上的结果正好相反。点击查看完整对照。"></a>
</p>

*把白杯放到盘里，再把布丁放到盘子右侧。左列直接根据当前画面规划，右列先生成未来视频。上排试次 2 只有左边成功，下排试次 9 只有右边成功。点击动图看完整回放。*

在 Long 任务 6 的十个初始场景里，这两次分歧刚好抵消。我按「套件、任务、初始编号」把 Goal 和 Long 的结果逐一配对，查清平均分里还隐藏了哪些变化。

![200 对结果矩阵与模型调用时间](assets/overview.svg)

[![11 对结果翻转 · 加速预览](assets/media/changes.gif)](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/changes.mp4)

*全部 11 对结果变化，点击查看 66 秒录像。按 [时间索引](docs/media.md) 定位具体任务，或直接查看 [配对记录](data/tasks.csv)。*

### 双壶上灶 · 把执行录像和未来预测放在一起看

[![双壶上灶 · 四路加速预览](assets/media/moka-pots.gif)](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/moka-pots.mp4)

*两行是试次 4 和 8。左列采用首帧模式，右列先预测视频。观察第二只壶是否离开原位并放到灶上。*

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/prediction.mp4"><img src="assets/media/prediction.gif" width="510" alt="双壶上灶任务，预测在上，仿真观测在下"></a>
</p>

*同一任务的试次 5。上排预测，下排仿真观测。短片按重新规划的窗口拼接，每个窗口最多比较当前、第 4 和第 8 步。*

视频模式的平均 PSNR 为 **30.55 dB**，计算包含当前帧。评测时把画面相似度和仿真器的任务判定分开记录，重点复查物体是否随夹爪移动、放置位置是否满足任务要求。

## 超参消融

**去噪步数**决定模型把同一段动作修正几次。**重规划间隔**决定机械臂执行多少个动作后再看环境。在原版权重上，我分别改变这两个参数和采样偏移。7 个新增配置各跑 200 轮，基线复用预跑组的 Goal 和 Long 试次。

![去噪步数、模型延迟与执行长度](assets/tradeoffs.svg)

- **模型内部算几步**　从 10 步减到 5 步，文本预编码后的调用耗时从 92.38 降到 **62.69 ms**（1.47 倍，96.0%），完成 192/200 轮，基线为 191/200。优先考虑响应速度时，我会选 5 步。
- **机械臂走几步再看**　每 10 步重新观察的成功率最高，为 **95.5%**。间隔缩短到 5 步，下降 4.5 个百分点。延长到 32 步，下降 6.5 个百分点。连续执行完整段时，模型失去了中途观察和纠偏的机会。
- **采样时间点如何分布**　偏移 5.0 和 1.0 分别成功 191 和 190 次。复现保留原版权重对应的 5.0。

[任务表](data/tasks.csv) · [评测定义](docs/evaluation.md) · [参数与命令](docs/reproduction.md)

| 实验 | 测试值 | 各组成功数（每组 200 轮） |
|---|---|---|
| 去噪步数 | 2 / 5 / 10 / 20 | 190 / **192** / 191 / 191 |
| 执行后重新观察的间隔 | 5 / 10 / 16 / 32 | 182 / **191** / 186 / 178 |
| 采样偏移 | 1.0 / 5.0 | 190 / **191** |

### 复核实验

[评测命令生成器](tools/plan_libero.py) · [运行环境与权重](docs/reproduction.md) · [实验日志](docs/engineering.zh-CN.md) · [掩码实现](docs/architecture.md) · [录像跳转表](docs/media.md)

```bash
python -m fastwam_eval
python -m tools.audit_recordings
python -m tools.attention_mask --layers 2 --open-current
python -m tools.explore
python -m unittest discover -s tests
```

以上命令用 Python 3.10+ 标准库即可运行。打开 `outputs/report.html` 按试次筛选，下载仓库后可用 [离线播放器](showcase.html) 跳转录像。

[模型与推理实现](https://github.com/yuantianyuan01/FastWAM) · [论文](https://arxiv.org/abs/2603.16666) · [项目分工](PROVENANCE.md)
