[![Fast-WAM 在 LIBERO 的 40 项任务中完成 1,943 / 2,000 轮，成功率 97.15%](assets/libero-study.svg)](https://fengyixun666.github.io/Fast-WAM-LIBERO/)

**[项目在线展示 ↗](https://fengyixun666.github.io/Fast-WAM-LIBERO/)**　 / 　**[直接看实验 ↗](https://fengyixun666.github.io/Fast-WAM-LIBERO/report.html)**　 / 　**[播放录像 ↗](https://fengyixun666.github.io/Fast-WAM-LIBERO/showcase.html)**　 / 　[English](README_EN.md)

# 机械臂每次规划前，值得先生成未来视频吗？

我用公开权重复现了 Fast-WAM，在 LIBERO 四个套件上完成 **2,000 轮主评测**。接着固定另一份可切换推理模式的 Optional-IDM 权重，把相同初始场景逐一配对。显式预测未来视频的模式在 **200 对试次中净增 1 次成功**，单次模型调用耗时约为首帧模式的 **3.21 倍**。

## 两种模式各成功 9 次，失败的却是不同场景

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/mug-pudding.mp4"><img src="assets/media/paired.gif" width="840" alt="白杯与布丁任务中，两条推理路径在试次 2 和 9 上的结果正好相反。点击查看完整对照。"></a>
</p>

*把白杯放到盘里，再把布丁放到盘子右侧。左列直接根据当前画面规划，右列先生成未来视频。上排试次 2 只有左边成功，下排试次 9 只有右边成功。点击动图看完整回放。*

在 Long 任务 6 的十个初始场景里，这两次分歧刚好抵消。我按「套件、任务、初始编号」把 Goal 和 Long 的结果逐一配对，查清平均分里还隐藏了哪些变化。

## 200 对试次中，6 次转好，5 次转差

固定 Optional-IDM 权重和采样偏移，分别运行首帧模式和显式视频预测模式。每次预测 32 个动作点，执行前 10 个后重新观察。

| 推理方式 | Goal | Long | 合计 | 单次模型调用 |
|---|---:|---:|---:|---:|
| 首帧直接预测动作 | 97/100 | 95/100 | **192/200** | **132.19 ms** |
| 先生成未来视频 | 97/100 | 96/100 | **193/200** | **424.31 ms** |

**我的选择是优先使用首帧模式。** 187 对两边都成功，2 对两边都失败。显式预测平均多花约 292 ms，收益集中在少数初始场景。下一步值得在这 11 对结果不同的场景上重复评测，观察哪些差异能稳定复现。

*计时条件为单张 A800、预先编码指令文本、10 步动作去噪。两种模式独立计时，详情见[实验日志](docs/engineering.zh-CN.md)。*

![200 对结果矩阵与模型调用时间](assets/overview.svg)

[![11 对结果翻转 · 加速预览](assets/media/changes.gif)](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/changes.mp4)

*全部 11 对结果变化，点击查看 66 秒录像。按 [时间索引](docs/media.md) 定位具体任务，或直接查看 [配对记录](data/tasks.csv)。*

## 为什么只看首帧也能出动作？

![Action expert](assets/attention.svg)

训练时，5B 视频专家学习预测未来，1B 动作专家学习生成动作。两个专家在注意力层交换信息。下面三行是我核对的读取关系，行表示谁在读，列表示能读到谁。

| 原版训练掩码 | 当前画面 · 98 个 token | 未来画面 · 196 个 token | 动作 · 32 个 token |
|---|:---:|:---:|:---:|
| 当前画面 | ✓ | — | — |
| 未来画面 | ✓ | ✓ | — |
| 动作 | ✓ | — | ✓ |

当前画面只读自身，动作从当前画面取视觉信息，所以推理时可以跳过未来帧。若放开第一行的未来列，动作在第二层就可能经由当前画面间接读到未来。仓库里的 [掩码追踪工具](tools/attention_mask.py) 可以切换这条连接，逐层检查信息从哪里来。

Optional-IDM 训练时随机切换动作能看到的画面范围。同一套权重因此支持上面两种推理方式。[架构详解](docs/architecture.md)

## LIBERO 复现与推理耗时拆解

原版 Fast-WAM 使用采样偏移 `sigma_shift=5.0`。40 项任务各运行 50 轮，**1,943 轮成功，成功率 97.15%**。

<details>
<summary>复现日志 · 2,000 轮评测为什么留下 2,019 份录像？</summary>

录像逐轮写入，成功数等一个任务的 50 轮跑完后统一保存。切换到四进程续跑时，Spatial 任务 4 刚跑完 19 轮。这个任务从头重跑，编号 0–18 各留下两份录像。我按套件、任务和试次编号核对，评分以最终任务记录为准。

[录像审计脚本](tools/audit_recordings.py) · [试次索引](data/recordings.csv) · [评测协议](docs/evaluation.md)

</details>

![四套任务的起点、终点和成功率](assets/media/suites.jpg)

57 次失败中，26 次集中在 Long。

### 首帧缓存省计算，编译减少调度开销

我用 CUDA Event 逐段测量图像编码、视觉预填和动作去噪，追踪一次生成 32 个动作点的时间。下表固定原版权重和 10 步去噪，每项预热 5 次后测 20 次。

| 改动 | 计时范围 | 平均耗时 | 加速 |
|---|---|---:|---:|
| 每步重算画面 → 缓存首帧 K/V | 视频和动作核心计算 | 850.69 → 468.34 ms | **1.82×** |
| 复用 K/V，再开启编译 | 同一核心计算 | 468.34 → 75.78 ms | **6.18×** |
| 启用编译前后，均复用 K/V | 完整模型调用，文本已编码 | 484.85 → 92.38 ms | **5.25×** |

**首帧 KV Cache** 让视频专家只运行一次。动作专家在 10 步去噪中始终读取同一份视觉特征。**torch.compile** 优化每一步的计算，reduce-overhead 模式还能通过 CUDA Graph 批量提交 GPU 操作。两项优化合计让核心计算提速 **11.23 倍**。[分项数据](data/timing.csv) · [计时脚本](tools/profile_latency.py) · [续跑复盘](docs/engineering.zh-CN.md)

## 1,400 轮消融 · 算几步，走几步？

**去噪步数**决定模型把同一段动作修正几次。**重规划间隔**决定机械臂执行多少个动作后再看环境。在原版权重上，我分别改变这两个参数和采样偏移。7 个新增配置各跑 200 轮，基线复用预跑组的 Goal 和 Long 试次。

![去噪步数、模型延迟与执行长度](assets/tradeoffs.svg)

- **模型内部算几步**　从 10 步减到 5 步，文本预编码后的调用耗时从 92.38 降到 **62.69 ms**，完成 192/200 轮，基线为 191/200。优先考虑响应速度时，我会选 5 步。
- **机械臂走几步再看**　执行 5、10、16、32 步的成功率依次为 91.0%、**95.5%**、93.0%、89.0%。一口气走完全段时，模型失去了中途观察和纠偏的机会。
- **采样时间点如何分布**　偏移 5.0 和 1.0 分别成功 191 和 190 次。复现保留原版权重对应的 5.0。

[任务表](data/tasks.csv) · [评测定义](docs/evaluation.md) · [参数与命令](docs/reproduction.md)

## 双壶上灶 · 把执行录像和未来预测放在一起看

[![双壶上灶 · 四路加速预览](assets/media/moka-pots.gif)](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/moka-pots.mp4)

*两行是试次 4 和 8。左列采用首帧模式，右列先预测视频。观察第二只壶是否离开原位并放到灶上。*

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/prediction.mp4"><img src="assets/media/prediction.gif" width="510" alt="双壶上灶任务，预测在上，仿真观测在下"></a>
</p>

*同一任务的试次 5。上排预测，下排仿真观测。短片按重新规划的窗口拼接，每个窗口最多比较当前、第 4 和第 8 步。*

视频模式的平均 PSNR 为 **30.55 dB**，计算包含当前帧。评测时把画面相似度和仿真器的任务判定分开记录，重点复查物体是否随夹爪移动、放置位置是否满足任务要求。

## 复核实验

[运行环境与权重](docs/reproduction.md) · [实验日志](docs/engineering.zh-CN.md) · [掩码实现](docs/architecture.md) · [录像跳转表](docs/media.md)

```bash
python -m fastwam_eval
python -m tools.audit_recordings
python -m tools.attention_mask --layers 2 --open-current
python -m tools.explore
python -m unittest discover -s tests
```

以上命令用 Python 3.10+ 标准库即可运行。打开 `outputs/report.html` 按试次筛选，下载仓库后可用 [离线播放器](showcase.html) 跳转录像。

[模型与推理实现](https://github.com/yuantianyuan01/FastWAM) · [论文](https://arxiv.org/abs/2603.16666) · [项目分工](PROVENANCE.md)
