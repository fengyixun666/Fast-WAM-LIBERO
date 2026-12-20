# Fast-WAM · 预测未来画面，值得多等多久？

[English](README_EN.md) · [实验日志](docs/engineering.zh-CN.md) · [模型与掩码](docs/architecture.md) · [录像索引](docs/media.md) · [复现指南](docs/reproduction.md)

用 Fast-WAM 公开权重在 LIBERO 的 **40 项任务上完成 2,000 轮评测，成功 1,943 轮（97.15%）**。为了判断是否值得在每次规划前先生成未来视频，我把相同初始状态下的任务结果和推理耗时放在一起比较。

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/mug-pudding.mp4"><img src="assets/media/paired.gif" width="840" alt="白杯与布丁任务中，两条推理路径在试次 2 和 9 上的结果正好相反。点击查看完整对照。"></a>
</p>

*把白杯放到盘里，再把布丁放到盘子右侧。左列直接根据当前画面规划，右列先生成未来视频。上排试次 2 只有左边成功，下排试次 9 只有右边成功。点击动图看完整回放。*

两种模式在这个任务中各成功 9 次。只看成功率会漏掉一个细节，**它们失败在不同的初始场景**。我把对照扩到 Goal 和 Long 两个套件，按任务和初始状态编号逐一配对。

## 同一份权重，200 对试次中有 11 对结果不同

固定 Optional-IDM 权重和采样偏移，分别运行首帧模式和显式视频预测模式。每次预测 32 个动作点，执行前 10 个后重新观察。

| 推理方式 | Goal | Long | 合计 | 单次模型调用 |
|---|---:|---:|---:|---:|
| 首帧直接预测动作 | 97/100 | 95/100 | **192/200** | **132.19 ms** |
| 先生成未来视频 | 97/100 | 96/100 | **193/200** | **424.31 ms** |

加入未来视频后，6 次由失败变成功，5 次由成功变失败。**净增 1 次成功，实测调用耗时约为 3.21 倍。** 在这组任务上，我会优先部署首帧模式，把额外计算留给值得进一步验证的场景。耗时来自单卡 A800 的独立测试，文本已预编码，计时范围为一次模型调用。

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

## 复现基准与拆解推理时间

原版采用采样偏移 5.0，每项任务运行 50 个初始编号。评测中途切到 4 个并行进程续跑。以任务结果和试次编号核对 2,019 份录像，定位到同一任务重复保存的 19 段。最终按 2,000 个独立编号计分。

![四套任务的起点、终点和成功率](assets/media/suites.jpg)

57 次失败中，26 次集中在 Long。我用 CUDA Event 逐段测量图像编码、视觉预填和动作去噪，追踪一次生成 32 个动作点的时间。下表固定原版权重和 10 步去噪，每项预热 5 次后测 20 次。

| 改动 | 计时范围 | 平均耗时 | 加速 |
|---|---|---:|---:|
| 每步重算画面 → 缓存首帧 K/V | 视频和动作核心计算 | 850.69 → 468.34 ms | **1.82×** |
| 复用 K/V，再开启编译 | 同一核心计算 | 468.34 → 75.78 ms | **6.18×** |
| 启用编译前后，均复用 K/V | 完整模型调用，文本已编码 | 484.85 → 92.38 ms | **5.25×** |

**首帧 KV Cache** 让视频专家只运行一次。动作专家在 10 步去噪中始终读取同一份视觉特征。**torch.compile** 优化每一步的计算，reduce-overhead 模式还能通过 CUDA Graph 批量提交 GPU 操作。单看动作去噪，耗时由 426.20 降至 59.57 ms。两项优化合计让核心计算提速 **11.23 倍**。[分项数据](data/timing.csv) · [计时脚本](tools/profile_latency.py) · [续跑复盘](docs/engineering.zh-CN.md)

## 1,400 轮消融 · 算几步，走几步？

在 Goal 和 Long 上分别改变去噪步数、重新观察前的执行长度和采样偏移。7 个新增配置各跑 200 轮，基线复用同任务的预跑结果。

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

```bash
python -m fastwam_eval
python -m tools.audit_recordings
python -m tools.attention_mask --layers 2 --open-current
python -m tools.explore
python -m unittest discover -s tests
```

以上命令用 Python 3.10+ 标准库即可运行。打开 `outputs/report.html` 按试次筛选，下载仓库后可用 [离线播放器](showcase.html) 跳转录像。

[模型与推理实现](https://github.com/yuantianyuan01/FastWAM) · [论文](https://arxiv.org/abs/2603.16666) · [项目分工](PROVENANCE.md)
