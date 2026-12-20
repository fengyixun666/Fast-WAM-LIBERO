# Fast-WAM 复现与推理分析 · LIBERO

[English](README_EN.md)  ·  [工程复盘](docs/engineering.zh-CN.md)  ·  [实验录像](docs/media.md)  ·  [模型结构](docs/architecture.md)  ·  [复现指南](docs/reproduction.md)

我用 Fast-WAM 的公开权重在 LIBERO 上复现了 4 个任务套件，**2,000 轮中成功 1,943 轮（97.15%）**。在另一组对照实验中，固定 Optional-IDM 权重，比较首帧模式和显式生成未来视频两种路径的成功率与推理延迟。

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/mug-pudding.mp4"><img src="assets/media/paired.gif" width="840" alt="白杯与布丁任务中，两条推理路径在试次 2 和 9 上的结果正好相反。点击查看完整对照。"></a>
</p>

*Long 任务 6。左列只用首帧，右列显式预测视频。每个格子内是外部和腕部视角。两行分别取初始化编号 2 和 9。动图抽帧加速，HELD 表示该局已结束并停在最后一帧。*

[全部 11 对翻转 · 66 秒](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/changes.mp4)  ·  [白杯与布丁 · 四路对照](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/mug-pudding.mp4)  ·  [双壶上灶 · 完整四路对照](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/moka-pots.mp4)  ·  [预测与仿真画面](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/prediction.mp4)

## 同一任务，两种模式各成功 9 次

Long 任务 6 要求把白杯放到盘子上，再把巧克力布丁放到盘子右侧。两种模式使用相同的 10 个初始化编号，各失败一次。

- **试次 2**　首帧模式成功，显式生成视频的模式运行到 700 步上限。
- **试次 9**　首帧模式运行到上限，显式生成视频的模式成功。

在 Goal 和 Long 的 200 对试次中，显式生成视频后有 **6 次由失败变为成功，5 次由成功变为失败**。其余 189 对结果相同。

**11 对结果翻转**　每组对照都来自同一任务和初始化编号。点击动图看 66 秒完整版。

[![11 对结果翻转 · 加速预览](assets/media/changes.gif)](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/changes.mp4)

![逐局对照矩阵和单独测得的模型调用延迟](assets/overview.svg)

首帧模式成功 192 次，显式视频模式成功 193 次。在单张 A800 上另测模型调用延迟，预先编码文本后，均值分别为 132.19 和 424.31 ms。显式生成视频的耗时为首帧模式的 **3.21 倍**。两条路径的编译选项也有差异，单次对照不足以判断多生成视频是否稳定改善任务表现。

## LIBERO 主评测

原版 Fast-WAM 在 4 个套件上各评测 10 个任务，每个任务运行 50 次。下图每列展示一个成功样本的首帧和末帧，列顶数字为该套件全部 500 轮的结果。

![四个套件各取一个成功案例，比较仿真首帧与末帧](assets/media/suites.jpg)

57 次失败中，**26 次来自 Long**。400 轮预跑和 1,800 轮消融均单独统计。

[逐任务结果](data/tasks.csv) · [评测日志与续跑记录](docs/engineering.zh-CN.md) · [统计方法](docs/evaluation.md)

### 复现中的三个问题

| 问题 | 处理与验证 |
|---|---|
| 安装后仍无法导入 LIBERO | 可编辑安装生成的包映射为空。改用兼容模式后，在源码目录之外验证导入，并检查四套任务加载与离屏渲染 |
| 第 31 步报缓存目录只读 | 前 30 步用于等待环境稳定，第 31 步首次触发策略编译。将 Triton 和 Inductor 缓存改到可写目录后，Spatial 单任务运行成功 |
| 不同配置的任务用时难以直接比较 | 将默认配置和 5 步去噪组都限定到 Goal 和 Long，平均每任务用时分别为 92.91 和 88.34 秒。模型调用延迟另行测量 |

<details>
<summary>续跑记录 · 为什么 2,000 轮评测有 2,019 段录像？</summary>

评测器每轮保存录像，跑完一个任务的 50 轮才写入任务结果。切换到 4 个进程续跑时，Spatial 任务 4 已保存了前 19 轮录像。该任务从头重跑，编号 0–18 各留下两份录像。当时的评测日志已按任务结果汇总，成功率为 97.15%。

[录像索引](data/recordings.csv) · [核对脚本](tools/audit_recordings.py)

</details>

## 推理延迟与消融实验

| 对照条件 | 测量范围 | 单张 A800 实测 |
|---|---|---:|
| 每步重算视觉 → 复用首帧 KV 并编译 | 原版，10 步去噪，视觉和动作核心计算 | 850.69 → 75.78 ms |
| 即时执行 → 编译，双方均复用 KV | 原版，文本预编码，完整模型调用 | 484.85 → 92.38 ms |
| 首帧条件 → 显式生成视频 | 同一 Optional-IDM 权重，文本预编码，完整模型调用 | 132.19 → 424.31 ms |

核心计算的 **11.23 倍**同时计入视觉缓存和编译的收益。整次模型调用的 **5.25 倍**以已启用视觉缓存的版本为基准。两组计时都不含仿真器执行。下图分别比较去噪步数和每次重规划前执行的动作数。

![去噪步数对模型耗时和成功率的影响，以及四种重规划间隔的比较](assets/tradeoffs.svg)

## 预测画面与仿真观测

**双壶上灶 · 执行结果**　两行分别是试次 4 和 8，左列用首帧，右列显式预测未来视频。

[![双壶上灶 · 四路加速预览](assets/media/moka-pots.gif)](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/moka-pots.mp4)

**同一任务 · 预测与仿真对照**

<p align="center">
  <a href="https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/prediction.mp4"><img src="assets/media/prediction.gif" width="510" alt="双壶上灶任务，预测在上，仿真观测在下"></a>
</p>

*Long 任务 8，试次 5。上排是模型预测，下排是仿真画面。每一排左侧是外部视角，右侧是腕部视角。*

策略每执行 10 个动作就重新规划，视觉采样间隔为 4 个动作。对照视频由多个短窗口拼接而成，每个完整窗口只比较当前帧、第 4 步和第 8 步。平均 PSNR 为 **30.55 dB**，其中包含当前帧。任务成败由仿真器判定。

## 复算与复现

在仓库根目录用 Python 3.10 或更高版本执行。以下命令只用标准库，无需权重和 GPU。

```bash
python -m fastwam_eval
python -m tools.audit_recordings
python -m tools.explore
python -m tools.attention_mask --layers 2 --open-current
python -m unittest discover -s tests
```

- 双击 `outputs/report.html`，切到 Long，查看任务 6 这一列对应的两次结果翻转。任务和试次从 0 编号。
- 双击 [showcase.html](showcase.html)，在本地浏览录像和逐帧对照。下载时保留完整仓库目录。
- [评测命令生成器](tools/plan_libero.py)与[模型调用计时工具](tools/profile_latency.py)默认输出计划。重新运行模型须按[环境与权重说明](docs/reproduction.md)准备依赖。

模型、权重、KV 复用和编译实现来自 [Fast-WAM 上游](https://github.com/yuantianyuan01/FastWAM)。我主要负责环境搭建、评测与消融、性能分析和结果核验。[实现分工与来源](PROVENANCE.md) · [论文](https://arxiv.org/abs/2603.16666)
