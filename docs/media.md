# 画面、试次与记录 / Video index

[中文首页](../README.md) · [English](../README_EN.md) · [工程复盘](engineering.zh-CN.md) · [Local player](../showcase.html)

我按任务、试次编号和模式查找同一初始化条件下的不同结局。这里特意挑出有分歧的案例，完整分布以 [200 对记录](../data/tasks.csv) 为准。

I selected examples where the outcomes differed. The [full table](../data/tasks.csv) includes unchanged outcomes too. Each MP4 is silent and re-encoded from the evaluation output.

## 全部 11 对结果翻转 / All 11 changed outcomes

[打开 66 秒逐局对照 / Play the 11-pair reel](../assets/media/changes.mp4)

我把两种推理路径给出不同成败结果的 **全部 11 对** 放进这段对照。每对取 6 秒，画面左侧是首帧路径，右侧是显式视频路径。每侧内含外部与腕部视角。进入本地播放器可以按下表跳转到指定一局。

I matched all 200 initialization keys, then selected every pair with a different binary outcome. The remaining 189 pairs contain 187 shared successes and two shared failures. Each six-second chapter samples 144 positions uniformly along the longer rollout in that pair, including its endpoints. I hold the final frame of the shorter side once it ends. The last two columns give the simulator outcome and original frame count, before sampling.

| Start | Suite | Task | Trial | Short label | First frame | Video + action |
|---|---|---:|---:|---|---:|---:|
| 00:00 | Goal | 1 | 5 | Bowl on the stove | Fail · 400 | Pass · 87 |
| 00:06 | Goal | 3 | 1 | Bowl in the top drawer | Pass · 186 | Fail · 400 |
| 00:12 | Goal | 6 | 2 | Cream cheese in the bowl | Pass · 338 | Fail · 400 |
| 00:18 | Goal | 9 | 6 | Wine bottle on the rack | Fail · 400 | Pass · 143 |
| 00:24 | Long | 2 | 9 | Turn on the stove and place the moka pot | Fail · 700 | Pass · 241 |
| 00:30 | Long | 6 | 2 | White mug on plate, pudding to its right | Pass · 217 | Fail · 700 |
| 00:36 | Long | 6 | 9 | White mug on plate, pudding to its right | Fail · 700 | Pass · 219 |
| 00:42 | Long | 8 | 0 | Both moka pots on the stove | Pass · 478 | Fail · 700 |
| 00:48 | Long | 8 | 4 | Both moka pots on the stove | Fail · 700 | Pass · 368 |
| 00:54 | Long | 8 | 8 | Both moka pots on the stove | Pass · 388 | Fail · 700 |
| 01:00 | Long | 9 | 8 | Yellow and white mug in the microwave | Fail · 700 | Pass · 240 |

## 01　白杯与布丁 / Mug and pudding

[![Two trial IDs on Long 6, shown from the external and wrist cameras](../assets/media/mug-pudding.jpg)](../assets/media/mug-pudding.mp4)

[查看逐步仿真对照 / Play all 700 recorded steps](../assets/media/mug-pudding.mp4)

我用白杯入盘、布丁放到盘子右侧这个任务核对两种模式。前半段看起来都能移动杯子，结果却在第二件物体上出现分歧。我保留了所有失败帧，没有根据某一帧推断遮挡或接触力是根因。

## 02　双壶上灶 / Two moka pots

[![The second pot remains off the stove in the lower right panel](../assets/media/moka-pots.jpg)](../assets/media/moka-pots.mp4)

[打开四路对照 / Play the paired rollouts](../assets/media/moka-pots.mp4)

试次 4 中，首帧模式下第一只壶在炉边倾斜，第二只仍在原位。试次 8 中，生成视频的路径移动了第一只壶，第二只仍留在桌面。我选择这两局，是因为它们把失败发生在第一个子任务还是第二个子任务区分开了。

## 如何读这两段录像 / How to read the grid

| Long task | Trial | Left · first frame | Right · generated video |
|---|---:|---|---|
| 6 | 2 | Success · 217 frames | Failure · 700 frames |
| 6 | 9 | Failure · 700 frames | Success · 219 frames |
| 8 | 4 | Failure · 700 frames | Success · 368 frames |
| 8 | 8 | Success · 388 frames | Failure · 700 frames |

两列都用 Optional-IDM 权重。每个格子左侧是外部相机，右侧是腕部相机。视频按仿真动作序号对齐，24 帧/秒。最初 30 步等待没有录入。提前结束的一侧保留末帧并标注 HELD。编号从 0 开始。

I paired the two modes by suite, task and initialization index. The inputs were not required to be pixel-identical. The grid preserves 24 frames per second from the simulator exports, excluding the 30 settling steps. Each view is recorded before the next action. Success comes from the saved environment result. A held final frame keeps the two columns aligned without adding a simulated action. The homepage GIF samples more densely during the overlapping part of the two runs.

## 03　模型预测与仿真 / Prediction and observation

[![Short-horizon forecasts of a two-pot task](../assets/media/prediction.jpg)](../assets/media/prediction.mp4)

[Long 8 · trial 5 · 14.5 s](../assets/media/prediction.mp4)

上排为预测，下排为模拟器观测。完整窗口按当前、动作 4、动作 8 的顺序排列，末尾窗口可能较短。此视频与上面特意选出的翻转样本分开。

I retained all 116 frames of this separate visualization at 8 fps. A clip starts with the current frame and includes up to two future observations. The [PSNR protocol](evaluation.md) specifies how those windows are weighted.

## 04　主实验样本 / Original checkpoint

![Selected successful main-run examples](../assets/media/suites.jpg)

从左至右依次为 Spatial 0、Object 7、Goal 3、Long 8，每个取试次 0。上排是开始，下排是录像结束。每列上方的数字覆盖该套件全部 500 次。

All four examples are successful main-checkpoint trials. I use the task JSON for the label because the simulator can report success after the last recorded camera frame.
