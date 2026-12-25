# 画面、试次与记录 / Video index

动图为抽帧预览，点击查看完整视频。 / Click each animated preview for the full video.

[中文首页](../README.md) · [English](../README_EN.md) · [工程复盘](engineering.zh-CN.md) · [Local player](../showcase.html)

## 原版主评测 · 超时录像 / Benchmark timeouts

全局视角在左，腕部视角在右。三段录像保留了完整动作顺序。 / Fixed and wrist views, in original frame order.

| 试次 / Trial | 现象 / Observation | 帧数 / Frames |
|---|---|---:|
| [▶ Goal 3 · 17](https://fengyixun666.github.io/Fast-WAM-LIBERO/showcase.html#drawer) | 顺序颠倒 / Task order | [400](../assets/media/drawer.mp4) |
| [▶ Goal 9 · 16](https://fengyixun666.github.io/Fast-WAM-LIBERO/showcase.html#bottle) | 抓空悬停 / Empty grasp | [400](../assets/media/bottle.mp4) |
| [▶ Long 6 · 10](https://fengyixun666.github.io/Fast-WAM-LIBERO/showcase.html#occlusion) | 小臂自遮挡 / Self-occlusion | [700](../assets/media/occlusion.mp4) |

## 变体对比 / Optional-IDM comparison

下列录像按套件、任务和初始化编号配对，展示两条路径结果不同的试次。完整的 [200 对记录](../data/tasks.csv) 也包含结果相同的试次。

These clips pair runs by suite, task and initialization index. The [full table](../data/tasks.csv) includes unchanged outcomes. All clips are silent. The three benchmark videos retain the original H.264 stream.

## 全部 11 对结果翻转 / All 11 changed outcomes

[![11 对试次加速预览](../assets/media/changes.gif)](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/changes.mp4)

[打开 66 秒逐局对照 / Play the 11-pair reel](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/changes.mp4)

200 对试次中有 11 对结果不同，全部收录在这段视频中。每对 6 秒。左列为首帧模式，右列为显式生成视频模式。每个格子同时显示外部视角和腕部视角。本地播放器支持按下表跳转。

Of the 200 matched trials, 11 changed outcome, 187 succeeded in both modes, and two failed in both. Each six-second chapter samples 144 positions uniformly along the longer rollout, including both endpoints. The shorter side holds its last frame. The table gives the outcome and original frame count for each mode.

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

[![Two trial IDs on Long 6, shown from the external and wrist cameras](../assets/media/paired.gif)](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/mug-pudding.mp4)

[查看逐步仿真对照 / Play all 700 recorded steps](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/mug-pudding.mp4)

任务要求把白杯放到盘子上，再把巧克力布丁放到盘子右侧。两种模式都能移动白杯，后续动作出现分歧。录像保留了完整失败过程，单凭画面无法判断遮挡或接触力是否导致失败。

## 02　双壶上灶 / Two moka pots

[![The second pot remains off the stove in the lower right panel](../assets/media/moka-pots.gif)](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/moka-pots.mp4)

[打开四路对照 / Play the paired rollouts](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/moka-pots.mp4)

试次 4 中，首帧模式下第一只壶在炉边倾斜，第二只仍在原位。试次 8 中，显式视频路径把第一只壶放到了炉上，第二只仍在桌面。

## 如何读这两段录像 / How to read the grid

| Long task | Trial | Left · first frame | Right · generated video |
|---|---:|---|---|
| 6 | 2 | Success · 217 frames | Failure · 700 frames |
| 6 | 9 | Failure · 700 frames | Success · 219 frames |
| 8 | 4 | Failure · 700 frames | Success · 368 frames |
| 8 | 8 | Success · 388 frames | Failure · 700 frames |

两列都用 Optional-IDM 权重。每个格子左侧是外部相机，右侧是腕部相机。视频按仿真动作序号对齐，24 帧/秒。最初 30 步等待没有录入。提前结束的一侧保留末帧并标注 HELD。编号从 0 开始。

The two modes share suite, task and initialization indices. Initial images can differ slightly. Each grid preserves 24 frames per second, excluding the 30 settling steps. The evaluator records the view before each action and takes the outcome from the environment. HELD marks the shorter episode’s final frame. The homepage GIF samples more densely while both episodes are active.

## 03　模型预测与仿真 / Prediction and observation

[![Short-horizon forecasts of a two-pot task](../assets/media/prediction.gif)](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/prediction.mp4)

[Long 8 · trial 5 · 14.5 s](https://raw.githubusercontent.com/fengyixun666/Fast-WAM-LIBERO/main/assets/media/prediction.mp4)

上排为预测，下排为模拟器观测。完整窗口按当前、动作 4、动作 8 的顺序排列，末尾窗口可能较短。此视频与上面特意选出的翻转样本分开。

This visualization contains 116 frames at 8 fps. A clip begins with the current frame and includes up to two future observations. See the [PSNR protocol](evaluation.md) for the weighting of these windows.

## 04　主实验样本 / Original checkpoint

![Selected successful main-run examples](../assets/media/suites.jpg)

从左至右依次为 Spatial 0、Object 7、Goal 3、Long 8，每个取试次 0。上排是开始，下排是录像结束。每列上方的数字覆盖该套件全部 500 次。

All four examples are successful main-checkpoint trials. The outcome label comes from the task JSON because the simulator can report success after the last recorded frame.
