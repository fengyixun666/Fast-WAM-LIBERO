# When can an action depend on future video?

FastWAM's two-camera LIBERO configuration makes a useful distinction between **using a future-video training objective** and **reading future tokens while generating an action**. The native action branch has the first property. Optional-IDM can enable both.

[Trace a mask](../tools/attention_mask.py) with the Python standard library. No weights or simulator are involved.

```bash
python tools/attention_mask.py
python tools/attention_mask.py --layers 2 --open-current
python tools/attention_mask.py --variant optional-first --stage train
python tools/attention_mask.py --variant optional-idm --stage infer --json
```

## Native path

The two images form one 224 × 448 input. Spatial compression by 16 and patching by 2 on each axis give 7 × 14 = **98 tokens per latent frame**. Nine video frames encode to three latent frames. In the training graph, C represents the current frame, F the two future latent frames and A the 32 action tokens. The joint self-attention sequence has 326 tokens. Text and proprioception enter through cross-attention.

Each row below is a query. A one permits a read from the corresponding column.

| Query | C · 98 | F · 196 | A · 32 |
| --- | ---: | ---: | ---: |
| C | 1 | 0 | 0 |
| F | 1 | 1 | 0 |
| A | 1 | 0 | 1 |

At every layer C can read only C. By induction, the action stream reads inputs drawn from C and A throughout the stack. Future tokens can read each other. The action block also has dense internal attention.

**Try changing just one edge.** With `--open-current`, C may read F. The direct A-to-F entry stays zero. After two layers, the path `A reads C reads F` becomes possible. This counterfactual explains why the first-frame isolation rule matters. In training, the video loss can still send gradients through features shared with the current frame. The forward mask alone cannot measure the benefit of this supervision.

## Optional-IDM uses two training streams

For one training sample, the implementation concatenates a noisy video stream (N0, N+), a conditioning video stream (T0, T+) and the action sequence. The two streams share a physical first frame but occupy separate token positions. Each has its own first-frame isolation rule. Neither video stream reads the other stream or the action tokens.

| Tool setting | Training groups readable by A | Visual tokens cached during action inference |
| --- | --- | --- |
| `fastwam` | C, A | 98 from the current frame |
| `optional-first` | T0, A | 98 from the current frame |
| `optional-idm` | T0, T+, A | 294 from current and generated frames |

The last two rows describe two possible masks within one Optional-IDM model. Training chooses the full conditioning mask independently per sample with probability 0.5. Conditioning-video noise probability is 0 in the pinned configuration. Both masks use the same 620-token layout (294 + 294 + 32). Actions can never read the noisy target stream. The tool selects a particular mask deterministically.

At inference, `first_frame` delegates to the native action routine. The inherited joint mask accepts all supplied video tokens, and only the current frame is supplied. The two direct paths therefore have matching connectivity despite different training graphs and checkpoints. In `idm` mode a separate video denoising stage holds the first frame fixed. The resulting video provides K/V for action denoising. The tool labels generated future tokens G and traces this second stage. It does not model generation of G or expose ground-truth future observations to the simulator.

Video features are independent of the evolving action noise in these paths. Their per-layer K/V can be reused within a prediction while action queries and action K/V change. A new camera input requires fresh visual features. For cache timing and evaluation entry points, see [reproduction](reproduction.md).

## What the check establishes

Breadth-first search follows query-to-key edges backwards to input groups. Residual connections allow a shorter path to persist through extra blocks. `--layers` counts Transformer blocks, independent of Euler steps. A permitted path establishes structural reachability only. Numerical attention, gradients, caching implementations, finite precision and success rates require separate checks. This tool encodes the inspected rules directly and never imports or executes upstream code.

## Pinned source map

FastWAM revision `7faa71108368fbb3b6885649f112af607427a2d4`, © 2026 The FastWAM Authors, MIT. Model filenames below are relative to `src/fastwam/models/wan22/` in that checkout.

| Location | Rule to inspect |
| --- | --- |
| `wan_video_dit.py:517–521` and `fastwam.py:397–418` | First-frame video isolation and native action rows |
| `fastwam_idm.py:28–66,132–163,191–245` | Two disjoint video blocks and teacher conditioning |
| `fastwam_optional_idm.py:24–57,60–120` | Per-sample mask selection and inference dispatch |
| `fastwam_joint.py:29–49` and `fastwam.py:1067–1128` | Inherited all-video mask and first-frame prefill |
| `fastwam_idm.py:487–538,555–589` and `mot.py:474–578` | Generated video, per-layer prefill and cached action attention |
| `configs/model/fastwam_optional_idm.yaml:10–11,33–34` at checkout root | Branch probability, noise and video conditioning settings |
