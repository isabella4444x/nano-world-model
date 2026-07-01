# Semantic–Trace Self-Improving World Model Verifier：方法分析与实现方案

## 0. 先澄清两个容易混在一起的工作

- **μ0** 是 arXiv:2606.13769。DINOv2 entity clustering、entity-wise keypoint
  allocation、VGGT + TAPIP3D、event-centric captioning 属于它的 TraceExtract。
- 用户给出的 **arXiv:2606.18558 是 MolmoMotion**。它的模型接口接受 user-specified
  object keypoints，因此完全可以把人工点击或 μ0/DINO keypoints 送入同一个后续模型。
  其规模化训练数据才使用自动流程：LLM 抽 object phrase → MolmoPoint 定位 → SAM3
  mask → mask 内 K-means query points → AllTracker 2D tracking → ViPE metric 3D lifting。

两条路线不是互斥的：μ0 更适合无需已知 object name 的开放式 entity discovery；
MolmoMotion 更适合任务已经指出 manipulated object、需要稳定 object mask 的场景。

## 1. Semantic World Model 到底怎样使用 semantic

### 1.1 它没有先预测未来再做 caption

SWM 直接学习：

`(current RGB, candidate action sequence, future question) -> answer`

semantic 是**输出空间和训练目标**，不是对视频 world model 的后处理 feature。训练集
SAQA 从轨迹 `(s_t, a_t, ..., s_{t+h})` 构造；在每个 `t` 采样多个 horizon，利用
未来 simulator privileged state 自动生成多个 yes/no QA，并用多种 paraphrase 扩充。
因此同一当前帧会对应不同 action horizon、不同 question 和不同 answer。

架构从 PaliGemma-3B 起步：SigLIP image tokens 经已有 projection 进入 Gemma；每个
连续 action 经一个新 linear projection 映射到 2048-d LLM embedding。输入序列是
`[image embeddings; action embeddings; question tokens]`，全参数 SFT，以 answer token
cross entropy 训练。关键判断是：语言作为输出更贴近 VLM 的原始预训练目标，比把
VLM 改成 action decoder 更可能保留组合泛化。

### 1.2 semantic 怎样用于 planning

任务被编译成 `(question, desired answer, weight)` 集合。候选动作序列的价值是目标
answer likelihood 的加权组合。作者还对动作序列的递增长度 prefix 重复提问，奖励
更早完成目标。它既可作为 MPPI 的黑盒 score，也可对 continuous action embeddings
反传，用 base diffusion policy 的动作作为初值做 gradient refinement。

长时程任务把目标拆成有顺序的 semantic subgoals；zero-action/horizon QA 判断当前
subgoal 是否已经完成，完成后切换到下一个。这里 SWM 同时充当：

1. action-conditioned future outcome model；
2. zero-horizon current-state predicate verifier；
3. planner reward model。

### 1.3 对我们最重要的缺口

SWM 的监督依赖 simulator oracle；多个 QA 的逻辑一致性、概率 calibration、自动问题
生成和 real-world label 都没有解决。它的加权平均 reward 还会隐藏关键 predicate 的
失败。我们的 compositional verifier 应保留每个 predicate 的 evidence、置信度与
abstention，而不是只输出 scalar。

来源：[SWM paper](https://arxiv.org/html/2510.19818)、
[project page](https://weirdlabuw.github.io/swm/)。

## 2. μ0 / MolmoMotion 的 trace extraction 与 representation

### 2.1 μ0 TraceExtract

**A. Semantic keypoints**

1. 在每个 chunk 的少量 representative frames 上抽取 DINOv2 patch descriptors。
2. 每帧把 patch features cluster 成 entity-level groups。
3. 相邻帧通过 bipartite matching 传播 entity identity；matching score 结合 feature
   similarity 和 spatial overlap。
4. 每个 entity 的 quota 与 visible patch coverage 成比例，同时给小 entity 最低配额。
5. 在该 entity 可见度最高的帧内做 farthest-point sampling，取得空间分散的点。
6. entity/cluster id 随 keypoint 保存，后续既是 semantic part label，也是 rigidity
   loss 的 group label。
7. track 投影到 screen-aligned 坐标后，使用 visible frames 上最大 pairwise
   displacement（trace diameter）过滤静态点；阈值是 40 px。最大直径比瞬时速度对
   tracker jitter 更稳。

**B. 3D lifting 与 tracking**

VGGT 先对 sparse anchor frames 做 global pass，建立共享坐标系；再对 dense local
chunks 重建 depth/extrinsics，并通过共享 anchors 求 SE(3) 对齐。每个 chunk 直接对齐
global anchors，避免 chain alignment 累积漂移。首 chunk 用 TAPIP3D；后续 chunk 把
上一 chunk 的 last valid world position 作为 3D query 继续 tracking。最后把世界坐标
track reproject 到每个 chunk 的 reference camera：既消除相机运动，又保留与图像 patch
对齐的 screen-aligned 3D 表示。还用 arc-length reparameterization 归一化速度。

**C. Event caption**

对 moving traces 的 per-frame acceleration 求平均并用 Savitzky–Golay 平滑；显著峰是
action anchors，低加速度 valley 是 chunk boundary，并施加最短/最长时长。VLM 看
start/mid/end frames、可选 motion mask 和 episode task，输出 start state / interaction /
end state 的结构化 caption；文本 LLM 再合并邻接 chunks，形成 event 和 task 两级语言。

**D. μ0 预测模型**

输入是 RGB、language、可选 depth、query points 和 history traces。SmolVLM2-2.2B
prefix 保留 semantic context；独立 Trace Expert cross-attend VLM KV cache。query set
是 permutation equivariant。每个 token 融合 history/future segment embedding、当前
pixel Fourier embedding、该位置 bilinear-sampled frozen DINO-base feature。

未来轨迹先减当前 3D anchor、按训练集 per-axis 95 percentile scale 归一化，再拟合
cubic B-spline control points；比 raw waypoints 紧凑、平滑、易 denoise。conditional
flow matching 生成多模态 spline controls，并加 entity-part rigidity loss。下游冻结
trace backbone，让 Action Expert 从 trace-denoising features、robot image、proprio 和
language 预测 action chunks。

来源：[μ0 paper](https://arxiv.org/html/2606.13769)、
[project page](https://mu0-wm.github.io/)。

### 2.2 MolmoMotion：相似目标，不同抽取器

其数据 pipeline 更 object-conditioned：caption 中抽 manipulated entity，MolmoPoint
给 point prompt，SAM3 给 mask，mask pixel coordinates 上 K-means 取分散 query；
AllTracker 给 persistent 2D tracks/visibility，ViPE 给 metric depth/intrinsics/poses，
back-project 到 query-time camera anchored world frame。

噪声处理使用 object rigidity prior：选择 16 条高可见、低速度 anchor tracks，计算其他
点相对 anchors 的时变距离一致性；mean-shift 先拆分误合并的多个实例，MAD 删除低 trust
tracks，再沿 camera ray 优化 depth，使用多 stride acceleration smoothness。最后按 median
3D object displacement 裁掉静止区间。

模型输入历史 RGB、2D query visual features、initial/history 3D coordinates 和 action
caption；输出 `[P,F,3]`。官方 quickstart 的 `predict_trajectory(**inputs).future_3d`
正是我们 `TraceBundle.xyz` 可以直接接入的形状。模型有 autoregressive quantized-coordinate
版本和 continuous flow-matching DiT 版本；后者 10-step Euler integration。

给定 keypoints 后，最值得复用的细节是：在 anchor-frame vision feature map 上按每个 2D
query 做 bilinear sampling，形成 point tokens；所有 metric 3D coordinates 都减去第一个
query 在当前时刻的位置。AR 版本把毫米量化的 `(timestamp, point-id, dx,dy,dz)` 序列化成
文本，只在 future answer span 上做 CE；FM 版本给 `[point,time]` 两轴加 RoPE，以 Molmo2
每层 hidden states cross-attend 一个 36-block DiT，只在 future positions 上做 flow MSE。
AR 更适合确定性轨迹和离线 verifier target；FM 快约两个数量级且能表达多模态 future，
更适合 closed-loop sampling。

MolmoMotion 到 action 的主实验也要准确理解：它没有把显式预测的 `[P,F,3]` 必然作为
ActionExpert 输入，而是用 motion-pretrained Molmo2 backbone 初始化 MolmoBot，再挂一个
flow-matching ActionExpert。ActionExpert 每层 cross-attend 对应 LM-layer representation，
输入双相机三帧历史与 robot state，输出 16-step absolute joint targets；训练时 LM answer
为空、text CE 权重为零，只优化 action flow-matching MSE。因此它证明的是 **trace/motion
pretraining representation 可以迁移到 action learning**。对 WMV，我们会同时保留：

1. implicit transfer：motion-pretrained backbone → ActionExpert；
2. explicit interface：predicted trace → sparse IDM / verifier / trace-conditioned ActionExpert。

来源：[MolmoMotion paper](https://arxiv.org/html/2606.18558)、
[repository](https://github.com/allenai/molmo-motion)。

### 2.3 必须保持的模块边界

`selector provenance` 不进入任何后续模块：

`Manual | DINOv2 | SAM mask | simulator surface → list[Keypoint] → tracker/lifter → TraceBundle → trace WM → verifier/action expert`

换 selector 只能改变 query 的位置、entity id 和可选 local feature，不能改变 trace tensor
定义、training example、world-model loss 或 action API。这样可以严格做 selector ablation，
也能让人工指定 contact/tool-tip points 与开放式 DINO entity discovery 共用全部训练代码。

## 3. 推荐 workflow：把 semantic、trace 融进 WAV

核心不是三套 score 平均，而是让不同 representation 各自承担最自然的因果问题：

```mermaid
flowchart LR
  O[Current observation] --> G[Semantic/trace subgoal generator]
  G --> SG[Predicate set + target 3D traces]
  SG --> I[Sparse trace inverse model]
  I --> A[Candidate action chunk]
  A --> N[NanoWM rollout]
  N --> S[Semantic predicate verifier]
  N --> T[Trace extractor / predictor]
  SG --> S
  SG --> T
  S --> C[Composable verifier]
  T --> C
  I --> C
  C --> Q[Decision-aware acquisition]
  Q --> E[Execute selected action]
  E --> D[Add labeled transition and update models]
```

### 3.1 三层 verification

- **SEM / state plausibility & task meaning**：对 NanoWM rollout 的末帧或 prefixes 询问
  `object relation / grasp / contact / completion`。比较 target predicate 和 predicted QA，
  并检测相关问题间矛盾。
- **DYN / action reachability**：只在 moving semantic keypoints / object traces 上训练
  sparse inverse model `h(trace_t, trace_g) -> action`；比较 inferred action 与候选 action。
  这是 WAV 的低维 action-relevant slice，比 dense DINO/NanoWM latent 更符合理论前提。
- **TEMP + SAFE**：trace 直接验证 subgoal order、persistence、collision/contact、速度和
  rigidity。它们不适合被一个通用 VLM yes/no 完全替代。

组合用 conservative geometric mean 或 minimum，并保留 per-predicate confidence；低于
coverage/calibration 门槛时 abstain。semantic 与 trace 冲突本身是一种高价值 evidence，
不能被平均掉。

### 3.2 self-improvement cycle

采用 WAV 的 goal-first 顺序，而不是先相信不成熟的 forward model：

1. 从 action-free videos / trace model 采样 plausible semantic+trace subgoals。
2. sparse trace IDM 推断能到达 subgoal 的 action chunk。
3. NanoWM 对 action rollout。
4. 比较 target 与 rollout 的 predicate vector、trace geometry 和 inverse consistency。
5. 对候选按“可能的 verifier disagreement × 是否可能改变 plan ranking ÷ query cost”排序。
6. 执行最高价值候选，取得真实 next video/trace/action；更新 NanoWM、IDM、predicate
   calibration。生成器可慢更新，防止所有组件同时自证。

WAV 只要求 verifier 对候选 prediction error 的**排序**有用，不要求初期绝对校准；这与
proposal 中 decision-aware value-of-information 很契合。

来源：[WAV paper](https://arxiv.org/html/2604.01985)、
[project page](https://world-action-verifier.github.io/)。

## 4. NanoWM 最小落地路线

NanoWM 已有 `DiffusionWorldModel.rollout(obs_0, act)` 和 CEM objective 接口，并且仓库里的
`WebDINOLatentCodec` 已从 DINOv2 去掉 CLS token、保留 dense patch grid。因此第一阶段
不应改 NanoWM backbone：

1. 用现有 PushT checkpoint 产生 candidate rollouts。
2. 将 rollout frame 送到本项目的 DINO entity sampler；真实视频和 predicted video 使用
   同一 extractor。
3. 第一版 2D trace 可用 point tracker；有 depth/intrinsics 时升到 `[P,T,3]`；也可直接
   接 MolmoMotion `future_3d`。
4. 训练小型 trace-IDM；先在 PushT 用 action chunk MSE，逐步加入 learnable entity mask。
5. 用 deterministic simulator state 生成少量 QA 作为 oracle teacher，训练/校准 semantic
   verifier；再比较 VLM pseudo-label。
6. 将 composite score 包成 CEM loss `1-score`，先做 offline ranking，再进入 online
   active collection。

### 第一组可证伪实验

| 问题 | 对照 | 指标 |
|---|---|---|
| trace-IDM 是否比 dense latent IDM 更能 OOD？ | dense DINO / random points / semantic points | action MSE、cycle ranking AUC |
| semantic+trace 是否比单一 reward 更少误接收？ | pixel/DINO goal distance、scalar VLM、WAV-only | false-positive reward、risk–coverage |
| 选择什么数据最能提升 NanoWM？ | random、uncertainty、learning progress、ours、oracle | prediction error vs interaction budget |
| representation 是否真正互补？ | SEM、TRACE、SEM+TRACE、+TEMP/SAFE | candidate ranking、PushT success、calibration |

最值得先跑的主张是：**semantic keypoint traces 是 WAV sparse inverse mask 的结构先验，
而 semantic QA 是 state plausibility 的可查询分解；二者的 disagreement 能比 pixel
uncertainty 更准确地发现 action-following failure。**

## 5. 当前代码完成度

本仓库已实现可替换的 Manual/Precomputed/DINO selector contract、selector-agnostic
TraceExtractor/TraceTrainingExample/TraceWorldModel/ActionExpert interfaces、pixel-depth lifting、
MolmoMotion adapter、μ0-style movement filter、SWM predicate scorer、trace inverse consistency、
conservative composition/abstention、verification-cycle acquisition，以及 NanoWM rollout/CEM adapter。VGGT、TAPIP3D、SAM3、
AllTracker、ViPE、learned SWM/trace/action experts 尚未复现；它们被明确保留为后端接口，
避免把概念 mock 冒充论文复现。
