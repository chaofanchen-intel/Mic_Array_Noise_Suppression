# 调研任务：PTL 358H 麦克风阵列 PoC 算法选型（NS / DoA / BF / Multi-channel AEC）

> 把本文件完整交给执行调研的 AI。结果需写成 §6 规定的两个文件，供后续实现直接使用。

## 1. 你的角色与目标

你是音频信号处理与端侧部署方向的技术调研员。目标是为下列四个功能各选出可落地的候选算法与开源实现，并说明**如何接入**本项目现有框架：

- Noise Suppression（NS）
- Direction of Arrival（DoA）
- Beamforming（BF）
- Acoustic Echo Cancellation，含 **Multi-channel AEC**（M 路采集 × R 路播放参考）

每个功能都要覆盖**传统 DSP、AI、Hybrid**三类，并给出优先级建议。不要求你写代码或跑实验；要求结论有出处、可核实。

## 2. 项目约束（必须据此筛选）

| 项 | 约束 |
|---|---|
| 平台 | Intel Core Ultra（Panther Lake）PTL 358H，Linux 用户态；CPU 为主，评估 NPU（OpenVINO）可行性；后续评估 Audio DSP（SOF firmware）下沉 |
| 麦克风数 | 主线 6 麦；4–12 麦都可能评估（阵列几何未定，可能是笔记本边框线阵或圆阵） |
| 采样率 | 16 kHz 与 48 kHz 都要考虑 |
| 实时性 | 流式处理，hop 10 ms；按算法延迟分档比较：≤ 10 ms、≤ 20 ms、≤ 40 ms、离线 |
| AEC | 多通道：M = 4–12，R = 1（R = 2 预留）；需比较"逐麦 AEC → BF"与"BF → AEC"结构 |
| 许可 | 需要用于企业内部研发，后续可能产品化。**非商用 / 无许可声明 / GPL 类**必须明确标注 |
| 框架 | C++ 实时核心 + Python 评测。传统算法将写成可移植 C kernel（调用方提供内存、process 中不分配）；AI 模型通过 OpenVINO（CPU/NPU）运行 |

本项目接口（候选实现需说明如何映射）：

```cpp
struct Aec : Module { void push_render(const AudioView& ref); void process_capture(AudioView mic, FrameCtx&); };
struct DoaEstimator : Module { void process(const AudioView& mic, FrameCtx&); };      // 输出 az/el/conf
struct Beamformer : Module { void process(const AudioView& mic, AudioView out, FrameCtx&); };  // M -> 1
struct NoiseSuppressor : Module { void process(AudioView io, FrameCtx&); };         // 原地
// Module: prepare(fs, hop, M, R, geometry, params) / reset() / block_samples() / latency_samples()
```

## 3. 每个功能需覆盖的候选范围（至少这些，可补充）

**NS**
- 传统单通道：MMSE-LSA / OM-LSA + IMCRA/MCRA、Wiener、WebRTC NS、SpeexDSP preprocess
- 传统多通道：MVDR + 后滤波（MWF）、WPE 去混响（nara_wpe）
- AI 单通道：RNNoise、DeepFilterNet 2/3、DTLN、OpenVINO Open Model Zoo 的 noise-suppression-poconetlike-0001 / denseunet-ll-0001，以及 2023–2026 年新出现的轻量流式模型（如 GTCRN、ULCNet 等，需自行核实）
- AI 多通道：FaSNet-TAC（通道数可变）、SpatialNet / McNet、ESPnet-SE 多通道 recipe
- Hybrid：mask-based MVDR/GEV（pb_bss、ESPnet 前端）+ DNN 后滤波

**DoA**
- 传统：GCC-PHAT、SRP-PHAT、MUSIC / NormMUSIC、TOPS、CSSM、WAVES（pyroomacoustics）；ODAS（SRP + 跟踪，C）
- 跟踪：Kalman、粒子滤波、ODAS tracker
- AI：DCASE SELD baseline（STARSS23）、Cross3D 等
- Hybrid：DNN 语音存在 mask 加权的 GCC/SRP

**BF**
- 固定：DAS、超指向（带 WNG 约束）、SOF tdfb（DSP 上的固定 BF 实现）
- 自适应：MVDR（DoA 或 RTF 驱动）、GSC、GEV + BAN、MWF
- AI / Hybrid：mask-MVDR/GEV、FaSNet-TAC、其他神经 BF

**AEC**
- 传统线性：SpeexDSP MDF（`speex_echo_state_init_mc`，M × R）、FDKF（频域 Kalman）、PBFDAF/NLMS（下限）
- 工程：WebRTC AEC3（多通道 capture/render 配置）、PipeWire module-echo-cancel 后端
- AI：DTLN-aec、NKF（Neural Kalman）、AEC Challenge 历年 top 方案中有开源代码的
- Hybrid：线性 AEC + 神经残余回声抑制（RES），是否有开源可用
- 多通道专项：是否存在开源的真正联合多通道 AEC（不是 M 个独立单通道实例）；R = 2 立体声 AEC 的 non-uniqueness 处理（去相关预处理）在开源实现中是否可用

## 4. 每个候选必须核实的信息

对每个候选实现，逐项填写（查不到就写 `UNVERIFIED`，不要猜）：

1. 名称、类别（传统 / AI / Hybrid）、对应功能
2. 仓库 URL、建议固定的版本（tag 或 commit）、最近维护时间
3. 许可证（精确名称）；模型权重的许可是否与代码不同；是否有专利风险提示
4. 语言 / 依赖；是否适合嵌入 C/C++
5. 支持的通道数（M、R）、是否通道数可变、是否绑定特定阵列几何
6. 支持的采样率（原生 16k / 48k / 其他）
7. 帧长、hop、look-ahead → **算法延迟**（ms），是否可流式（状态如何保存）
8. 计算量（参数量、MACs/FLOPs 或实测 RTF，注明来源和平台）
9. AI 模型：是否有预训练权重；训练数据（用于判断与评测数据是否泄漏）；导出 ONNX / OpenVINO IR 的路径；是否有人在 Intel NPU 上跑过（有出处才写）
10. 已公开的精度数字（数据集 + 指标 + 出处），注意区分作者自报和第三方复现
11. 接入本项目的方式：C++ Module 直接封装 / 改写为 C kernel / 只作 Python 精度原型；需要的改动与风险
12. DSP（SOF）下沉可行性：是否已有 SOF 组件或 HiFi 优化，内存与算力量级

## 5. 需要回答的问题（每个功能各给结论）

1. 推荐的 P0 / P1 / P2 候选，各写一句理由。每个功能至少要有"1 个传统 + 1 个 AI + 1 个 Hybrid"的可运行组合（DoA 的 AI/Hybrid 可降为 P1）。
2. 对 4–12 麦、通道数可变的支持情况：哪些方案天然适配，哪些绑定训练阵列。
3. 48 kHz 支持：哪些原生支持；哪些需要分频带处理（如 16k 主带 + 高频带）；对延迟的影响。
4. Multi-channel AEC：
   - 开源实现中的多通道能力到底是"真联合"还是"逐通道"（以源码为准，给出文件 / 函数位置）；
   - WebRTC AEC3 配置多通道 capture 时，是否每路完整处理、render 是否被下混、输出通道数；
   - "AEC → BF"与"BF → AEC"两种结构在文献中的结论和计算量对比；
   - 推荐的 MC-AEC 基线组合。
5. NPU：每个 AI 候选在 OpenVINO NPU 上的可行性判断（算子支持、状态张量、小 batch 流式开销），按"先验证哪个"排序。
6. 许可风险汇总：哪些候选因许可不能用于产品化，替代方案是什么。
7. 已知坑：版本差异、数值稳定性、步长控制、双讲检测等需要实现时注意的问题。

## 6. 交付物（两个文件）

**文件 1：`design/Algorithm_Survey_Report.md`**
- §0 结论摘要：每个功能推荐的基线组合（≤ 10 行）
- §1–§4 按功能分节：候选对比表（§4 的 12 项可合并为表格列）、P0/P1/P2 建议及理由、接入方式
- §5 Multi-channel AEC 专项（回答 §5.4）
- §6 NPU 可行性排序
- §7 许可风险与替代
- §8 实现注意事项（已知坑）
- §9 参考来源列表（URL + 访问日期）

**文件 2：`design/algorithm_candidates.yaml`**（机器可读，供实现时直接读取），每个候选一条：

```yaml
- id: speexdsp_mdf
  function: aec            # ns | doa | bf | aec
  category: traditional    # traditional | ai | hybrid
  priority: P0             # P0 | P1 | P2 | reject
  repo: https://gitlab.xiph.org/xiph/speexdsp
  version: "SpeexDSP-1.2.1"
  license: BSD-3-Clause
  weights_license: null
  language: C
  channels: {mics: "1..N", refs: "1..N", variable: true, geometry_bound: false}
  fs_native: [8000, 16000, 48000]
  frame_ms: 10
  lookahead_ms: 0
  algo_latency_ms: 10      # or UNVERIFIED
  streaming: true
  compute: "UNVERIFIED"
  pretrained: null
  training_data: null
  openvino_path: null
  npu_feasibility: n/a     # n/a | likely | unknown | unlikely, with note
  integration: cpp_module  # cpp_module | c_kernel_rewrite | python_proto_only
  sof_dsp: "UNVERIFIED"
  published_accuracy: []   # [{dataset, metric, value, source, self_reported: true}]
  risks: ["MC mode: joint vs per-channel to verify in mdf.c"]
  sources: ["https://..."]
  verified: partial        # yes | partial | no
```

## 7. 调研规则

- 结论必须有出处（官方仓库、论文、官方文档）。论文数字与仓库实际能力不一致时，以仓库源码为准并注明。
- 查不到的写 `UNVERIFIED`，不推测；不确定的标 `partial`。
- 不要下载大型数据集或模型权重；只读 README、源码、论文、模型卡。
- 只用公开资料，不在任何外部服务中提交本项目名称或内部信息。
- 篇幅控制：报告正文 ≤ 15 页等价长度；表格优先，避免长段落。
