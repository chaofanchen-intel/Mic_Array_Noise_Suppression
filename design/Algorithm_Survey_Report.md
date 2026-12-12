# PTL 358H 麦克风阵列 PoC：算法选型最终报告

2026-12-06 · 公开资料调研；未下载数据或权重，未运行模型或平台实验。实现级字段见 [候选清单](algorithm_candidates.yaml)。交叉审核修订见 [Cross_Review_Notes.md](Cross_Review_Notes.md)。

## §0 结论摘要

- **NS：** P0 用 Wiener / OM-LSA 路线与 WebRTC NS 建传统对照；AI 先测 16 kHz GTCRN / DenseUNet LL、48 kHz DeepFilterNet3（论文配置总延迟 40 ms；runner 档位待实测）；Hybrid 用单路神经 mask 驱动 MVDR，并消融 BF 后单路 DNN 后滤波。
- **DoA：** P0 用 GCC-PHAT 和 SRP-PHAT；P1 对照 ODAS、DCASE SELD 研究模型与 VAD/mask 加权 SRP，不把四麦 SELD 结果外推到目标阵列（Prompt 允许 DoA 的 AI/Hybrid 为 P1）。
- **BF：** P0 用固定 DAS 和自适应 MVDR，先 oracle steering；Hybrid P0 目标为 mask-MVDR/GEV（与 NS Hybrid 共用空间核；空间核可运行，但 mask 模型与权重许可未锁定，锁定前不可执行）。FaSNet-TAC 保留 P1，不排入 W4 训练：无面向 4–12 麦笔记本几何的公开因果 checkpoint，需先在 SYN 上训练，这是对“每功能 1 AI P0”规则的显式偏离；BF 的神经部分由 mask 网络承担。SOF TDFB 在后续固件阶段评估。
- **AEC：** 产品拓扑未定，先复用 PBFDAF、SpeexDSP MDF 和 WebRTC AEC3 做 `1×1` CPU 基线；若确认只需单路采集和单参考，转入单路验收（§4.1）。未确认前保留 `M=6, R=1, M→M` 逐麦验收。Microsoft ICASSP 2022 ONNX 仍是许可待确认的 `1×1` 离线 AI P0；线性 MC-AEC→BF→DF3 仍是 W7 组装对照，不填补 echo-aware RES 缺口。BF→AEC 与联合 MC-AEC 分开报告。
- **部署与数据：** 16/48 kHz 分榜，10 ms 外部 hop；传统核先跑 CPU，DenseUNet LL 首测 NPU；真实、官方仿真、SYN 和非商用对照分榜。R=2 需有两个独立且与实际播放一致的参考。

**范围与口径。** 面向 Intel Core Ultra X7 358H 的 Linux 用户态麦克风阵列 PoC，先验证降噪（NS）、声源定位（DoA）、波束形成（BF）和回声抵消（AEC）的 CPU 基线，再验证 OpenVINO NPU，最后验证 ALSA/SOF 端到端接入。默认 6 麦；按实际阵列几何和校准条件评估 4–12 麦。选型依据固定版本源码、官方模型卡和论文的对应实验；不按社区热度或不同实验的分数排榜。P0 是首轮验证，P1 是第二轮对照或有条件接入，P2 是研究或后续阶段，`reject` 表示当前路径不可选；不代表部署或许可已验收。候选的版本、计算、权重、训练数据、专利和 SOF 信息见随附清单；`UNVERIFIED` 表示尚无充分证据。延迟数值标注来源（论文/推算/实测），`latency_class` 仅在论文给出完整配置或 runner 实测后填写，推算值不入档。

**P0 状态分离（非传统 P0）：** P0 只表示首轮目标，不等于可运行、许可通过或实时达标。

| P0 候选 | 可运行前置 | 许可 | 实时档 |
|---|---|---|---|
| GTCRN | 上游流式图可运行 | MIT；权重单核 | 待测 |
| DenseUNet LL | 官方 IR；10 ms FIFO 适配 | Apache-2.0（model.yml）；OMZ maintenance，内部存档 | ≤40 候选，待测 |
| DF3 | 显式指定并记录权重 | 代码与仓内权重 MIT OR Apache-2.0 | 论文配置 40 ms；runner 待测 |
| mask-MVDR/GEV（NS/BF Hybrid） | 空间核可运行；**mask 模型未锁定** | **mask 权重许可未锁定**；pb_bss MIT | 待测 |
| Microsoft ICASSP 2022 ONNX（AEC AI） | 单麦离线脚本可跑；流式未验 | **ONNX 资产许可未确认，确认前不执行**；“仅内部评测”不解决许可 | 待测 |
| MC-AEC→BF→DF3（AEC Hybrid） | 组件可运行；需 adapter；W7 组装 | 组件许可清楚 | DF3 单项即 40 ms（论文）；链路待测 |

## §1 Noise Suppression

| 候选 | 优先级 / 类型 | 16/48 kHz、帧与接入判断 |
|---|---|---|
| Wiener；MMSE-LSA / OM-LSA + MCRA/IMCRA | P0 / DSP | Mono portable C，项目计划同时支持 16/48 kHz；冻结 STFT、噪声 PSD、先验 SNR 和时变平滑。MMSE-LSA 与 OM-LSA/IMCRA 分开跑，不混报。 |
| WebRTC NS；SpeexDSP preprocess | P0 / P1 DSP | APM 10 ms、16/48 kHz I/O，区分内部分频和全频模型；Speex 单独初始化采样率与帧长，48 kHz 效果和延迟待验。各自以 `NoiseSuppressor` 原地封装，关闭无关 APM 模块。 |
| MVDR + MWF/Wiener 后滤波；nara_wpe | P1 / DSP | 前者利用实际阵列通道，空间部分在 `Beamformer` 完成；WPE 是去混响对照，Python 在线/离线参照不代表达到实时档。 |
| GTCRN；DenseUNet LL | P0 / AI | 16 kHz mono。GTCRN 先走上游流式图，作者报告 48.2K 参数、33 MMAC/s、i5-12400 RTF 0.07；DenseUNet LL 有官方 IR、8 ms patch、24 ms 输出位移和 39 对状态张量，接 `OvModel`，用 FIFO 适配 10 ms。 |
| DeepFilterNet2/3；RNNoise | DF3 P0；DF2/RNNoise P1 / AI | 原生 48 kHz mono；用 DF3 Rust/C 参考及 RNNoise C 路径作 CPU 对照。RNNoise 的 480 samples 是调用 hop；论文 20 ms Vorbis 窗、50% 重叠，推得算法延迟约 10 ms（推算值，runner 档位待测），87,503 权重、约 40 MFLOPS。DF3 论文配置：20 ms 窗、10 ms hop、2 帧 look-ahead，总延迟 40 ms，i5-8250U 单线程 RTF 0.19；只有超出论文配置的实际额外等待才会使其离开 ≤40 档，runner 档位待测。固定版 README/help 文字称默认 DF2，但 `df/enhance.py` 的 `DEFAULT_MODEL` 为 DeepFilterNet3，文档与代码不一致，须显式指定并记录权重；local-SNR 门控使逐帧算量可变，按最坏帧计。 |
| DTLN；PoCoNet-like | P1 / P2 AI | 均为 16 kHz mono。DTLN block 32 ms、shift 8 ms，作者报告 32 ms 延迟，runner 档位待测；PoCoNet-like 128 ms patch、40 ms 位移、50 对状态，超过本项目实时档，用于宽延迟质量/编译对照。 |
| Fast-ULCNet / ULCNet；UL-UNAS | P2 / AI | Fast-ULCNet 有公开训练代码，checkpoint/流式导出待核。UL-UNAS 有 16 kHz 单路流式 ONNX 和示例（512/256 samples 窗/步），图与权重的许可、端到端延迟及 NPU 编译仍待验。 |
| FaSNet-TAC、SpatialNet、McNet、ESPnet-SE 多通道 recipe | P2 / AI | Python 质量原型；TAC 的模型设计支持可变 M，不等于任意几何或实时；其余按 checkpoint 核对输入维度、参考麦、训练几何和因果版本，不把固定输入模型补零当作原生支持。McNet 仓库无 LICENSE、仅发布 offline checkpoint，只作研究引用。 |
| ESPnet/pb_bss mask-MVDR/GEV + 可选 DNN 后滤波 | P0 / Hybrid | 先用训练完成的 mask 或在授权数据上按 recipe 训练，Python 端组合；C++ 用共享 STFT 和可变 M 协方差核，BF 后 `NoiseSuppressor` 仅吃一路。单路 mask 可用于全部通道的加权协方差，但不能拿增强波形直接当作 mask。 |
| H-GTCRN | P2 / Hybrid | 有 16 kHz 双路 checkpoint，离线 WPE/AuxIVA + 神经 mask；按仓库 checkpoint 目录区分变体，README 指出论文图表的变体标签互换。不外推为 4–12 麦实时方案。 |

**可复现入口：** 传统 WebRTC NS；AI OMZ 官方 C++ CPU demo（48 kHz 则 DF3 CLI/C 路径）；Hybrid ESPnet mask→MVDR 或 DAS/MVDR→DF3（无需预设多通道模型）。硬性低延迟档先用简单传统核挑战；不能把 16 kHz 模型上采样后计作原生 48 kHz。48 kHz 可对照原生全带与低带处理+等群时延高带旁路/轻抑制；后者另记重采样与分合频延迟、高带噪声泄漏和交叉区相位。

## §2 Direction of Arrival

| 候选 | 优先级 / 类型 | 接入与风险 |
|---|---|---|
| GCC-PHAT + 几何解算；SRP-PHAT | P0 / DSP | `DoaEstimator` 从坐标预计算 TDOA 查表；16/48 kHz 均可设计，10 ms 为外部 hop，分析窗和定位刷新周期独立。M 可在 `prepare` 改变；SRP 搜索成本随麦对、候选方位数和频带扩大。 |
| ODAS；Kalman、粒子滤波 | P1 / DSP | ODAS C 作为 SRP/跟踪系统对照；先用离线 runner 接配置和时间戳，再决定是否嵌入。Kalman 跟踪低成本；粒子滤波保留多假设但成本随粒子数增长。 |
| MUSIC、NormMUSIC、TOPS、CSSM、WAVES | P1 / DSP | pyroomacoustics Python reference；比较源数假设、协方差估计所需快拍和稀疏频点。CSSM/WAVES 等处理宽带不等于保证 48 kHz 实时。 |
| DCASE STARSS23 SELD baseline | P1 / AI | 官方 dev split 训练/评估，先做 24 kHz FOA/四面体 MIC 原任务复现；未核到可直接复用的权重。新几何重训/验证，不能拿 4ch checkpoint 直跑 6ch。 |
| DNN VAD/mask 加权 GCC/SRP；Cross3D | P1 / P2 Hybrid | 先用 RNNoise 语音概率给 SRP 更新/置信度门控；频点加权则需要对齐的 speech mask，再加 Kalman。Cross3D 是 SRP 图→因果 3D CNN，AGPL-3.0，Release v1.0 有论文阵列的预训练模型（换几何须重训），研究对照。SOF `tdfb_direction.c` 是固件内置的能量 VAD + 成对互相关方位估计，可作 P2 DSP 形态参考。 |

**可复现入口：** Python pyroomacoustics SRP；DCASE 官方训练/评测 recipe；RNNoise VAD→SRP 加权/门控（待接线，分别报告无门控、真值门控、估计门控）。`FrameCtx.doa` 输出 az/el/conf 和时间戳；ULA 的前后/俯仰不可辨识按阵列配置的等价方向打分，不把未定义俯仰计作估计；静音输出低置信或无检测，不沿用旧位置冒充新观测。48 kHz 定位可获更细采样时差，但仍受孔径、空间混叠和有效频带限制。

## §3 Beamforming

| 候选 | 优先级 / 类型 | 接入与风险 |
|---|---|---|
| DAS；WNG 约束超指向 | P0 / P1 DSP | 可变 M 的 16/48 kHz 固定核；DAS 作 sanity check，超指向用扩散噪声模型和 WNG 下限，阵元校准不可靠时退回 DAS。 |
| MVDR；GEV+BAN、GSC、MWF | P0 / P1 DSP | MVDR 先用 oracle 方向再换 DoA/RTF；GEV 不保证目标无失真，记录 BAN；GSC 检查阻塞矩阵泄漏；MWF 量化近端失真。均需按实际 M 重建状态。 |
| SOF TDFB | P2 / DSP | SOF 固定 filter-and-sum 时域 FIR（非自适应，方向切换为预计算系数组切换），有 generic/HiFi3/HiFi EP 实现和 Octave 设计脚本。上限：每组件最多 16 个 FIR、每个 ≤256 taps（48 kHz 约 5.3 ms）、系数块 ≤16 KiB、16-bit 系数；最大麦数取平台 `CONFIG_PLATFORM_MAX_CHANNELS`。若每个波束对 M 麦各用独立 FIR，M=12 双波束需 24 个 FIR、超出单组件上限；其他滤波器组织方式按实际配置另算。系数和 topology 依几何，目标 firmware/拓扑、采样率、SRAM 和周期仍待测。先与 CPU DAS/FIR 做同系数数值对照。 |
| FaSNet-TAC | P1 / AI | Asteroid/PyTorch 训练/推理参照；冻结模型、前后文、掩码/输出、通道排列和 checkpoint。原模型可变通道设计不免除换阵列/换采样率验证。无可直接运行的目标几何因果权重，故不升 P0（见 §0）。 |
| ESPnet/pb_bss mask-MVDR/GEV | P0 目标 / Hybrid | mask 模型与权重许可锁定前不可执行。与 NS Hybrid P0 同一空间核和同一次运行，分别按 BF 与 NS 口径计分。可用 Python recipe 验证；C++ 拆成 mask 网络与 `Beamformer` C 求解器，固定/量化图时优先单路 mask，避免为每种 M 重编空间运算。 |

**可复现入口：** pyroomacoustics DAS/固定方向对照、Asteroid FaSNet-TAC 按 recipe 训练、ESPnet mask-MVDR。`Beamformer` 只输出一路，steering 取 `oracle_doa` 或 `doa`；记录 RTF reference mic、对角加载、条件数、协方差忘却因子、权重刷新/crossfade。项目核可做原生 16/48 kHz；仅 16 kHz 神经 mask 用于 48 kHz 空间核时，高频 mask/passthrough 必须单独定义，不能盲目外推。用 `WNG/DI` 和 SI-SDRi/WER 共同判断鲁棒性，不只看降噪量。

## §4 Acoustic Echo Cancellation

| 候选 | 优先级 / 类型 | 接入与范围 |
|---|---|---|
| NLMS、PBFDAF；FDKF | P0 / P1 DSP | 16/48 kHz 项目 C kernel；NLMS 首先验证接线与残差，PBFDAF 适合长尾，FDKF 对照收敛/双讲。R 路参考分别入滤波器，逐麦输出，不宣称跨麦联合。 |
| SpeexDSP MC-MDF；WebRTC AEC3 | P0 / DSP | 前者是 C、显式 M×R，接线和版本陷阱见 §5；后者是 C++ 工程对照，16/48 kHz I/O、10 ms API，须验收实际处理通道。 |
| Speex 去相关；PipeWire | P1 / DSP/工程 | 去相关是 R=2 的播放预处理；PipeWire 是 E2E 音频图对照，实际 SPA backend 的通道映射与独立 APM 不等价。 |
| ICASSP 2022 Microsoft ONNX baseline；DTLN-AEC；NKF-AEC | P0/P1/P2 / AI | 均按 16 kHz `1×1` 验证，绝非 MC-AEC。Microsoft 参考脚本 20 ms window/10 ms hop（文件 demo 不证明流式部署），官方 ONNX 最易接 OpenVINO；定为 P0 单麦离线候选，ONNX 资产许可确认后执行（“仅内部评测”不解决许可）；DTLN-AEC（arXiv 2010.14337）公开 128/256/512 单元三档（1.8M/3.9M/10.4M 参数，512 为参赛版）两段 TFLite，32 ms block/8 ms hop（32 ms 为推算值，档位待测），按原生状态顺序运行；NKF 仅 5.3K 参数、RTF 0.09，是线性 AEC 且需外部时延补偿；固定版 `src/nkf.py` 文件头声明 BSD-3-Clause，但不覆盖 `utils.py` 与 `nkf_epoch70.pt` 权重（仍未核），作为研究参照。 |
| 线性 MC-AEC→BF→DF3 | P0 / Hybrid（W7 组装对照） | 组件均可运行且许可清楚，作为组装阶段的 AEC Hybrid 对照定 P0；不计入 M→M 验收，也**不填补 echo-aware RES 缺口**（该缺口仍开放）。W4 只确认各组件单独可运行。48 kHz PBFDAF（或通过 §5 验收的 Speex MC-MDF）先完成 M→M，再经 BF 将一路送 DF3。DF3 不吃 render 或 echo estimate；它是通用后滤波，不是 echo-aware RES，最终 M→1 指标不替代 M→M 基线。 |
| 线性 AEC+Deep RES；WebRTC neural residual estimator 注入 | P1 / P2 Hybrid | 线性 AEC→BF→单路神经 RES，或 BF→AEC→RES，先核具体模型输入和回声估计语义。WebRTC hook 说明可注入估计器，不等于提供可部署公开权重。 |
| GFTNN；Integrated_AEC_NR | P2 Hybrid/研究；P1 DSP 原型 | GFTNN（ICASSP 2022，WAcc 第 1、总分第 3）为线性 AEC+网络后滤波，仓库只有 demo 与 echo-aware loss，无 LICENSE、无推理代码和权重，不可运行。Integrated_AEC_NR 有 MATLAB 组合与 MWF 对照，范围见 §5。 |

**可复现入口：** SpeexDSP `speex_echo_cancellation()`（同步 PCM）；Microsoft ICASSP 2022 ONNX 推理作为 mono AI；线性 MC-AEC→BF→DF3 使用清单锁定的组件，仍需 adapter，先做开启/关闭 DF3 的同输入远端、近端和双讲对照。Deep RES 另列为有条件研究组合，先核输入/训练域、代码和权重授权；无授权时可在获准数据上自训 echo-aware RES，保留 AEC3 统计 RES 作为无需神经权重的对照。48 kHz 主榜用传统原生 I/O；16 kHz AI/RES 如作低带对照，高带 echo 不可仅上采样或直接宣称消除，保留或单独抑制并量测延迟。`Aec::push_render` 由 runner 喂时间对齐的参考，`process_capture` 原地输出 C 路；C 为 AEC-first 的 M 或 BF-first 的 1。

### §4.1 单路 AEC 的选型与验收

`C` 是 AEC 实际处理的采集路数，`R` 是实际使用的播放参考路数，`M` 是物理麦数。单麦直入或固定选一支麦、且有一路有效参考时为 `C=1, R=1`（下文简称 `1×1`）；物理阵列先合成一路时也可复用单路算法，但属于 **BF→AEC**，须单列，比较固定 BF 与更新权重时的重收敛。若一路采集、两路有效参考，仍须评估 `C=1, R=2`（两条回声路径）；拿真实双参考与参考下混对照，不把下混当作等价替代。没有可用的同步播放参考时，先打通 loopback；无参考抑制另设任务，不计入本节 AEC 验收。

| 优先级 | 选项 | 适用场景与边界 |
| --- | --- | --- |
| P0 / DSP | 项目 PBFDAF、SpeexDSP MDF、WebRTC AEC3 | PBFDAF 是受控长尾线性基线；SpeexDSP 用 [`speex_echo_state_init()` + `speex_echo_cancellation()`](https://www.speex.org/docs/manual/speex-manual/node7.html) 作原生单路 C 对照；AEC3 用 mono 10 ms APM 作带延迟管理和残余回声抑制（RES）的通话工程对照，关闭无关 NS/AGC。NLMS 留作短尾接线诊断，不用作长尾默认方案。 |
| P1 / DSP | FDKF；SpeexDSP MDF + 统计 RES | FDKF 用于双讲和路径突变的线性估计对照；若线性抵消后的残余回声明显，可将 Speex preprocessor 关联 echo state，关闭无关 NS/AGC，并报告 RES 开关两组结果。它不需要模型权重，不等于神经 RES。 |
| P0/P1/P2 / AI | Microsoft ICASSP 2022 ONNX / DTLN-AEC / NKF-AEC | 均为已有 `1×1` 候选，先走 16 kHz 分榜；Microsoft P0 仅在模型资产许可确认后做离线评测，DTLN P1 核状态与权重，NKF P2 是需要外部时延补偿的线性研究对照。不能把上采样的 16 kHz 结果记作 48 kHz 全带消回声。 |
| P2 / DSP 研究 | [APA](https://www.mathworks.com/help/dsp/ref/dsp.affineprojectionfilter-system-object.html)、[常规 RLS](https://www.mathworks.com/help/dsp/ref/dsp.rlsfilter-system-object.html) | APA 用多组近期参考向量更新，可比较强相关语音激励下的收敛，代价是额外矩阵运算；常规 RLS 通过逆相关矩阵做指数加权估计，计算和状态随滤波器长度平方增长。仅在收敛仍是瓶颈时做短尾诊断，不作为已有实现或首轮交付。 |

三种 DSP 实现已有 [W3 基线记录](../docs/W3_baseline_results.md)，其中含 AEC Challenge 单麦对照；这是可复用的起点，不是单路产品验收。补测用获准的 AEC Challenge 单麦数据和 `1×1` AEC-SYN：同一采集/参考、固定输入增益，分 16 kHz 和原生 48 kHz，记录帧长、尾长、参考时延与补偿方式。受控对比用统一对齐；系统对比保留 AEC3 等自带延迟管理，另测偏移/漂移、路径突变和削波。远端单讲报告 ERLE 和收敛/重收敛时间；双讲看残余回声和近端语音保真（有真值时用 SI-SDR，实录辅以 AECMOS 与听测）；近端单讲检查误抑制。线性输出与 RES 后输出按阶段标注；在 358H 分别记录端到端延迟、每帧 P95/P99 和 CPU 开销。`1×1` 出分不能替代阵列逐麦、双参考或 BF→AEC 的验收。

## §5 Multi-channel AEC 专项

| 实现/判定 | 源码证据与接入动作 |
|---|---|
| **SpeexDSP MC-MDF：多参考、逐麦滤波，非空间联合** | [1] `speex_echo_state_init_mc()` 在一个 state 内分配 `C*K*M*N` 权重（源码的 `C/K/M/N` 分别为采集/参考/分区/FFT 长度）；`speex_echo_cancellation()` 每麦合成所有 R 路回声并按该麦误差更新，还有共享参考谱/增益、饱和与双路径统计。不是 M 个独立实例，也没有跨麦协方差/联合空间目标。对齐由 runner 完成，直接用交织 PCM16 同步 API，`SPEEX_ECHO_SET_SAMPLING_RATE` 配置 16/48 kHz；不要用隐含两帧参考延时的 playback/capture API。 |
| **SpeexDSP 1.2.1 接入阻断项** | [1] `speex_echo_state_reset()` 的 `W/foreground/X` 清零边界未乘相应 C/K；换文件/断流应在非实时路径重建状态或采用经审计修复，核对隐式异常 reset 亦会调用同一路径。用单路独立回声和顺序换流做 fresh-state parity。`speex_echo_get_residual()`、`last_y` 和 impulse-response control 不是逐麦全带 echo estimate；输出含 DC notch/预加重相关处理，不得用原始 mic 减输出冒充 `echo_estimate()`；未导出对齐纯线性 echo tap 前 `linear_subtractive=false`。自适应控制统计跨全部麦共享，内部 screwed-up 复位与 sanity 失败处理作用于整个 state（后者可使全部 C 路输出置零）。逐麦注入故障（削波、断线、大增益差），验证哪些条件实际触发复位/置零及对其他麦的副作用；不预设任一单麦削波必然触发。 |
| **WebRTC AEC3：配置正确可逐麦处理，API 路数不等于内部路数** | [2] `AudioProcessingImpl::{num_proc_channels,InitializeEchoController,ProcessCaptureStreamLocked}`：开启 `pipeline.multi_channel_capture`、不触发支持 kill switch、float `StreamConfig` 的输入/输出均设 M；关闭时活跃 AEC 内部降为 1，即便外部 buffer 仍声明 M，也不是 M 路独立消回声。`Subtractor::Process()` 对全部 capture 通道分别运行 refined/coarse filters，低带线性抵消共用 render buffer；多频带后抑制另计。`GetLinearAecOutput()` 是每个内部处理通道的 16 kHz 线性抵消后**残差**，不是 echo estimate；高带/全带精确减法指标不适用。 |
| **WebRTC render 可能两次变 mono** | [2] APM `InitializeLocked` 默认 1，`pipeline.multi_channel_render` 与支持开关允许 R；AEC3 `Initialize/EmptyRenderQueue/FillSubFrameView` 依据内容检测选 1 或 R，mono 时可取第 0 路或在特定内容状态下求平均，内容状态变更会重建内部处理器。R=2 需记录配置、检测状态和有效 R，并在稳态验证无意外重建/分配；固定版对 M=4/6/8/12、R=1/2 做独立通道激励/串扰检查。只在延迟估计子模块做 downmix 与整个抵消降为 mono 要分开报告。 |
| **PipeWire：传递通道配置，不保证有效 R** | [2] 固定版 `aec-webrtc.cpp` 依据 capture/playback 通道数设置 multi-channel flags，并传入相应 `StreamConfig`；不会绕过 APM/AEC3 的内部降路逻辑。把 PipeWire 图、声明通道数、内部有效通道数分别记录。 |
| **R=2 non-uniqueness 与开源联合路线** | 参考高度相关时，多组路径可解释同一回声，路径改变后泛化可能变差。[1] `speex_decorrelate_new/speex_decorrelate` 有现成相位/可选噪声扰动；必须把同一份处理后的 PCM **同时**送实际播放和 AEC 参考，做相关性、ERLE、重收敛和听感 A/B，不把 AEC3 stereo detector 当作去相关。[3] Integrated_AEC_NR 是可查的 MIT MATLAB 多麦/多扬声器 AEC+空间降噪联合处理研究对照；它不证明有量产 C/C++ 流式、跨采集联合自适应的 `M→M` AEC。后者、神经联合 MC 的公开可直接接入实现仍 `UNVERIFIED`。 |

| 结构 | 同条件比较 |
|---|---|
| A：AEC→BF | 首选验收结构。保留 M 路空间观测，滤波器受各自麦克风路径驱动；逐路非线性后抑制可能扰动相位和协方差。加 RES 时对线性 echo estimate 用与信号相同的 BF 权重，不能用不同 steering。 |
| B：BF→AEC | 固定 DAS 权重时先测成本收益，再测自适应 BF；前级可抑制噪声，但时变权重会改变等效回声路径，测切换后重收敛、双讲保真与 steering 偏离。不计入 M→M 门槛。 |

相同每路径滤波长度 L（samples）时，A/B 的 AEC tap 数分别为 M×R×L 与 R×L；M=6 时这一项约 6 倍，R=2 较 R=1 理想 tap 翻倍，公共 FFT/缓冲/后抑制及 BF 算量不按同一比例。48 kHz、200 ms、M=6、R=1 时简单 float32 时域 tap 约 225 KiB（B 约 37.5 KiB）；Speex 10 ms、20 分区、960 点 packed FFT 的双滤波权重本身约 900 KiB（float 两份，不含其他状态），不能据此断言塞入 PTL DSP。文献 [3] 支持：固定 BF-first 与动态 BF-first 不等价，联合优化在特定场景可改善但并无通用胜者。P0 固定输入、回声尾长/延迟条件、BF 配置、R 和场景分段，对比 A/B 及 no-op；R=2 用独立、相关、同信号三种 SYN 激励，实际硬件参考语义确认后才扩展真实轨。

## §6 OpenVINO CPU/NPU 验证顺序

所有无直接目标平台证据的模型均不标为已在 Intel NPU 跑通；`unknown` 是图/精度/性能待验。目前 Linux 358H 的插件版本、驱动、固件和设备可见性是独立门槛。OpenVINO 有模型转换路径、平台有 NPU TOPS，不证明图能全量编译或达到 hop 预算 [9]。

| 顺序 | 候选与首测阻断项 |
|---|---|
| 1 | **DenseUNet LL**：官方 IR，batch=1，先验证 39 对状态绑定、复位和复用后 p99；比较把状态留在推理侧与逐步 host 传输。Open Model Zoo README 已声明作为模型源处于 maintenance mode：内部镜像 IR 与 checksum，并在固定 OpenVINO 版本上验证 IR 可加载。 |
| 2 | **GTCRN、Microsoft AEC ONNX、DTLN/DTLN-AEC**：固定 ONNX/可验证的双模型导出；先做 CPU parity，检查 GRU/LSTM、split/concat、量化及状态固定形状。FFT/iFFT 初期在 CPU，记录这是混合执行。 |
| 3 | **DeepFilterNet2/3、RNNoise、Fast-ULCNet/ULCNet、UL-UNAS**：DF2/DF3 有上游 ONNX 归档和导出脚本，UL-UNAS 有流式 ONNX；其余先查可授权资产与导出路径。逐模型核对 C/Rust/Python 参考的预后处理和状态，不能把 ONNX 发布视为 NPU 通过。 |
| 4 | **ESPnet mask、FaSNet-TAC、SpatialNet、McNet、DCASE SELD、Cross3D、H-GTCRN**：先固定 M、时间窗和 checkpoint，审查 attention/卷积、动态轴、复数算子、上下文；CPU C 核保留协方差求解或 SRP，单独计跨设备开销。 |
| 5 | **NKF、Deep RES、GFTNN、WebRTC neural RES**：缺许可、可用图、权重或 checkpoint 时先阻断；NKF 还要验证频域递归状态和逐 bin 更新；无 estimator 模型不测 hook。 |
| 独立 | **PoCoNet-like**：已有 IR，可做长块图覆盖检查；不排在 ≤40 ms 主线上。DSP 候选不跑 NPU。 |

每项记录 CPU/CPU+NPU 的逐帧误差、首次编译和 warmup（不计稳态）、整图编译日志、设备映射、p50/p95/p99/max、超期率、RTF、峰值内存和状态搬运。`CPU`、显式 `NPU` 和有 fallback 的组合分列。不承诺 NPU 胜于 CPU；先保证帧正确，再比较实测时延/功耗。48/16 kHz、单模型/多实例分别记录。

## §7 许可、权重与 SOF 下沉

| 风险 | 决策与替代 |
|---|---|
| 宽松许可代码 | SpeexDSP BSD-3-Clause、ODAS MIT、GTCRN MIT、Integrated_AEC_NR MIT；WebRTC BSD-3-Clause 另审 `PATENTS` 与第三方组件。仓库 LICENSE 不等于完整依赖或权重授权；源代码和专利授予不替代 FTO。 |
| 模型资产 | DFN 固定版 README 明确仓库代码和仓内权重均为 MIT OR Apache-2.0 [5]；OMZ 两个候选的固定版 `model.yml` 均指向 Apache-2.0 并列 checksum [4]，且 OMZ 已进入 maintenance mode，须内部存档资产。实际待分发包按 hash、通知和来源核对，不外推到镜像/第三方权重或训练数据。RNNoise 下载权重、GTCRN、DTLN(-AEC)、Microsoft 等 checkpoint 单列；未核许可的资产不进入产品路径。CPU 回退：WebRTC NS、SpeexDSP、项目自研核；需神经能力可用获准数据自训。 |
| 无声明、copyleft、非商用 | Deep RES、NKF、GFTNN、McNet 的未确认资产不进产品；Cross3D AGPL-3.0 不进默认闭源路线，替代为 SRP+经审查的 VAD/mask。GPL/LGPL 依赖按具体分发/链接规则审查。CC BY-NC 等素材只作获准的独立研究轨；无声明不得当成可商用/可再分发。 |
| 音频/数据继承 | 权重训练源与评测数据分开记；SYN 取组件中最严格许可。为代码、权重、训练/测试数据、依赖分别记录 SPDX/条款 URL、commit/tag/hash、通知和专利风险；未核不进入产品榜。 |
| SOF 量级 | TDFB 已有 C FIR/HiFi 路径，为固定波束（每组件 ≤16 个 FIR、每个 ≤256 taps、系数块 ≤16 KiB、16-bit 系数/Q5.27 累加；最大麦数取平台配置）；每采样量约 M×每路有效 taps，系数与 delay line 都随 M×taps 增长。DAS、传统 NS、MDF/DoA 的 C 核先做 CPU 数值验证，评估定点动态范围、FFT backend、每 period 峰值 cycles、scratch/heap 与固件拓扑；其余未核实既有 PTL 固件实现，神经图不直接下沉。 |

## §8 实施与验收

- **接口与延迟：** `prepare(StreamInfo, Params)` 固定 fs/M/R、预分配 state/scratch；`reset()` 清历史，`process` 不分配，不在音频线程改图。10 ms 为 runner tick（160/480 samples），不是所有算法的帧、hop 或延迟。记录原生帧/步长/前瞻、`latency_samples()` 对齐偏移、首个有效输出与 FIFO/分频群时延；用脉冲/已知偏移校验，不机械地把模型位移与同一段帧延迟重复累加。按 runner 实际可用延迟分 ≤10、≤20、≤40、>40/offline 质量对照，未知不入档。DenseUNet LL 是 ≤40 ms 候选，不是已验收；DF3 论文配置总延迟 40 ms，不得标为 ≤20；延迟数值按 论文/推算/runner 实测 分列，推算值不入档；PoCoNet-like 可流式但不满足该档。尾块补零须记录 valid frames 并对齐输出长度。
- **单测优先，级联后测：** NS 用 DNS 在同 split 对比较干净参考/无参考指标；48 kHz 或多麦用授权的 RealMAN、DiPCo/AMI、SYN（CHiME-3/4 获许可再加），无干净参考不算 SI-SDRi。DoA 用 LOCATA、STARSS23 各自任务、SYN，按条件报 MAE/median/P90、召回和 `ACC@10°/20°`；BF 用有真值位置的 LOCATA/RealMAN/SMARD/SYN 做 oracle，DiPCo/AMI 仅非 oracle，指标由参考和标签决定。
- **AEC 三轨：** AEC Challenge 只验证真实 mono 双讲/设备端条件；SMARD 经授权与清点后只作多麦 far-only 实测补充（不假设有配套近端双讲）；SYN 保存同步 render、分路 echo、near、noise、活动和几何，完成 M=6,R=1 和预留 R=2 的可重复双讲。远端段报 ERLE + 收敛；近端/双讲报 near-end loss 或 SI-SDR（需干净近端）及适用的 AECMOS，有对齐且可严格线性减法的 tap 才报精确双讲残留。M→M 报逐麦及聚合，M→1 分开。
- **冻结和技术风险：** M=6 主榜，4/8/12 用配置和真实几何保真子阵；用公开/授权素材和固定种子分 `syn_smoke_*`/`syn_bench_*`。固定 train/dev/test 来源、说话人/房间隔离、hash、坐标/通道、随机种子和对齐策略；预训练使用同名语料不证明无泄漏，无法确认则标注。AEC 扫 delay、tail、步长/DTD、clip、漂移、双讲、路径变化和静音；`ref_valid=false` 与真实静音分开，断流/不连续行为计入日志。BF 检查对角加载、增益上限与病态矩阵；DoA 检查线阵镜像；NS 比较强抑制下失真。
- **实现顺序：** 先 `syn_smoke` + Python reference 过非整除块长、尾块、断流和逐通道测试；再做 4 项 C++ CPU 基线与 Python/C++ 点对点 parity。输出 WAV 或 DoA 时间序列、运行元数据 `run.json` 和逐帧计时 `perf.csv`，由评测器统一计分。随后跑 AI/Hybrid 和 358H NPU；实物几何、R 与 ALSA/SOF 回放重录在后续 E2E 验收，不能从公开数据推定。

## §9 参考来源

公开来源查阅日期为 2026-12-04 至 2026-12-06；关键上游源码和模型卡于 2026-12-06 复核，候选级来源见随附清单的 `sources`。作者自报的实验数字与赛事官方名次分列，均不是本项目实测。例如 [4] DenseUNet LL：DNS 100 条 synthetic dev SI-SDRi +8.3 dB；PoCoNet-like：DNS 2021 100 条 synthetic dev +8.81 dB；[5] GTCRN：VCTK-DEMAND test PESQ 2.87、STOI 0.940，DNS3 blind OVRL 2.70（不同测试表）；[7] DCASE MIC-GCC dev-test 定位误差 27.0° 是 SELD 指标，不与本项目 MAE 横比；[8] DTLN-AEC 公开结果为 ICASSP 2021 Challenge 第三名，不是 MC-AEC 结果。

| 编号 | 来源 URL |
|---|---|
| [1] | [SpeexDSP 1.2.1 MDF 源码](https://github.com/xiph/speexdsp/blob/SpeexDSP-1.2.1/libspeexdsp/mdf.c) · [Echo API](https://github.com/xiph/speexdsp/blob/SpeexDSP-1.2.1/include/speex/speex_echo.h) · [LICENSE](https://github.com/xiph/speexdsp/blob/SpeexDSP-1.2.1/COPYING) |
| [2] | [WebRTC APM](https://webrtc.googlesource.com/src/+/b8f77ebd4857fd0ac8879672869a573eaab480d9/modules/audio_processing/audio_processing_impl.cc) · [AEC3 通道选择](https://webrtc.googlesource.com/src/+/b8f77ebd4857fd0ac8879672869a573eaab480d9/modules/audio_processing/aec3/echo_canceller3.cc) · [Subtractor](https://webrtc.googlesource.com/src/+/b8f77ebd4857fd0ac8879672869a573eaab480d9/modules/audio_processing/aec3/subtractor.cc) · [PipeWire WebRTC 后端](https://github.com/PipeWire/pipewire/blob/b3afa63ba086926a9626971f56d6205da864dcd1/spa/plugins/aec/aec-webrtc.cpp) |
| [3] | [Kallinger & Kellermann, 2005](https://www.ant.uni-bremen.de/sixcms/media.php/102/4646/ICASSP_2005_kallinger.pdf) · [Konforti 等, 2023](https://israelcohen.com/wp-content/uploads/2023/12/Multichannel_Acoustic_Echo_Cancellation_With_Beamforming_in_Dynamic_Environments.pdf) · [Integrated_AEC_NR 源码](https://github.com/Arnout-Roebben/Integrated_AEC_NR) · [论文](https://arxiv.org/abs/2412.04267) |
| [4] | [DenseUNet LL 模型卡](https://github.com/openvinotoolkit/open_model_zoo/blob/32fec02fc17604536d0b3081b0d36db8d7981725/models/intel/noise-suppression-denseunet-ll-0001/README.md) · [资产清单](https://github.com/openvinotoolkit/open_model_zoo/blob/32fec02fc17604536d0b3081b0d36db8d7981725/models/intel/noise-suppression-denseunet-ll-0001/model.yml) · [PoCoNet-like 模型卡](https://github.com/openvinotoolkit/open_model_zoo/blob/32fec02fc17604536d0b3081b0d36db8d7981725/models/intel/noise-suppression-poconetlike-0001/README.md) · [资产清单](https://github.com/openvinotoolkit/open_model_zoo/blob/32fec02fc17604536d0b3081b0d36db8d7981725/models/intel/noise-suppression-poconetlike-0001/model.yml) |
| [5] | [GTCRN](https://github.com/Xiaobin-Rong/gtcrn) · [DeepFilterNet 许可与使用说明](https://github.com/Rikorose/DeepFilterNet/blob/7b14b895fe7fc42cab72b4a4c1e49c982bd6404b/README.md) · [DeepFilterNet3 论文](https://arxiv.org/abs/2305.08227) · [DF enhance.py DEFAULT_MODEL](https://github.com/Rikorose/DeepFilterNet/blob/7b14b895fe7fc42cab72b4a4c1e49c982bd6404b/DeepFilterNet/df/enhance.py) · [RNNoise](https://github.com/xiph/rnnoise) · [RNNoise 论文](https://arxiv.org/abs/1709.08243) · [DTLN](https://github.com/breizhn/DTLN) · [UL-UNAS ONNX](https://github.com/Xiaobin-Rong/ul-unas/tree/00f7c700da43d38347f30a6ccebd86fcbc798e07/ulunas_onnx) · [H-GTCRN](https://github.com/Max1Wz/H-GTCRN/tree/36dde1b90a0acf97d17826454363d841ed7ad046) |
| [6] | [ESPnet](https://github.com/espnet/espnet) · [Asteroid](https://github.com/asteroid-team/asteroid) · [pb_bss](https://github.com/fgnt/pb_bss) · [nara_wpe](https://github.com/fgnt/nara_wpe) |
| [7] | [pyroomacoustics](https://github.com/LCAV/pyroomacoustics) · [ODAS](https://github.com/introlab/odas) · [DCASE 2023 task](https://dcase.community/challenge2023/task-sound-event-localization-and-detection-evaluated-in-real-spatial-sound-scenes) · STARSS23 [v1.1.0 · Zenodo 7880637](https://doi.org/10.5281/zenodo.7880637) / [v1.2.0 · Zenodo 23735039](https://zenodo.org/records/23735039)（固定与 DCASE 2023 baseline 一致的版本和 split） · [Cross3D](https://github.com/DavidDiazGuerra/Cross3D) · [Cross3D 论文](https://arxiv.org/abs/2006.09006) · [SOF TDFB](https://github.com/thesofproject/sof/tree/main/src/audio/tdfb) · [tdfb.h 上限定义](https://github.com/thesofproject/sof/blob/main/src/audio/tdfb/tdfb.h) · [TDFB 文档](https://thesofproject.github.io/latest/developer_guides/firmware/tdfb.html) |
| [8] | [AEC Challenge 2022 ONNX 与脚本](https://github.com/microsoft/AEC-Challenge/tree/f72bce1fbde4c0de466f26dbf2b8c81538b87877/baseline/icassp2022) · [DTLN-AEC](https://github.com/breizhn/DTLN-aec) · [DTLN-AEC 论文 arXiv 2010.14337](https://arxiv.org/abs/2010.14337) · [2021 官方结果](https://www.microsoft.com/en-us/research/academic-program/acoustic-echo-cancellation-challenge-icassp-2021/results/) · [NKF](https://github.com/fjiang9/NKF-AEC) · [NKF src/nkf.py（BSD-3-Clause 文件头）](https://github.com/fjiang9/NKF-AEC/blob/8ac58fb8fb9ced48579f9aa310745c54f98d7e1f/src/nkf.py) · [Deep RES](https://github.com/AmirIvry-aka-AI/Tunable-Residual-Echo-Suppression) · [GFTNN 论文](https://arxiv.org/abs/2202.06850) |
| [9] | [OpenVINO NPU 插件](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html) · [Intel 358H 规格](https://www.intel.com/content/www/us/en/products/sku/245527/intel-core-ultra-x7-processor-358h-18m-cache-up-to-4-80-ghz/specifications.html) |