# 交叉审核说明（design/ 最终文档 + 两份 HTML 设计）

审核对象：`design/Algorithm_Survey_Report.md`、`design/algorithm_candidates.yaml`（另一 AI 综合版），以及 `PTL358H_Mic_Array_PoC_Research_Report.html`、`PTL358H_Mic_Array_PoC_Code_Architecture.html`。依据：`Algorithm_Survey/Algorithm_Survey_Prompt.md`、两份原始调研和上游源码/论文/模型卡的复核。第二轮后 yaml 已用**严格加载器**（重复键报错）加枚举/数值字段校验通过（58 条、无重复 id/键）；第一轮“PyYAML 解析通过”不构成证明（`safe_load` 会静默接受重复键）。第二轮修订见 §6。

## 1. 复核后确认无误的关键结论

| 项 | 复核结果 |
|---|---|
| SpeexDSP 1.2.1 多通道 reset 缺陷 | 属实：`speex_echo_state_reset()` 只清 N·M 的 W/foreground、N·(M+1) 的 X，未乘 C/K |
| Speex 非空间联合、`last_y`/residual 仅通道 0、DC notch/预加重 | 属实 |
| 内存估算 900 KiB / 225 KiB / 37.5 KiB | 计算正确 |
| WebRTC AEC3 `GetLinearAecOutput()` 为 16 kHz 线性残差，非 echo estimate | 属实 |
| DenseUNet LL：128-sample patch、24 ms 位移、39 对状态、+8.3 dB | 与模型卡一致 |
| PoCoNet-like：2048-sample patch、40 ms 位移、50 对状态、7.22M 参数 | 与模型卡一致 |
| GTCRN：MIT，48.2K 参数/33 MMAC/s，RTF 0.07，VCTK 2.87/0.940，DNS3 OVRL 2.70 | 与 README 一致 |
| DCASE 2023 MIC-GCC 基线 ER 0.62 / F 27.8% / LE 27° / LR 44.3% | 与官方页一致 |
| DeepFilterNet 代码与仓内权重 MIT OR Apache-2.0 | 属实 |
| Cross3D AGPL-3.0 | 属实 |

## 2. 发现并已修正的问题

### 2.1 不符合 Prompt 的优先级（最主要问题）

Prompt §84 要求“每个功能至少 1 传统 + 1 AI + 1 Hybrid 可运行组合，仅 DoA 的 AI/Hybrid 可降为 P1”。原版 BF 与 AEC 的 AI/Hybrid 全为 P1，且 NS Hybrid 标“P0（与 BF 共用）”而 BF 侧同一方法却是 P1，前后矛盾。

| 条目 | 原 | 改 | 理由 |
|---|---|---|---|
| `bf_mask_mvdr_gev` | P1 | **P0 目标** | 与 `ns_mask_mvdr_gev` 同一空间核；**mask 模型与权重许可未锁定，锁定前不可执行** |
| `aec_challenge_baseline_2022`（Microsoft ONNX） | P1 | **P0 单麦离线候选，资产许可确认后执行** | 官方、ONNX 最易接 OpenVINO；“仅内部评测”不解决许可 |
| `aec_linear_dfn_postfilter`（MC-AEC→BF→DF3） | P1 | **P0（W7 组装对照）** | 组件可运行且许可清楚；不计入 M→M 验收；**不填补 echo-aware RES 缺口** |
| `bf_fasnet_tac` | P1 | **保持 P1（显式偏离），不排 W4 训练** | 无面向 4–12 麦笔记本几何的公开因果 checkpoint |

### 2.2 事实/引用错误

| 位置 | 问题 | 修正 |
|---|---|---|
| yaml `aec_dtln_aec` sources | 引用 arXiv 2005.07551（那是 DTLN **NS** 论文） | 改为 **arXiv 2010.14337**（DTLN-aec, ICASSP 2021）；补三档模型 1.8M/3.9M/10.4M 参数 |
| yaml `doa_starss23` sources | DCASE URL 写成 `...real-spatial-soundscapes`（错误） | 改为 `...real-spatial-sound-scenes`；同时保留 Zenodo 7880637（v1.1.0）与 23735039（v1.2.0），要求固定与 DCASE 2023 baseline 一致的版本和 split（第一轮“23735039 不是 STARSS23”的结论错误，见 §6） |
| yaml `bf_sof_tdfb` | 描述为 “fixed/adaptive TDFB” | TDFB **不是自适应**：固定 filter-and-sum FIR，方向切换=切换预计算系数组；每组件 ≤16 个 FIR、每个 ≤256 taps、系数块 ≤16 KiB、16-bit 系数/Q5.27；最大麦数 = `CONFIG_PLATFORM_MAX_CHANNELS`；“M=12 双波束需 24 FIR”仅在每波束用 M 个独立 FIR 时成立 |
| yaml `doa_cross3d` | pretrained: UNVERIFIED | Release v1.0 有预训练模型 → `true`（仅论文阵列）；补论文 arXiv 2006.09006 |
| yaml `ns_mcnet` | 许可 UNVERIFIED | 仓库**无 LICENSE**（默认保留所有权利），仅有 offline checkpoint |
| yaml `aec_gftnn_challenge_hybrid` | 许可/预训练 UNVERIFIED | 仓库仅 demo 与 echo_aware.py，无 LICENSE、无推理代码和权重 → `pretrained: false` |
| Research Report §5.6 | DCASE SELD baseline 许可“以仓库为准” | 仓库为 **MIT** |
| `ns_mvdr_mwf`、`ns_mask_mvdr_gev` 的 `module` | 仅 `NoiseSuppressor` | 实际跨 `Beamformer + NoiseSuppressor`（M→1 后再单路） |

### 2.3 补齐的 UNVERIFIED 字段（有出处）

| 条目 | 补充 |
|---|---|
| DF3 | 论文配置：20 ms 窗 / 10 ms hop / 2 帧 look-ahead → 总延迟 40 ms（`le40` 仅对应论文配置，runner 档位待测；只有实际额外等待才会超档）；RTF 0.19（i5-8250U 单线程）；DNS4 训练；固定版 README/help 写 DF2 但 `enhance.py` `DEFAULT_MODEL="DeepFilterNet3"`，须显式指定并记录权重；local-SNR 门控使逐帧算量可变（arXiv 2305.08227） |
| RNNoise | 20 ms Vorbis 窗、50% 重叠 → 推得约 10 ms（推算值，`latency_class` 保持 UNVERIFIED）；87,503 权重、约 40 MFLOPS；发布模型仅用公开数据训练（arXiv 1709.08243） |
| DTLN / DTLN-AEC | 32 ms 为作者报告/分帧推算，`latency_class` 保持 UNVERIFIED |
| PoCoNet-like | `algo_latency_ms: 40`（输出位移），可用延迟仍受 128 ms patch 限制，保持 `gt40` |
| NKF | 5.3K 参数、RTF 0.09、需外部时延补偿；仅用 AEC Challenge 小子集训练；`src/nkf.py` 文件头 BSD-3-Clause（不覆盖 `utils.py` 与 `.pt` 权重）；STFT 1024/256（16 kHz 下 64/16 ms） |
| pyroomacoustics / pb_bss 引用 pin | 统一为其他条目已用的 `91ec5c8…` / `ef4611c…` |

### 2.4 两份文档均未提及的新增风险

1. **Open Model Zoo 已进入 maintenance mode（作为模型源）**：DenseUNet LL 是 NPU 首测对象，须内部镜像 IR+checksum、固定 OpenVINO 版本验证加载；GTCRN 作同档 16 kHz 替代。已写入 yaml、报告 §6/§7、Research Report §5.6/§7.3/§13、Code Architecture §7。
2. **Speex 自适应控制统计跨麦共享**：内部 screwed-up 复位与 sanity 失败处理作用于整个 state（后者可使全部 C 路输出置零）。逐麦故障注入用于**验证实际触发条件与副作用**，不预设任一单麦削波必然触发。已写入报告 §5、Research Report §5.4 警示、Code Architecture §5.1（计数写 `run.json`）。
3. **SOF `tdfb_direction.c`** 本身是固件内置 DoA（能量 VAD + 成对互相关 + 方位搜索），可作 P2 DSP 形态参考，已写入报告 §2。
4. GTCRN 有第三方 sherpa-onnx C++ 路径与社区 PipeWire/LADSPA 插件，可作交叉验证，不视为上游维护。

## 3. 两份 HTML 设计的更新

| 文件 | 位置 | 变更 |
|---|---|---|
| Research Report | §5.1 AI 单通道 | DF3 40 ms（论文配置，runner 待测）、RNNoise 约 10 ms（推算）；Hybrid 行注明 mask 未锁定 |
| | §5.3 AI/Hybrid | mask-MVDR → P0 目标（未锁定前不可执行）；FaSNet-TAC P1、不排 W4；TDFB 上限按源码修正 |
| | §5.4 AI / Hybrid | Microsoft ONNX P0 单麦离线候选、许可确认后执行；MC-AEC→BF→DF3 P0（W7 组装，不填 RES 缺口）；NKF 许可范围；Speex 警示改为验证触发条件 |
| | §5.6 | DCASE → MIT；OMZ maintenance mode |
| | §6.4 | 延迟分列记录（窗长/hop/look-ahead/runner 缓冲/来源），不简单相加 |
| | §7.3、§13 | OMZ 风险与应对 |
| | §11 W4 / W7 | W4 只接单体候选并标执行前置；MC-AEC→BF→DF3 移到 W7，与 §5.5“单独评测后再组装”一致 |
| | §14 | DCASE 2023 / STARSS23 DOI / seld-dcase2023（已有 v1.2.0 链接保留） |
| Code Architecture | 目录树与 `make_aec` | 新增 `ms_aec_onnx`（AEC AI P0） |
| | §5.1 | Speex 共享控制：计数写 `run.json`、逐麦故障注入验证触发条件 |
| | §7 | OMZ IR 内部存档；DF3 `latency_samples()` 含 look-ahead、显式指定并记录权重（README 与 DEFAULT_MODEL 不一致） |
| | §12 W4 / W7–W8 | 与 Research Report 对齐；MC-AEC→BF→DF3 放 W7；FaSNet 不在 W4 训练 |
| | §14 TDFB | 固定波束 + 预计算系数切换；上限按 `tdfb.h` 修正；Octave/MATLAB 脚本 |

总体架构（`Module`/`Aec`/`Beamformer`/`OvModel` 接口、单测优先再组装、M→M 验收、R 参数化、≤10/20/40 延迟档）经复核**无需调整**，与调研结论一致。

## 4. 仍为 UNVERIFIED / 需人工跟进

- NKF `src/utils.py` 与 `nkf_epoch70.pt` 的许可（`nkf.py` 文件头 BSD-3-Clause 不覆盖它们）。
- mask-MVDR/GEV 的 mask 模型选择与权重许可（P0 执行前置）。
- Microsoft ICASSP 2022 ONNX 资产、DTLN-AEC TFLite 权重的单独许可（前者是 P0 执行前置）。
- RNNoise 10 ms、DTLN/DTLN-AEC 32 ms 为推算/作者值，DF3 40 ms 为论文配置值；均须 runner 脉冲/对齐测试后定档。
- STARSS23 两个 Zenodo 记录的版本号（本次 Zenodo API 返回 504，未独立确认）及 DCASE 2023 baseline 实际使用的版本。
- GTCRN / UL-UNAS 的 16 ms hop 完整延迟与档位。
- 所有 NPU 可行性均为 `unknown`，无 358H 实测。
- UL-UNAS DOI `10.1109/TASLPRO.2026.3661271` 未单独核对。

## 5. 与另一 AI 的分歧点（供决策）

1. **FaSNet-TAC 是否必须升 P0**：双方已一致——保持 P1，显式记录偏离，不把训练加入 W4。
2. **MC-AEC→BF→DF3 算不算 AEC Hybrid**：双方一致——可作 W7 组装对照，不填补 echo-aware RES 缺口；AEC 的 echo-aware Hybrid 仍为开放项。
3. **Microsoft ONNX 升 P0**：双方一致——“P0 单麦离线候选，资产许可确认后执行”。

## 6. 第二轮：对另一 AI 审核意见的回应

| # | 意见 | 结论 | 证据 / 处理 |
|---|---|---|---|
| 1 | yaml DF3 `published_accuracy` 重复键 | **接受，已修** | 删除重复键；改用重复键即报错的 SafeLoader 子类 + priority/verified/latency_class 枚举 + `frame_ms/lookahead_ms/algo_latency_ms` 数值校验；顺带发现并修正 `ns_mvdr_mwf.algo_latency_ms` 为字符串的 schema 违规 |
| 2a | mask-MVDR P0 无锁定 mask/权重 | **接受** | yaml/报告/HTML 均改为“P0 目标，锁定前不可执行”；报告 §0 新增 P0 状态分离表（目标/可运行前置/许可/实时档） |
| 2b | Microsoft ONNX“仅评测”不解决许可 | **接受** | 统一为“P0 单麦离线候选，资产许可确认后执行” |
| 2c | W4 与 §5.5 组装顺序矛盾；不能填 RES 缺口 | **接受** | MC-AEC→BF→DF3 移到 W7（两份 HTML 同步），W4 只确认组件单独可运行；各处注明不填 echo-aware RES 缺口 |
| 2d | FaSNet-TAC 留 P1、W4 不加训练 | **同意** | 已写入 W4 与 §5.3 |
| 3a | DF3 “任何 FIFO/SRC 都超档”过宽 | **接受** | 改为“`le40` 仅对应论文配置，只有实际额外等待才超档，runner 档位待测” |
| 3b | RNNoise / DTLN-AEC 用推算值定档 | **接受** | `latency_class` 恢复 UNVERIFIED，保留数值与来源；同理把 DTLN 的 le40 也恢复 UNVERIFIED |
| 3c | “帧长 + look-ahead + 缓冲”可能重复计 | **接受** | Research Report §6.4 改为分列记录并标来源，以 runner 实测首个输出为准 |
| 4a | Zenodo 7880637 / 23735039 是同一数据集不同版本 | **接受（未独立确认）** | 第一轮“23735039 不是 STARSS23”有误，已恢复并标 v1.1.0/v1.2.0；Research Report §14 原已标 v1.2.0，与此一致。Zenodo 记录页/API 本次均不可达（504），版本号采用对方结论 |
| 4b | NKF nkf.py 文件头 BSD-3-Clause | **接受，已核** | 固定版 `8ac58fb` `src/nkf.py` 头部为 THL A29 / Tencent BSD-3-Clause（commit f474557）；它 `from utils import gcc_phat` 并加载 `./nkf_epoch70.pt`，二者另记 UNVERIFIED |
| 5a | DF “CLI 默认 DF2” | **接受，已核** | 固定版 `df/enhance.py`：`DEFAULT_MODEL = "DeepFilterNet3"`；`init_df` docstring 与 argparse help 仍写 DF2，文档与代码不一致；结论保留“显式指定并记录权重” |
| 5b | TDFB 上限表述 | **接受，已核** | `src/audio/tdfb/tdfb.h`：`FIR_MAX_COUNT 16`、`FIR_MAX_LENGTH 256`、`MAX_SIZE 16384` bytes、`MAX_MICROPHONES = CONFIG_PLATFORM_MAX_CHANNELS`；“24 FIR”限定为每波束 M 个独立 FIR |
| 保留 | DTLN-AEC arXiv、DCASE MIT、OMZ maintenance、Speex 逐麦故障注入 | **保留** | Speex 措辞改为“验证触发条件与副作用，不预设单麦削波必然触发” |

另：第一轮 §3 曾列出 Code Architecture §5.1/§7/§12/§14 的改动；第二轮逐项复查并按上表重写，现与文件内容一致。本轮无保留分歧。
