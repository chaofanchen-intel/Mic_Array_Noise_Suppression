# W1 数据审查与授权状态

- 日期：2026-12-08
- 范围：依据 `design/PTL358H_Mic_Array_PoC_Design_Review_v1.md` §2.1–2.3、§4.6，以及 `design/PTL358H_Mic_Array_PoC_Research_Report.html` §4、§11 的 W1 exit criteria。
- 状态：**W1 核心公开数据下载完成**。Zenodo 主队列 49 项、扩展评测队列 23 项、MYRiAD economy 1 项及 RealMAN test-only 镜像队列 68 项均报告 `failed=0` 并完成校验。CHiME-6 官方页面确认 Hugging Face 发布可公开下载并声明 CC BY 4.0；新增队列只取 dev/eval 音频，排除 train 音频包，6 项已全部完成（`complete=6 failed=0`），六项 SHA-256 与固定 HF commit 的预期值一致，dev/eval gzip 完整性检查通过。共享转写/floorplan 包含按 split 分目录的 train 元数据，但仅保留供审计，不用于本次评测。MIRD 仍受 TLS 代理证书限制；SPEAR Eval、ConferencingSpeech、CHiME-3/4、REVERB/WSJ0 等仍需申请或权限。

## 结论与边界

1. `data/raw/librispeech` 中已有完整 `test-clean`，归档 SHA-256 与本地 sidecar 一致；抽查 FLAC 为 16 kHz、16-bit、mono。
2. STARSS23 已更新至 v1.2.0（2026-10-28）；README、dev/eval metadata、文件名映射和 LICENSE 已通过官方 MD5。MIC eval ZIP 已完成（1,619,951,989 B）；MIC dev ZIP 已于 2026-12-05 完成（3,370,049,004 B，官方 MD5 通过）。
3. 用户明确授权：公开可访问的非商用、许可未声明或许可冲突子集可先下载并单独标注，之后由用户核验。该授权仅允许本次获取，不改变上游许可，也不代表可商用、再分发或用于产品化。
4. VCTK 0.92 的 DataShare 文本写 CC BY 4.0，Microsoft DNS Challenge 对同一语料写 ODC-By 1.0；完整语料 ZIP 已下载，许可冲突仍未解决。DEMAND 的 Zenodo metadata 写 CC BY 4.0、记录描述及 DNS 清单写 CC BY-SA 3.0；35 个队列文件已完成，许可冲突仍未解决。
5. 已完成：EasyCom test sessions 10/11 音频-only（214 个 LFS 对象，4,613,855,300 B）、AEC Challenge test/blind-test（12,384 个对象，19,375,114,760 B）、AMI ES2008a 选定音频（20 WAV + manifest/license）、WHAM 48 kHz test-noise（160 WAV）、EARS blind testset、TAU-NIGENS MIC eval、FSD50K eval（10,231 clips）、TAU-SNoise、TAU-SRIR、ACE、MYRiAD economy、SMARD 24 个文件、DNS dev-test、MUSAN、dEchorate 和 LibriSpeech。EasyCom/EARS/TAU-NIGENS/FSD50K 部分音频、TAU-SNoise/SRIR 与 MYRiAD 有非商用或逐文件许可限制；SMARD 许可未声明；DNS 子集许可来自多个上游。
6. Zenodo 主队列、原 follow-up、扩展评测、MYRiAD 及 RealMAN HF 镜像 test-only 队列均已退出并报告成功。2026-12-08 新增 CHiME-6 evaluation-only 队列，6 项均报告完成（`complete=6 failed=0`）且通过 SHA-256 校验；当前无活动下载 worker，`data/raw/chime6/` 无 `.partial`。2026-12-07 清理时 `data/` 下没有残片。队列清单与逐文件状态见 `data/downloads/*.json`、`data/downloads/*.status.jsonl`。
7. 旧的 DiPCo/LOCATA `.overlap-unsafe.partial` 文件曾因重复 writer 隔离；对应正常归档校验完成后，2026-12-07 已删除这些隔离残片。无效 STARSS Range 样本也已删除。
8. RealMAN 官方 GitHub README 确认 test（39.3 GiB）与 test_raw（91.6 GiB）均为 CC BY 4.0 测试划分。HF 镜像队列只下载 `test/`、`test_raw/` 和必要场景元数据，共 68 个文件、140,560,771,272 B；64 个音频归档按 LFS SHA-256 校验，全部完成；不取 train/val。旧 MyAirBridge `test.rar.partial`（1,090,621,440 B）因链接失效已删除；HF 镜像文件单独保存，不与旧 partial 混合。
9. 本表是工程审查，不是法务意见。`commercial_candidate` 仅代表所选数据的公开许可文本初步看似允许商业再利用，仍须遵守署名/分享条件并由法务确认。`non_commercial`、`unknown`、`conflict` 子集按用户授权仅用于内部研究/评测，不进入产品化或商业验收结论，直至权利范围另行确认。

## 续作快照（2026-12-08）

本节为当前下载状态的权威快照；下方原始 W1 矩阵和队列表保留了较早的审查记录，尚未逐行重写时以本节及 `data/downloads/*.status.jsonl` 为准。

| 范围 | 当前状态 |
|---|---|
| Zenodo 主队列 | 49/49 项已完成或已验证存在，包括 DiPCo、LOCATA dev/eval、STARSS MIC dev/eval、CHiME-3 背景噪声 6 卷、dEchorate 3 项及 DEMAND 35 个 ZIP；按清单大小及 MD5/SHA-256 校验。 |
| 已完成测试/评测集 | AEC Challenge test/blind-test：12,384 个对象、19,375,114,760 B；EasyCom sessions 10/11：214 个 LFS 对象；WHAM high-res 48 kHz test-noise：160 个 WAV；AMI ES2008a：20 个 WAV + manifest/license；EARS blind testset；TAU-NIGENS MIC eval。全部音频-only，不含视频或训练集。 |
| Follow-up | 28 项已完成，包括 SMARD 24 个文件、DNS dev-test、AMI annotations、VCTK 与 MUSAN 完整归档。MIRD 9 个官方 ZIP 因 curl 60/TLS 证书链失败，未获得数据。VCTK/MUSAN 是完整语料归档、不是官方 test split；仅作为可选评测素材，不用于训练。 |
| 新增扩展队列 | `data/downloads/w1-evaluation-extensions.json`：23 项、54,179,124,169 B，全部完成；含 FSD50K eval、TAU-SNoise/SRIR 与 ACE 评测素材。各文件官方 MD5 校验通过，runner 摘要 `complete=23 failed=0`；当前无活动 worker。 |
| MYRiAD economy | `data/downloads/w1-evaluation-source-additions.json`：官方 economy 版 201,729,915 B 已完成；MD5 `643ed3bec3e14a59494bb7d09301e29a` 通过，`unzip -t` 无错误。许可 CC BY-NC-SA 4.0；仅 source signals/RIRs，没有独立 test split，作为测试时素材、不用于训练。 |
| RealMAN HF test-only 队列 | `data/downloads/realman-hf-test-only.json`：test + test_raw + 两份场景元数据，共 68 项、140,560,771,272 B，CC BY 4.0；68 项全部完成，runner 摘要 `complete=68 failed=0`。所有文件均计算 SHA-256，64 个音频归档与原始 LFS SHA-256 一致。只含 test/test_raw，不含 train/val；当前无活动 worker。 |
| CHiME-6 HF evaluation-only 队列 | 官方 CHiME 页面指向 Hugging Face 并声明 CC BY 4.0。`data/downloads/chime6-evaluation-only.json` 固定到 HF commit `efe5ac217c6d630ecd9cb94786baa8cd355cce4b`，仅取 16 kHz dev（11,252,817,655 B）、eval（12,519,388,151 B）音频，以及共享转写/floorplan、README/LICENSE；不取 97 GB 的 train 音频归档。共享辅助包也含按 split 分目录的 train 元数据，本次只使用 dev/eval 条目。6 项全部完成（`complete=6 failed=0`）；SHA-256 与固定 commit 的预期值一致，dev/eval gzip 完整性检查通过。dev 用于调试/调参，eval 保留作最终评测。 |
| RealMAN 目录映射 | 六个 `data/raw/realman-test-*` 目录共同组成 test-only 数据：`dp-speech`（direct-path 参考）、`ma-noisy-speech`（阵列混合语音）、`labels`（移动/静态声源位置）、`metadata`（scene/speaker）、`raw-ma-noise` 和 `raw-ma-speech`（test_raw 原始噪声/语音）。六组均是唯一测试资产，不是重复副本；旧 `data/raw/realman/` 仅为失效链接目录，已移除。 |
| 清理状态（2026-12-07） | 删除 5 个无效/失败残片：DiPCo/LOCATA 3 个 overlap-unsafe 文件、RealMAN 旧 MyAirBridge partial、STARSS 无效 Range sample；共回收 6,888,218,624 B（约 6.42 GiB）。移除变空的 RealMAN 与 STARSS sample 目录；全 `data/` 不再有 `.partial`。完整数据、下载清单和状态日志均保留。 |
| SPEAR Challenge | 官方 Evaluation split 需邮件申请（spear.challenge@gmail.com）；公开 Train/Dev 不在本次仅测试集范围，未下载。EasyCom 原始 test sessions 已另行下载。 |
| ConferencingSpeech 2021 | 官方 GitHub 仓库只有脚本和 source-file lists，没有 challenge Eval 音频；未找到可用直接下载，需向组织方申请访问和授权。 |
| 排除的候选 | BUT ReverbDB 命中的公开 Zenodo 小包已抽查并通过 MD5，但只含 RTTM 标注、不含音频。LDC 语料仍需机构权限/协议。 |
| FSD50K 权利风险 | 仅取官方 eval split（10,231 clips，27.9 小时）。eval 音频中 4,914 个 CC0、3,489 个 CC BY、1,425 个 CC BY-NC、403 个 CC Sampling+；须保留 `eval_clips_info_FSD50K.json` 做逐文件署名/限制核验，整体许可声明不替代单个音频许可。 |
| TAU-SNoise / TAU-SRIR | Zenodo `other-nc`，按用户授权作为非商用测试时噪声/RIR 素材；数据本身没有官方 test split，不用于训练。本次下载各分卷及 README/LICENSE，不代表可商用或再分发。 |
| ACE Corpus | Zenodo CC BY 4.0；下载各麦克风配置的 RIR/noise、ground-truth 数据、说明及 anechoic speech 包。Speech 包含 Dev/Eval，实际评测只使用官方 Eval utterances。 |
| 仍不可得 | MIRD 9 个官方 ZIP 因 curl 60/TLS 证书链失败；CMU LibriCSS 官方端点也有 TLS 错误，当前没有可信代理 CA，不绕过校验。Zenodo 上的 LibriCSS 分离输出不等同于原始 7 麦录音。RealMAN test/test_raw 已从 HF 镜像完成下载；旧 MyAirBridge partial、DiPCo/LOCATA overlap-unsafe 文件和 STARSS 无效 sample 均已删除。全 `data/` 当前没有 `.partial`。 |

官方记录：[FSD50K](https://zenodo.org/records/4060432)、[TAU-SRIR/SNoise](https://zenodo.org/records/6408611)、[ACE Corpus](https://zenodo.org/records/6257551)、[MYRiAD](https://zenodo.org/records/7389996)、[SPEAR Challenge downloads](https://imperialcollegelondon.github.io/spear-challenge/downloads)、[ConferencingSpeech 2021](https://github.com/ConferencingSpeech/ConferencingSpeech2021)。

## 兼容与授权矩阵

| 数据集 / 版本 | 项目用途与关键兼容性 | 许可状态 | 获取与 W1 状态 |
|---|---|---|---|
| LibriSpeech test-clean / SLR12 | SYN 轨 16 kHz 近端/远端干净语音；本地已有 2,620 个 FLAC | CC BY 4.0；commercial candidate | 已有完整归档及解包内容；SHA-256 已验证，见下节 |
| VCTK 0.92 | SYN 轨原生 48 kHz 干净语音 | DataShare 原始记录写 CC BY 4.0；DNS 汇编清单写 ODC-By 1.0，**冲突待确认**；用户授权下载 | README/license 已下载并计算 SHA-256；官方语音 ZIP 正在 follow-up 队列续传，partial 约 30 MB；仅作非商用评测，许可冲突待核 |
| RealMAN | 48 kHz、32 通道；多通道 NS/BF/DoA 主榜；包含直达声目标与位置真值 | 官方 README 声明 CC BY 4.0；仍需遵守署名条件 | HF 原站 TLS 失败，但 `hf-mirror.com` 现可访问；68 个 test/test_raw/必要元数据文件通过独立队列下载，按原始 LFS SHA-256 校验。旧 MyAirBridge `test.rar.partial`（1,090,621,440 B）保留但不与镜像分文件合并 |
| DiPCo v1 | 16 kHz；多台 7 麦阵列、close-talk、转写；真实 NS/BF 对照 | CDLA-Permissive 1.0；候选许可 | Zenodo 13,415,522,146 B；论文附件 MD5 已验证。主队列正在下载；旧 `DipCo.tgz.overlap-unsafe.partial` 隔离，不与当前下载合并 |
| AMI Meeting Corpus | 16 kHz；8 麦圆阵；阵列音频、耳麦/转写；4/8 麦扩展 | 官方 chooser manifest 声明公开信号、转写和部分标注 CC BY 4.0 | `ami_public_manual_1.6.2.zip` 已完成；官方 chooser 已选 ES2008a、Array 与 Individual lapels，仅音频。20 WAV、manifest、license text 单独排队；首个 WAV 正在续传，未下视频 |
| CHiME-3/4（LDC2017S24） | 16 kHz 原生 6 麦；Sim 子集可用 clean/噪声分量；Real 用 close-talk/转写 | LDC User Agreement；非公开直下，具体企业用途受协议约束 | 需核实公司 LDC 会员/内部数据仓权限；本环境没有凭据或内部授权证明，未下载 |
| CHiME-3 48 kHz 原始录音 | 原生 48 kHz 多通道 | 需向 CHiME 组织方申请 | 需授权联系人/用途说明；未提交申请。RealMAN 是替代真实主榜，不阻塞 48 kHz 方案 |
| CHiME-3 背景噪声（Zenodo 23571516） | 16 kHz、6 麦真实噪声；SYN 轨噪声来源，不含语音/标签 | CC BY 4.0；候选许可 | 约 5.8 GB；已加入 Zenodo 主队列，等待该队列逐项下载 |
| DNS Challenge 5 dev-test | 官方 dev-test 噪声/语音测试包；不含训练归档 | 多个上游来源许可；代码 MIT 不等于音频数据许可 | 官方 `V5_dev_testset.zip` 已下载完成，3,236,752,796 B；SHA-256 已记录。组件许可仍需逐来源确认 |
| LOCATA v1 | 原生 48 kHz；12/15/32 通道阵列、位置姿态真值；DoA 主榜 | ODC-By 1.0；候选许可 | Zenodo dev 6.2 GB、eval 13.0 GB；主队列正在下载。旧 `dev/eval.zip.overlap-unsafe.partial` 隔离，不复用 |
| STARSS23 v1.2.0 | 原生 24 kHz、4 通道 MIC/FOA；DoA/SELD 外部验证；有 dev 与 eval 标签 | 仓库/版本 LICENSE 为 MIT；候选许可 | README、dev/eval metadata、文件名映射和 LICENSE 均通过官方 MD5；MIC dev/eval 音频在 Zenodo 主队列中，不下视频。旧 Range 样本 partial 无效 |
| Microsoft AEC Challenge（2021–2023） | 官方 test/blind-test splits；排除 synthetic 训练目录；AEC 评测 | README 指向原始上游条款；仓库 MIT 仅适用于代码；文件级权利不统一 | 官方 LFS pointers 已筛选 test/blind-test 音频，按对象 SHA-256 下载；test-only worker 仍运行。约 13.85 GB 目标，不取 40,000 个训练 WAV |
| SMARD | 48 kHz/24-bit；选定双 UCA 配置的原始录音及估计 IR；AEC/阵列几何诊断 | **官网未声明许可**，`unknown`；用户授权公开数据下载 | 选定 12 个配置、24 个文件已完成，约 4.0 GB；SHA-256 见 follow-up 状态日志。不可据此推断商业权利 |
| dEchorate v2.0 HDF5 | 48 kHz、多通道实测 RIR；SYN 轨 RIR 来源 | CC BY 4.0；候选许可 | 项目选定文件已加入 Zenodo 主队列；尚未完成 |
| DEMAND v1.0 | 16/48 kHz、16 麦真实噪声；SYN 轨噪声来源 | Zenodo metadata CC BY 4.0；描述及 DNS 清单 CC BY-SA 3.0，**冲突**；用户授权下载 | 目标文件已进入 Zenodo 主队列；保留两种声明，许可澄清前仅作为非商用研究素材 |
| MIRD | 48 kHz 实测多通道 RIR；BF 几何诊断 | **未见数据许可声明**，`unknown`；用户授权公开数据下载 | 官方 RWTH ZIP 已加入 follow-up；当前下载尝试中，主机/代理曾超时，暂无完整归档 |
| LibriCSS | 16 kHz、7 麦；回放会议/分离对照 | **数据许可未声明**，`unknown` | 官网/相关入口待核；W1 合规确认前不下载 |
| CHiME-6 | 16 kHz；6 台 Kinect、每台 4 麦，另有佩戴式双耳近讲麦；20 场会议含 16 train、2 dev、2 eval | 官方发布页及 HF 数据卡声明 CC BY 4.0；商业使用候选，保留署名并由法务确认 | 官方 HF 固定版本；只下载 dev/eval 音频，不取 train 音频。共享转写/floorplan 包含 train 元数据，仅使用 dev/eval 条目；下载及 SHA-256/gzip 校验已完成 |
| REVERB / WSJ0 | REVERB 8 麦混响；WSJ0 为语音源 | LDC User Agreement；非公开直下，具体企业用途受协议约束 | 需核实公司 LDC 会员/内部数据仓权限；本环境没有凭据或内部授权证明，未下载 |
| EasyCom | 48 kHz、6 通道（眼镜 4 麦 + 入耳 2 麦），内部研究对照 | CC BY-NC 4.0；`non_commercial` | test sessions 10/11 音频-only 已完成，214 个 LFS 对象、约 4.3 GB；不含视频。仅内部研究，不作商业验收 |
| SPEAR | 48 kHz、6 通道设备音频/ATF，对照 | 设计审核标“推测与 EasyCom 相同”；**未独立核实**，`unknown` | 未下载；先向官方条款/维护者确认 |
| EARS blind noisy-speech testset | 官方盲测 noisy-speech 音频；语音增强评测 | CC BY-NC 4.0；`non_commercial` | 官方 GitHub release `blind_testset.zip` 已排队，下载 partial 正在增长；不下载其余 EARS 全集 |
| FSD50K | 可选环境声/噪声 | 文件级许可混合；需逐文件筛选 CC BY-NC 项 | 未做文件许可过滤，不下载整集 |
| TAU-NIGENS Spatial Sound Events 2020 MIC eval | 24 kHz、4 通道 MIC；200 个 1 分钟 evaluation scenes；空间声事件/DoA 辅助评测 | Zenodo 记录声明 CC BY-NC 4.0；其事件源 NIGENS 的再利用范围仍需注意 | 仅 `mic_eval.zip`（1,704,677,260 B）和 record README 已排队；归档 MD5 为 `bca79b5f71b46e4cb191c54a611348a4`，完成后校验 |
| WHAM!、MYRiAD、TAU-SRIR/SNoise、ACE、BUT ReverbDB | 候选噪声、RIR 或分离评测素材 | 具体数据产品/版本和数据许可尚未可靠确认 | 未找到可核实的官方音频测试子集入口；未猜测 URL、未排队。不得与已确认的 TAU-NIGENS 混为一项 |
| ConferencingSpeech 2021 | 可选会议/语音数据 | 设计审核记录为**未声明**，`unknown` | 合规确认前不下载 |
| MUSAN / SLR17 | SYN 轨备用 speech/music/noise；11 GB | CC BY 4.0；候选许可 | 官方 OpenSLR 包已加入 follow-up；下载 partial 正在增长，完成后须按官方内容校验 |

## 本地文件与完整性（初始快照，2026-12-04）

本表用于保留 W1 初始下载阶段的审计轨迹；其中列出的旧 `.partial` 和队列进度已于 2026-12-07 清理/完成，不代表当前文件状态。当前目录和队列状态以“续作快照（2026-12-08）”及 `data/downloads/*.status.jsonl` 为准。

| 路径 | 状态 / 校验 |
|---|---|
| `data/raw/librispeech/test-clean.tar.gz` | 完整，346,663,984 B；SHA-256 `39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23`，与 `.sha256` 一致；2,620 个 FLAC，抽查 16 kHz/16-bit/mono |
| `data/raw/dipco/van_segbroeck20_interspeech.pdf` | 完整；Zenodo MD5 `d351047d6e4a0a5e44468a103fbaf359` 通过 |
| `data/raw/dipco/DipCo.tgz.overlap-unsafe.partial`; `data/raw/locata/{dev,eval}.zip.overlap-unsafe.partial` | **隔离，不可解包、校验或续传**；曾有重复 writer。2026-12-04 16:50 UTC 时约 2.72 GB、8.96 MB、3.06 GB；旧进程已停止，文件保留 |
| `data/raw/dipco/DipCo.tgz.partial`; `data/raw/locata/{dev,eval}.zip.partial` | 干净的新下载目标；2026-12-04 16:50 UTC 时约 3.5 MB、3.8 MB、3.8 MB，正由 Zenodo 主队列从零续传。完整后按 Zenodo size/MD5 校验 |
| `data/raw/starss23/README.md`, `LICENSE`, `metadata_dev.zip`, `metadata_eval.zip`, `metadata_eval_map_to_original_filenames.txt` | v1.2.0 metadata 文件均通过 Zenodo 官方 MD5；分别按官方记录固定 |
| `data/raw/starss23/sample/mic_dev_sample.wav.partial` | **无效 partial**，786,432 B；Range 取 ZIP 成员时服务端 HTTP 500，不可当作 WAV |
| `data/raw/ami/ami_public_manual_1.6.2.zip` | 完整，22,887,865 B；官方公开 annotations/transcriptions 包，CC BY 4.0 |
| `data/raw/ami/ES2008a.Lapel-0.wav.partial` | 官方 chooser 的首个 WAV 正在下载；AMI 单 worker 队列会依次取完 20 个 WAV、manifest 和 CC BY 4.0 文本 |
| `data/raw/vctk/README.txt`, `license_text.txt` | 已下载；SHA-256 分别为 `ba814954324641403096c224e20061f80819d50dcde6b98dd253dc8c21395d44`、`b34e17103bfb246f2549fc82a279e6ba28834e0cb42f76a92efc14b72e3a3723` |
| `data/raw/dns-challenge/V5_dev_testset.zip` | 完整，3,236,752,796 B；SHA-256 `b61621eb4ff44f4621fcfa1d0a4b04567ee260c708d96f750d942368033de458`；只取 dev-test，不取 550 GB 训练集 |
| `data/raw/easycom/audio-only/` | EasyCom test sessions 10/11 完整，约 4.3 GB；214 个 LFS 对象完成；阵列 WAV 抽查为 48 kHz、6 声道、32-bit PCM；无视频 |
| `data/raw/smard/` | 已完成 12 个双 UCA 配置的 raw/estimated-IR 文件，共 24 个，约 4.0 GB；逐文件 SHA-256 见 `data/downloads/w1-audio-followup.status.jsonl` |
| `data/raw/ears/blind_testset.zip` | 官方 EARS blind noisy-speech testset 完整，1,383,415,492 B；CC BY-NC 4.0；SHA-256 见 `data/downloads/w1-evaluation-extra.status.jsonl` |
| `data/raw/tau-nigens-2020/mic_eval.zip.partial` | MIC evaluation archive 正在下载；预期 1,704,677,260 B、Zenodo MD5 `bca79b5f71b46e4cb191c54a611348a4`；CC BY-NC 4.0 |
| `data/raw/vctk/VCTK-Corpus-0.92.zip.partial`; `data/raw/musan/musan.tar.gz.partial`; `data/raw/mird/*.zip.partial` | 分别是 VCTK 许可冲突语料、MUSAN 和未声明许可的 MIRD；依用户授权公开下载，未完整前不可读作数据集 |
| `data/raw/realman/test.rar.partial` | 1,090,621,440 B；MyAirBridge 临时分享 ID 已失效，不完整且不可解包；需新的可访问分享链接/ID |
| `data/raw/aec-challenge/audio-only/` | 官方 test/blind-test LFS 子集；截至 2026-12-04 16:48 UTC，9,338 个对象完成 SHA-256 校验；test-only worker 仍运行 |

STARSS23 v1.2.0 官方 MD5：`README.md` `c30b4d366c7f39639df901f4414a805e`；`LICENSE` `1c11108eda7c915172b10c48276cc189`；`metadata_dev.zip` `e73af95a6d5f3f7e009ac6a70804f44a`；`metadata_eval.zip` `a35720627712f45d67cc7f59b3724087`；`metadata_eval_map_to_original_filenames.txt` `73f23d23c54aea0ae4b9f3ae959029d7`。上述文件均已通过校验。

仓库 `.gitignore` 已忽略整个 `data/`；上述音频和下载残片不会进入 Git。续传时只对正常 `.partial` 目标使用 `curl -C -`，完成后须按官方 MD5/SHA 校验并验证容器/文件头，再移除 `.partial` 后缀。文件名含 `.overlap-unsafe.partial` 的旧文件为隔离物，不能当作正常 partial。

## 后台队列快照

以下为 2026-12-04 16:50 UTC 左右的观察值；字节数和 PID 会随下载变化。队列与状态日志均存于 `data/downloads/`，下载进程由 `nohup setsid` 启动，可独立于 VS Code 会话运行。

| 队列 / worker | 状态 |
|---|---|
| `zenodo-audio.json` / PID 3248229 | 运行；已将此前指向隔离 inode 的旧 writer 停止，DiPCo/LOCATA 从干净 partial 重新开始；STARSS23、dEchorate、CHiME background、DEMAND 等仍在队列中 |
| `w1-audio-followup.json` / PID 3215768 | 运行；SMARD 24 个文件完成，DNS dev-test ZIP 完成，AMI annotations ZIP 完成；VCTK、MUSAN 和 MIRD 在尝试/续传 |
| `ami-es2008a.json` / PID 3239584 | 运行；单 worker 下载 ES2008a 选定的 20 WAV + manifest/license |
| `w1-evaluation-extra.json` / PID 3240223 | EARS blind testset 完成；TAU-NIGENS MIC eval 正在下载 |
| `download_aec_test_audio.py` / PID 3220988 | 运行；仅下载官方 test/blind-test splits，排除 synthetic 训练素材 |

状态日志是逐次事件，不是每个文件的唯一当前状态；同一文件若有旧 `started`，以最新事件及目标文件实际完整性为准。历史 follow-up 中 DiPCo/LOCATA 的 `started` 记录对应已停止的重复 writer，不代表当前 follow-up 正在写入；当前唯一有效传输由 Zenodo 主队列写入新的 `.partial` 文件。

## 待申请 / 待合规事项

| 优先级 | 待办 | 负责人需要提供/确认 | 替代或不阻塞项 |
|---|---|---|---|
| P0 | LDC：CHiME-3/4、REVERB、WSJ0 | 公司 LDC 会员/数据仓权限、具体用户协议及允许用途；确认前不共享凭据 | 16 kHz 六麦可先用 DiPCo/AMI；REVERB 可暂缓 |
| P0 | CHiME-3 48 kHz 原始录音 | 组织方申请联系人、用途/机构信息；本次未代发申请 | RealMAN 填补 48 kHz 多通道真实 NS/BF/DoA |
| P0 | DEMAND license 冲突 | 语料已按用户授权排队/下载；法务或发布者仍需确认 CC BY 4.0 与 BY-SA 3.0 哪个适用，以及对衍生 SYN 音频的影响 | 在确认前隔离标记为 conflict/non-commercial；不作商业验收 |
| P0 | SMARD、MIRD、LibriCSS、ConferencingSpeech 2021 | SMARD 已下载所选 24 个文件；MIRD 官方 ZIP 正在尝试。前两者许可未声明，LibriCSS/ConferencingSpeech 的具体官方子集/条款仍待确认 | 用户授权仅覆盖公开获取；未确认权利前不商用或再分发 |
| P1 | RealMAN 访问 | HF 原站 TLS 失败，HF 镜像遇 429/403；MyAirBridge 同意已由用户给出，但旧临时 ID 失效；需新的有效分享 URL/ID | 旧 1.09 GB partial 保留；LOCATA 与 SYN 轨提供部分替代 |
| P1 | VCTK 许可版本 | 核对 DataShare 当前 CC BY 4.0 与 DNS 清单 ODC-By 1.0 的来源/适用版本 | 已有 LibriSpeech test-clean 可做 16 kHz smoke |
| P1 | EasyCom、EARS、TAU-NIGENS 等 NC 集 | EasyCom test-only、EARS blind test 和 TAU-NIGENS MIC eval 已下载/排队；全程标“不可商用”，由数据合规确认企业内部研究用途范围 | 禁止用于商业验收、产品化或再分发，除非取得额外权利 |
| P2 | AMI 阵列音频小样本 | 已选择 ES2008a 的 microphone arrays 与 individual lapels；等待音频下载完成后验证采样率、声道数、manifest 和 CC BY 4.0 attribution | 不下载视频；不阻塞 NS/BF 算法骨架 |
| P1 | 358H 实物阵列事实与实测窗口 | 与 Martin 确认麦克风数量、坐标/通道映射及可用实测窗口；本次未协调或推定硬件事实 | 确认前继续使用标准 UCA/ULA，不能将公开数据几何当作 358H 几何 |

## W1 兼容矩阵 v1 与下一步

| 轨道 | 当前可用证据 | 仍缺项 |
|---|---|---|
| 16 kHz SYN / 单通道 NS | LibriSpeech test-clean 完整；DNS dev-test ZIP 完整但上游许可混合；VCTK 许可冲突包在下载 | 核验 DNS 文件级来源/许可；完成 VCTK 权利声明核验；MUSAN 仍在下载 |
| 16 kHz 六麦真实 NS/BF | DiPCo 官方许可和结构已核验；DiPCo 以干净 partial 重新下载；CHiME-3 噪声包排队 | 完成 DiPCo 与 CHiME 噪声下载；LDC 主语料仍需企业授权 |
| 48 kHz 多通道真实 NS/BF/DoA | RealMAN 许可候选、结构已核验但下载受阻；LOCATA 在干净 partial 下载；SMARD 已完成所选文件 | RealMAN 新分享链接；完成 LOCATA 并验证阵列映射；SMARD 权利待核 |
| DoA | LOCATA、STARSS23 v1.2.0 的几何/真值/版本已核验；TAU-NIGENS MIC eval 在下载 | 完成音频并检查通道映射、文件头、split 及 NC 条款 |
| AEC 单麦 | AEC Challenge test/blind-test 子集正在以 LFS SHA-256 校验下载 | 完成下载并按每个上游来源确认权利；不可用仓库 MIT 替代数据许可 |
| AEC 多麦 | SMARD 所选 12 个双 UCA 配置已下载；官网无 license 声明 | 取得 SMARD 许可确认；验证阵列 raw/estimated-IR 内容及多麦 SYN 素材许可 |

W1 文档交付已完成（兼容矩阵、授权状态表、数据缺口及申请项）；公开可取的 NC/unknown/conflict 子集已依用户授权下载或排队，并逐项保留许可标签。W1 数据包仍只部分准备完成：继续独立后台下载，任何 `.partial` 均不得用于评测；整包完成后按设计要求核验文件头、采样率、通道映射与 reference/label 语义。申请/权限控制的数据仍须先取得授权。

## 官方来源

- [CHiME-3 LDC 条目](https://catalog.ldc.upenn.edu/LDC2017S24)；[CHiME-3 背景噪声 Zenodo](https://zenodo.org/records/23571516)
- [CHiME-6 官方数据页](https://www.chimechallenge.org/datasets/chime6)；[CHiME-6 Hugging Face 数据卡与分卷](https://huggingface.co/datasets/chimechallenge/chime6)
- [DiPCo Zenodo](https://zenodo.org/records/8122551)；[AMI 下载页](https://groups.inf.ed.ac.uk/ami/download)
- [LibriSpeech SLR12](https://www.openslr.org/12/)；[MUSAN SLR17](https://www.openslr.org/17/)
- [VCTK DataShare v0.92](https://datashare.ed.ac.uk/handle/10283/3443)；[RealMAN 官方说明](https://github.com/Audio-WestlakeU/RealMAN)；[RealMAN HF 数据页](https://huggingface.co/datasets/AISHELL/RealMAN)
- [LOCATA Zenodo](https://zenodo.org/records/3630471)；[STARSS23 v1.2.0 Zenodo](https://zenodo.org/records/23735039)
- [EARS dataset and blind testset](https://github.com/facebookresearch/ears_dataset)；[EARS-WHAM benchmark generation scripts](https://github.com/sp-uhh/ears_benchmark)
- [TAU-NIGENS Spatial Sound Events 2020 Zenodo](https://zenodo.org/records/3870859)；[DCASE 2020 SELD task](https://dcase.community/challenge2020/task-sound-event-localization-and-detection)
- [AEC Challenge](https://github.com/microsoft/AEC-Challenge)；[DNS Challenge](https://github.com/microsoft/DNS-Challenge)
- [SMARD](https://www.es.aau.dk/research/audio-analysis-lab/smard)；[dEchorate](https://zenodo.org/records/6576203)；[DEMAND](https://zenodo.org/records/1227121)；[MIRD](https://www.iks.rwth-aachen.de/en/research/tools-downloads/databases/multi-channel-impulse-response-database/)
