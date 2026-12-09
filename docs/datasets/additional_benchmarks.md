# 扩展评测数据：DiPCo、AMI、DNS 5、STARSS23

对照[设计数据集指南](../../design/PTL358H_Mic_Array_PoC_Dataset_Guide.html)和[数据授权审计](../W1_Data_Audit_and_Authorization.md)，SYN、RealMAN、LOCATA、SMARD、AECC 覆盖了有参考的受控比较，但不覆盖设计中的真实会议、单麦通话和多类声源定位。以下数据已列入 [评测协议](../W3_eval_protocol.md)（§1、§1.4）；表中“协议 manifest”一列是协议锁定的版本，其余 manifest 仍可用于诊断。四个数据集都没有干净目标，NS / BF 的主指标是 DNSMOS（输出 − 输入）。

| 数据集 | 补充场景 | 本地构建验证 | 协议 manifest | 许可标记 |
|---|---|---|---|---|
| DiPCo v1 | 16 kHz 真实多人晚餐；单设备 7 麦（6 麦环 r = 35 mm + 中心），带近讲和转写 | U03：eval 3,405 条、dev 3,672 条 | `dipco_eval_u03_min2s`（1,389 条）、dev `dipco_dev_u03_min2s` | CDLA-Permissive-1.0 / `commercial_ok` |
| AMI ES2008a | 16 kHz 真实会议（Edinburgh），8 麦圆阵 r = 10 cm，领夹麦和转写 | Array1：168 段 | `ami_es2008a_array1_min2s`（82 段） | CC BY 4.0 / `commercial_ok` |
| DNS Challenge 5 | 48 kHz 单麦耳机和免提通话；无参考降噪、听测，有转写时可做 ASR 对照 | Headset 641 条、Speakerphone 600 条（599 条有对应转写） | `dns5_dev_test_headset`、`dns5_dev_test_speakerphone` | 混合上游许可 / `unknown`，仅内部对照 |
| STARSS23 v1.2.0 MIC | 24 kHz 四麦、真实场景多事件 DoA；补充 LOCATA 的人声跟踪 | eval 79 条、dev 168 条 | `starss23_mic_eval_speech`（73 条）、dev `starss23_mic_dev_speech`（157 条） | MIT / `commercial_ok` |

以下命令在项目根目录使用已安装 `mapoc` 的 Python 环境运行。数据由 `MAPOC_DATA` 指定，默认为项目下的 `data/`；生成文件不提交。三个构建器都支持 `--limit N`，小样本 manifest 带 `_smokeN` 后缀，不覆盖正式输出。

## DiPCo：真实会议远场对照

[Zenodo 发布包](https://zenodo.org/records/8122551)中的 `DipCo.tgz` 在 `raw/dipco/`。包内路径为 `Dipco/audio/{dev,eval}/` 和 `Dipco/transcriptions/{dev,eval}/`。以下 GNU tar 命令只解包 U03、近讲和标注；换设备须同步替换解包表达式和 `--device`。

```bash
root="${MAPOC_DATA:-data}"
mkdir -p "$root/extracted/dipco"
tar --warning=no-unknown-keyword -xzf "$root/raw/dipco/DipCo.tgz" \
  -C "$root/extracted/dipco" --wildcards --no-wildcards-match-slash \
  'Dipco/transcriptions/*/S[0-9][0-9].json' \
  'Dipco/audio/*/S[0-9][0-9]_U03.CH[1-7].wav' \
  'Dipco/audio/*/S[0-9][0-9]_P[0-9][0-9].wav'
python -m mapoc.datasets.dipco --split eval --device U03
python -m mapoc.datasets.dipco --split dev --device U03
python -m mapoc.datasets.dipco --split eval --device U03 --min-dur 2   # 协议 manifest
python -m mapoc.datasets.dipco --split dev --device U03 --min-dur 2
```

输出为 `manifests/dipco_{eval,dev}_u03.jsonl` 和对应的 `.skipped.json`；`--session S08` 等参数可单独构建一个官方会话。适配器按 `CH1`–`CH7` 顺序排列原始 PCM16 单声道文件，分别用设备键和 `close-talk` 键裁切，保留会话、设备、说话人和转写索引。WAV 不做重采样或补齐。`close_talk` 不是 `clean_target`，不能用来报 SI-SDR；转写保留原始标签，做 WER 前需明确目标说话人、重叠话语和转写归一化协议。几何取自论文（Van Segbroeck et al., Interspeech 2020, §2.2）：6 麦均布在半径 35 mm 的圆上，第 7 麦在圆心。通道编号论文没有给出，用 `scripts/check_array_geometry.py` 在 S01/S03 U03 上核对：CH7 到其余各麦等距（中心），CH1–CH6 沿圆周顺序排列（相邻最近，1-4 / 2-5 / 3-6 最远）；GCC-PHAT 时延极值反推的间距与该几何相关 0.95。旋向和 CH1 的角度未知，取 CH1 = 0°、逆时针；这只会镜像阵列，不影响估计导向的波束形成，但不能据此给出绝对方位。参考麦取中心麦 CH7（`ref_mic = 6`），7 麦全部保留（与 RealMAN 中心 + 6 环一致），不裁成六麦环阵。同一设备的 7 通道来自同一 ADC，`sync = sample_synchronous`。`--min-dur 2` 只保留 ≥ 2 s 的语句：DNSMOS 按 9 s 窗打分，过短片段大部分是补零，自适应波束形成也需要收敛时间。

计数按实际 JSON，不按 README 的汇总表。U03 dev 的 `S10_U03_00431` 远场少 280 个样本，整条排除而非截短，留痕于 `.skipped.json`。跨设备录到的是同一场会话，不应当作独立样本或拆到不同 split。

## AMI：Edinburgh 会议室圆阵

`raw/ami/` 中是 ES2008a 的 Array1 / Array2 各 8 路、Lapel-0..3，以及 `ami_public_manual_1.6.2.zip`（segments / words 标注）。

```bash
python -m mapoc.datasets.ami                  # 全部 168 段
python -m mapoc.datasets.ami --min-dur 2      # 协议 manifest：82 段
```

输出为 `manifests/ami_es2008a_array1[_min2s].jsonl`。每个 segment 成为一条：8 路 Array1 裁切成 `mic.wav`，段属说话人的领夹麦（segment 的 `channel` 属性）裁切成 `close_talk.wav`，段内的词（去掉标点）写成 `transcript.txt`；只有笑声、咳嗽等 vocal sound 的段丢弃。几何：AMI 会议室页面写明 Edinburgh 有“two 10cm radius circular arrays of eight”；编号未公布，用 GCC-PHAT 时延极值核对为顺序排列（间距 1 / 2 / 3 / 4 档实测 6.2–7.6 / 12.1–13.9 / 17.0–18.8 / 19.0–20.2 cm，理论 7.7 / 14.1 / 18.5 / 20.0 cm）。**Array2 不用**：本次下载中 `Array2-06` 与 `Array2-07` 字节完全相同，且多对时延超过阵列直径。领夹麦不是干净目标。只有一场 17 分钟会议、4 位说话人，结果是真实会议的抽查，不是置信区间很窄的排名。

## DNS 5：单麦通话降噪

[官方仓库](https://github.com/microsoft/DNS-Challenge)的 `V5_dev_testset.zip` 放在 `raw/dns-challenge/`。

```bash
python -m mapoc.datasets.dns_challenge headset
python -m mapoc.datasets.dns_challenge speakerphone
```

输出为 `manifests/dns5_dev_test_{headset,speakerphone}.jsonl`。只接两个 track 的 `noisy/` 原生 48 kHz、单通道 PCM16 WAV。Speakerphone 的 TSV 按 WAV 完整文件名匹配，未匹配的音频仍可做无参考评测；Headset 没有可接入的官方转写。`enrol/` 是说话人注册材料，不是同句干净目标，本次不接入。这里不代表正式盲测，也不支持有参考降噪分数；项目代码的 MIT 许可不覆盖混合来源的音频。

## STARSS23：四麦多事件定位

[Zenodo v1.2.0](https://zenodo.org/records/23735039) 的 `mic_{dev,eval}.zip` 和 `metadata_{dev,eval}.zip` 放在 `raw/starss23/`。

```bash
python -m mapoc.datasets.starss23 --split eval
python -m mapoc.datasets.starss23 --split dev
```

输出为 `manifests/starss23_mic_{eval,dev}.jsonl`。按发布相对路径配对 MIC WAV 和 CSV，保留 dev 内的官方子目录，不混入 FOA。阵列坐标按发布顺序和球坐标转换，前方为 `+x`、左方为 `+y`、上方为 `+z`。每 100 ms 输出一帧 DoA；同帧多个方向和空帧均保留，事件另带类别、声源 ID 和距离。超出对应音频的 5 条 eval、14 条 dev 标签保存在 `out_of_audio_events`，不进入可评分帧。该清单可以做独立 DoA 诊断，不等于官方 SELD 评分，也没有语音转写或干净源。

协议用 `--speech-only` 版本（`starss23_mic_{eval,dev}_speech.jsonl`）：可评分帧只含 0 / 1 类（女声 / 男声），PoC 只定位说话人；其余 11 类保存在真值的 `other_events`，没有任何语音事件的录音（eval 6 条、dev 11 条）整条排除。

## 仍未覆盖的设计项

- **CHiME-3/4、REVERB、WSJ0**：仍需 LDC 或相应发布协议；DiPCo 补真实会议，不替代 CHiME 平板录音或有参考仿真协议。
- **EasyCom / SPEAR**：EasyCom 音频有独立的 48 kHz 佩戴式价值，但只宜作非商用研究对照；当前本地音频子集不等于 SPEAR Eval，后者需要另行申请。
- **EARS、CHiME-6**：分别补表达性语音、远场多设备场景；尚未纳入。CHiME-6 每台设备是四麦线阵。AMI 已接入，但本地只有 ES2008a 一场，不能代表 AMI 评测全集。
- **真实多麦回声**：可商用的真实 M→M 回声数据在现有数据池里没有（SMARD 许可未知，AECC 单麦），需要在 PTL 358H 上自录。