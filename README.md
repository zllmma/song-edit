# song-edit

用多个开源歌声模型与多轨工作台编辑一首歌：**分轨 → 连续编辑（改词 / 改旋律 / 歌声美化 / 技巧 / 节拍伸缩）→ 实时混听 → 按需导出**。

- 拆**人声 / 伴奏** → MelBandRoformer
- 拆**6 轨乐器 & MIDI** → BS-RoFormer-SW（默认，缺权重自动回退 HTDemucs-6s）+ Basic Pitch
- 改**歌词**（保旋律）→ YingMusic-Singer-Plus
- 改**旋律**（保歌词）→ SoulX-Singer（SVS，谱驱动）
- **歌声美化 / 选区技巧 / 节拍伸缩** → RMVPE + FireRedVAD + NSF-HiFiGAN / 纯 CPU WSOLA（人声与立体声伴奏同步拉伸）
- **歌曲结构与伴奏编辑** → 时间轴分段、实测拍点、和弦编辑、智能重编、风格润色和乐器分轨更新
- **实时混听与导出** → 工作台双轨流式实时混音，点击「导出」按需合成成品（统一 `stems` 模式，CLI 亦保留可选 `delta`）

主包保持 **torch-free**：所有模型推理都在 `envs/<env>` 的子进程里跑，
通过文件交换数据。原因见下方「设计取舍」。

---

## 能力矩阵

| 操作 | 后端 / 环境 | 输入 | 输出 |
|---|---|---|---|
| 人声 / 伴奏分离 | MelBandRoformer（`yingmusic`） | 混音 | `vocals.wav` / `accompaniment.wav` |
| 6 轨乐器分离 & MIDI | BS-RoFormer-SW（`yingmusic`，回退 `separate` HTDemucs-6s）+ Basic Pitch | 混音 / 伴奏 | bass / drums / guitar / piano / other 音轨与 MIDI |
| 词级识别与断句 | FireRedASR2S（`asr`） | 人声 | 词级时间戳 + 分句歌词 |
| 改词 | YingMusic（`yingmusic`） | 人声片段 + 原词 + 新词 | 改词后人声 |
| 改旋律 | SoulX-SVS（`soulx`） | 人声片段 + 旋律计划 | 改旋律后人声 |
| 歌声检错与修复 | RMVPE / FireRedVAD / NSF-HiFiGAN（`stars`） | 整曲人声 + 勾选问题 | 修复后人声（增量叠加，不覆盖已有编辑） |
| 选区歌唱技巧 | NSF-HiFiGAN / 局部 DSP（`stars`） | 选区 + 技巧参数 | 颤音 / 滑音 / 稳音高 / 起音 / 气声 / 去齿音 |
| 字/词节拍伸缩 | WSOLA（主环境纯 CPU） | 单字或选区 + 拍数/秒数 | 同步拉伸的人声、立体声伴奏与 F0/歌词时间轴 |
| 混音 / 导出 | 纯 DSP（主环境） | 编辑后人声 + 伴奏 | 实时双轨混听 + 按需导出成品 WAV |
| AI 助手 | DeepSeek + 上述工具 | 自然语言指令 | 自动解析为改词 / 改旋律 / 美化 / 技巧 / 伸缩计划 |

---

## 环境准备

### 1. 主环境（torch-free）

```bash
uv sync --extra dsp                     # numpy / soundfile / librosa / pyloudnorm
uv sync --extra dsp --extra plot        # 再加：scripts/plot_f0.py 用
uv sync --extra dsp --extra gui         # 再加：web 界面
```

> `uv sync` 是**严格同步**：它会把环境对齐到「这次声明的 extra」，没写的会被卸掉。
> 所以加装功能时要把已有的 extra 一起写上，或者直接用
> `uv pip install -e ".[dsp,gui]"` 一次装全。

### 2. 模型专用环境（每个上游库一个）

```bash
envs/install.sh yingmusic    # 改词 + 人声分离 + BS-RoFormer-SW 6 轨分离（torch 2.6 + cu124）
envs/install.sh soulx        # 改旋律（torch 2.2 + cu121）
envs/install.sh asr          # FireRedASR2S 歌词识别与词级对齐（torch 2.10）
envs/install.sh separate     # HTDemucs-6s 回退分离 + Basic Pitch 非人声转 MIDI（torch 2.6）
envs/install.sh stars        # 歌声美化（RMVPE / 技巧检测 / FireRedVAD / NSF-HiFiGAN，torch 2.1 + cu118）
envs/verify.sh               # 验收：版本 / CUDA / smoke imports
```

结构识别、节拍跟踪和伴奏编辑有独立的[安装与验证步骤](envs/README.md#伴奏编辑与结构识别)，包括源码版本、访问授权、三套推理环境及权重校验。

### 3. 前端构建（Web 工作台必需）

Web 工作台采用 Vue 3 + TypeScript + Vite（位于 `src/song_edit/frontend/`），构建产物 `dist/` 不入库，首次启动或修改前端代码前先编译：

```bash
npm --prefix src/song_edit/frontend install
npm --prefix src/song_edit/frontend run build
```

### 4. 权重

基础模型权重放在仓库根的 `pretrained/`，由以下命令管理。

```bash
scripts/models.py status     # 哪些模型就位、多大、软链是否正常
scripts/models.py plan       # 缺什么就输出 sudo + hf download 命令
scripts/models.py link       # 建立上游期望的相对路径软链
```

### 5. 上游源码

`libs/` 下各库的提交版本记录在 `libs.lock.json`。

```bash
scripts/libs.py status       # 各库 commit 是否与锁一致
scripts/libs.py sync         # 按锁还原（默认只打印命令）
```

---

## 快速开始

产物按「一首歌一个目录、一次运行一个不可变子目录」组织，具体见下面的
「产物目录」一节。

```bash
# 0) 检查环境
song-edit check

# 1) 分离（缺省落到 outputs/<歌名>_<hash>/stems/）
song-edit separate --input 歌.wav --gpu 2

# 2) 改词（保留原旋律，区间 2–15s）
song-edit edit \
  --vocals outputs/歌_a1b2c3d4/stems/vocals.wav \
  --start 69.66 --end 83.18 \
  --ref-text "我愿变成童话里 你爱的那个天使|张开双手 变成翅膀守护你" \
  --gen-text "我愿变成神话里 你爱的那个精灵|张开双手 变成翅膀陪伴你" \
  --gpu 2

# 3) 混回成品（默认 stems 模式，缺省落到 outputs/<歌名>_<hash>/mixes/<时间戳>_mix_<hash>/）
song-edit mix \
  --vocals-original outputs/歌_a1b2c3d4/stems/vocals.wav \
  --vocals-edited \
  outputs/歌_a1b2c3d4/edits/20261118-081502_69.66-83.18_edit_1e57/edited_vocals.wav
```

`<歌名>_<hash>` 和 run 目录名都会打印在命令输出里，`ls outputs/` 也一眼能看到。

改旋律：

```bash
song-edit melody --vocals 歌人声.wav --start 69.66 --end 83.18 --transpose 5
song-edit melody ... --invert          # 轮廓反转
song-edit melody ... --retrograde      # 音高序列倒序（节奏不动）
song-edit melody ... --notes "58 60 62 65 ..."    # 逐音符指定
song-edit melody ... --notes-file notes.txt        # 从文件读
song-edit melody ... --dry-run                     # 只算不合成，打印音高规划
```

---

## GUI（Studio 多轨工作台）

除了命令行，项目内置一套基于 Vue 3 + TypeScript + FastAPI 的本地多轨 Web 工作台，支持上传整首歌后的全流程连续编辑、版本回退与实时双轨混听。

```bash
uv sync --extra dsp --extra gui              # 注意两个都要写；或 uv pip install -e ".[dsp,gui]"
npm --prefix src/song_edit/frontend run build # 如尚未构建 dist/
song-edit gui                                # 默认 http://127.0.0.1:8770/
```

**远程使用**（GPU 在服务器、人在别处）——服务默认只绑 `127.0.0.1`，
用 ssh 端口转发最安全：

```bash
ssh -L 8770:127.0.0.1:8770 user@server   # 在本地机器上执行
# 然后本地浏览器打开 http://127.0.0.1:8770/
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--port N` | 端口（默认 8770） |
| `--allow-root DIR` | 额外允许读写的目录，可重复；默认是项目目录 + 家目录，`/` 表示全部 |
| `--host 0.0.0.0` | 明示对外暴露（没有鉴权，只在可信内网用） |
| `--jobs N` | 同时跑几个生成任务（默认 1，串行最省显存） |

### 歌曲结构与伴奏切点

**歌词下方的结构轨** 与谱面同步缩放。单击色块选中整段并定位到段首，拖过多个色块或按住 Shift 点击可连选。点左侧「结构」查看全曲，再点一次放大到播放位置。双击色块打开段落编辑。拖动分界线可修改结构起点，伴奏切点保持原位。星号表示有未保存的修改。

首次使用请先完成[结构识别与伴奏编辑环境配置](envs/README.md#伴奏编辑与结构识别)。

1. 新工程提取特征时自动识别。旧工程在 **伴奏编辑 → 结构与切点** 点击「识别结构」。默认使用原始全曲与原始歌词、音高。无有效乐句时回退为仅音频。纯伴奏或歌词明显错误时可勾选「仅音频」再识别。
2. 点击段落，分别试听结构和伴奏起点。上排以乐句为主，下排在 ±3 秒内寻找模型候选，优先吸附 0.35 秒以内的强拍，再考虑 0.12 秒以内的拍点。橙点提示需要确认。可拖动两排边界、输入原曲秒数、改标签、按播放头拆分（不在段内则取中点）或合并后段。
3. 点击「保存结构」写入工程的 `structure.json`。文件以原曲秒为单位，`start` 与 `editStart` 独立，终点由下一段或音频时长决定。重算拍点只更新未手动保存的轨道。重新识别会替换已保存的结构。
4. 点击「用于伴奏」把下排范围送入选区，并关闭自动吸附，避免重复移动切点。也可以保留手选范围直接切换到「和弦与生成」。伸缩后的工程在使用时映射到当前时间轴。「伴奏风格润色」使用选区。「智能重编」还可勾选「按结构编曲」，按已保存的标签提供逐帧结构条件，长曲续写优先选用可用窗口后半段的伴奏切点。前奏向量为零，未定、静音、预副歌同样使用零向量。条件无法保证听感上恰好在切点转段。
5. 歌曲结构独立于音频版本历史。保存结构不会改变音频，生成伴奏才会产生音频版本。

在「和弦与生成」里选择「伴奏风格润色」。工作台检查吸附强拍后的实际选区或整曲。缺少伴奏、伴奏接近静音或 RMS 比人声低超过 24 dB 时，先按当前人声、拍点和和弦自动配伴奏，再进行风格润色。两步共用同一风格与选区，仅保存最终版本。已有有效伴奏时直接润色。长音频分窗处理，相邻窗口重叠 1 秒。特别轻的真实伴奏也可能触发自动配器。

**修复结果中的乐器分轨** 在重编、润色或同步伸缩伴奏后，从最终伴奏重新分离鼓组、贝斯、吉他、钢琴和其他乐器，并转录各轨与伴奏总轨的 MIDI。点击左侧「修复结果」，选择带「已更新」标记的分轨即可独听和查看音符。乐器分离覆盖整曲，局部改写也会重新分析整条伴奏。分轨是模型估计，可能有串音，某些轨道可能没有可识别的音符。分离失败时保留伴奏总轨，隐藏未生成的乐器轨。切换历史版本会一同恢复分轨。

工作台核心能力：

- **自动预处理与多轨可视化**：上传歌曲后自动完成人声/伴奏分离、词级歌词对齐、F0/音符提取与问题检测，并可展开 6 轨乐器（Bass / Drums / Guitar / Piano / Other）波形及对应非人声 MIDI 钢琴卷帘/鼓谱；全曲缩略图 + 局部缩放画布联动。
- **拖拽选区与歌词联选**：在画布直接拖选时间区间，或在侧边歌词栏点击单句、跨词拖拽选区，画布与选区实时同步。
- **歌声检错与增量修复**：自动标出音准偏差、节奏偏拍、气声/颤音等问题；勾选问题执行修复时基于当前活跃人声增量处理，不会覆盖之前做过的改词、改旋律、技巧或伸缩修改。
- **选区歌唱技巧**：选中片段后可直接施加 6 类局部技巧——颤音（增强/减弱）、滑音（上滑/下滑/平滑）、稳音高、起音（柔化/冲击）、气声（减弱/增强）、去齿音；音高类仅在选区内做 NSF-HiFiGAN 重合成，波形类做平滑淡入淡出处理，选区外保持原样。
- **字/词 WSOLA 节拍伸缩**：在「节拍伸缩」面板按字或选区设置拍数/秒数增减，纯 CPU 同步拉伸人声（带辅音起音保护）与立体声伴奏，并同步重映射 F0、歌词时间轴与音符时长。
- **局部改词与改旋律**：支持 YingMusic 局部改词与 SoulX-SVS 局部改旋律（移调 / 反转 / 倒序 / 钢琴卷帘逐音符拖拽）。
- **DAW 实时双轨混听与按需导出**：播放端采用双路 HTTP Range 流式 `<audio>` 接入共享 Web Audio `GainNode` 实时混听——切换版本秒起播，支持 **混音 / 只听人声 / 只听伴奏** 监听切换和实时人声/伴奏 dB 推子；编辑过程不再每次重混全曲，确认满意后点击 **「↓ 导出」** 按需离线合成并下载成品 WAV。
- **连续编辑与版本回退**：每次编辑操作都会生成一条不可变版本快照（记录人声、伴奏状态与对应参数/歌词/F0），可在版本列表中随时切换对比、**一键「↺ 回退」到任意历史版本或原始版本**（回退不会删除既有版本记录）。
- **AI 助手**：内嵌对话面板，支持自然语言解析为改词、改旋律、歌声美化、选区技巧或节拍伸缩操作，支持中途点击停止取消生成。见下方「AI 助手」。

任务在服务端排队执行，关掉网页不会中断正在运行的任务。

---

## AI 助手

选好区间（或针对整曲）后，在工作台 AI 面板里说一句话，模型会按需调用只读分析工具并翻译成可校验的编辑计划：

```
「升高三度，唱得更激昂」      → 改旋律 · 整体移调 +3 半音
「改成夜来风雨声花落知多少」  → 改词（原词自动用识别结果补齐）
「把这两句倒过来唱」          → 改旋律 · 音高倒序
「把这段加一点自然颤音」      → 选区技巧 · vibrato / add
「把“天使”拉长半拍」          → 节拍伸缩 · WSOLA +0.5 拍（同步伴奏）
「把跑调的地方修一下」        → 歌声美化 · 勾选音准问题增量修复
「你觉得该怎么改？」          → 不生成操作计划，直接回答
```

生成前可查看解析结果与参数，确认后再执行；对话生成中可随时点击停止按钮中断。

### 配置

```bash
export DEEPSEEK_API_KEY=sk-xxxx
song-edit gui
```

没配 key 时指令框是灰的，其他功能不受影响（`song-edit check` 也会提一句）。

| 变量 | 默认 | 说明 |
|---|---|---|
| `DEEPSEEK_API_KEY` | — | 必填；只认环境变量，不写进仓库也不进命令行 |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | 任何 OpenAI 兼容的 `/chat/completions` |
| `DEEPSEEK_MODEL` | `deepseek-chat` | 必须是支持 function calling 的模型 |

### 模型能调什么

| 工具 | 干什么 | 代价 |
|---|---|---|
| `get_lyrics` | 识别这段的唱词（FireRedASR2S + 标点） | 首次约 30 秒，之后走缓存 |
| `get_score` | 分析这段的谱面（SoulX 预处理） | 首次约 10–60 秒，之后走缓存 |
| `submit_plan` | 交回参数，当场校验 | 免费 |

两个只读工具走的是**界面自己的任务队列**——和你点「自动识别」「① 分析这一段」是同一条
CLI 子进程，所以进度条、日志、取消都照旧，结果也按 (文件, 起, 止) 记忆在进程里，
一轮对话里模型重复调用不会重跑。

### 参数校验

`submit_plan` 之后先过一遍 `agent/plan.py`：

- 新词句数和原词对不上 → 退回，附上「原词 2 句 / 新词 3 句」
- `notes` 个数既不等于音节数也不等于音符槽数 → 退回，附上现有音高模板
- 移调 0 半音、超出 ±24、音高超出 MIDI 24–96 → 退回
- 改词没给原词也没识别过 → 退回，要求先调 `get_lyrics`

最多重填三次，还不对就把最后一次的错误显示出来。这样填进表单的至少不会
是「点了生成才炸」的参数。


---

## 命令参考

| 命令 | 作用 |
|---|---|
| `check` | 检查改词 / 改旋律 / 分离三块的环境与权重 |
| `interval` | 只校验区间时长（2–15s） |
| `separate` | 混音 → 人声 + 伴奏 |
| `edit` | 改词（YingMusic） |
| `melody` | 改旋律（SoulX-SVS） |
| `mix` | 编辑后人声与伴奏混回成品（默认 `stems`，可选 `delta`） |
| `transcribe` | 识别一段人声唱的词，自动断句（FireRedASR2S） |
| `cache` | 查看 / 清理预处理缓存 |
| `gui` | 启动本地 web 界面 |

每个子命令都有完整帮助和可复制示例：

```bash
song-edit --help            # 总览 + 常用流程
song-edit melody --help     # 单命令的全部参数与示例
song-edit --version
```

辅助脚本（不属于主流程）：

| 脚本 | 作用 |
|---|---|
| `scripts/models.py` | 权重清单：status / plan / link / doctor / download |
| `scripts/libs.py` | 上游源码库版本锁：status / sync |
| `scripts/plot_f0.py` | 把若干音频的 F0 曲线画在一起（需要 `--extra plot`） |

---

## 目录结构

```
song-edit/
├── src/song_edit/
│   ├── audio.py        切片 / 去静音 / 拉伸 / 拼接 / 响度 / 防削波
│   ├── validate.py     区间校验（2–15s）
│   ├── score.py        SoulX 谱（metadata）读写 + 音节分组
│   ├── melody.py       旋律变换（transpose/invert/retrograde/notes）
│   ├── yingmusic.py    改词后端（子进程）
│   ├── separate.py     分离后端（MelBandRoformer + BS-RoFormer-SW / HTDemucs-6s）
│   ├── stem_midi.py    非人声乐器轨转 MIDI（Basic Pitch）
│   ├── beautify.py     歌声美化（检错 / 修复 / 选区技巧 / 纯 CPU WSOLA 伸缩）
│   ├── mix.py          混音（stems / delta）
│   ├── pipeline.py     edit_vocals / edit_melody
│   ├── backends/       soulx_svs.py 等
│   ├── agent/          DeepSeek 编辑助手（loop / plan / prompt / tools）
│   ├── gui/            FastAPI 工作台：app.py + studio.py + versions.py + jobs.py
│   ├── frontend/       Vue 3 + TypeScript + Vite 多轨 Studio 工作台源码
│   └── cli.py          命令行
├── envs/               每个上游库一个 venv（见 envs/README.md）
├── libs/               上游源码（gitignore，按 libs.lock.json 钉版本）
├── pretrained/         模型权重 ~44G（gitignore）
├── workers/            在各 env 内执行的推理脚本（beautify / bsroformer / demucs / midi 等）
├── scripts/            辅助工具
├── models.lock.json    权重清单
└── libs.lock.json      上游库版本锁
```

---

## 产物目录

```
outputs/
├── index.jsonl                      每次运行追加一行摘要
├── cache/                           整个目录可以删，只影响下次重跑速度
│   └── pre/<片段sha8>/              ASR 谱面 + F0
└── <歌名>_<hash>/                   一首歌一个，与输入文件名无关
    ├── title.json                   源文件与 sha
    ├── stems/{vocals,accompaniment}.wav
    ├── edits/20261118-081502_69.66-83.18_transpose2_a3f1/
    │   ├── manifest.json            参数、sha256、耗时、产物路径
    │   ├── segment.wav
    │   ├── target.json
    │   ├── svs/generated.wav
    │   └── edited_vocals.wav
    └── mixes/20261118-090045_full_mix_5b2e/final_mix.wav
```

几条设计取舍：

- **title 从源混音派生**，一次分离之后固定。旧结构按输入文件名分目录，
  编辑一次之后输入从 `vocals.wav` 变成 `edited_vocals.wav`，同一首歌会被
  拆成两棵树。
- **run 目录不可变**，同区间换参数不会互相覆盖，目录名里带时间、区间和
  参数，`ls` 就能看懂。
- **缓存和产物分开**，`cache/` 按片段内容寻址，跨 run 复用；删了只影响速度。
- **`index.jsonl` 是唯一索引**，GUI 的列表和清理都读它，不扫盘；坏了可以
  从各 run 的 `manifest.json` 重建。

缓存会随运行次数累积，`song-edit cache` 看占用，`song-edit cache --prune`
删掉没有被任何 run 引用的条目——只影响下次预处理的速度，不动任何 wav。

---

## 测试

```bash
.venv/bin/python tests/run_all.py     # 120 项（含前端 timeMap 回归测试），不需要 pytest / GPU
```

覆盖：音频处理、区间校验、旋律变换、音节分组、后端参数构造、歌声美化/技巧/WSOLA 逻辑、Studio API 与版本回退、Agent 计划校验、时间轴映射回归测试。
真实推理不在测试里（需要 GPU + 权重）。

---

## 设计取舍

**为什么模型都走子进程？**
四个上游库的 torch 版本互斥（2.6 / 2.2 / 2.10），顶层包名还冲突
（`seed-vc` 的 `modules/`、`YuE` 和 `YingMusic` 都叫 `src/`）。
塞进一个进程必然互相遮蔽，所以每个库一个 venv + 一个子进程。

**为什么 GUI 也跑子进程？**
GUI 完全可以 `import song_edit.pipeline` 直接调（主包 torch-free，没有污染问题），
但那样会多出一条「界面调用」和「命令行调用」的平行路径，行为早晚会漂移。
所以界面提交任务是拼一条 `song-edit ... --json` 命令行交给子进程：
和手敲命令走同一条代码路径，模型崩了也炸不到 web 服务，取消时 kill 进程组即可。
代价是进度只能靠约定格式传递——`pipeline._progress` 往 stderr 打
`@@progress {...}`，且只在设置了 `SONG_EDIT_PROGRESS` 时才打，终端输出不受影响。

**为什么歌词只走 YingMusic？**SoulX-SVS 通过 `phoneme` 控制咬字，而它的预处理对「已知歌词」场景切分质量不稳
（实测把「守护」切成 `守 <SP> 护`）。音高是逐帧数值、可精确验证；音素不是。
所以分工：**词 → YingMusic，旋律 → SoulX-SVS**。

**为什么改旋律必须用独立 prompt？**
实测：用被编辑片段自己当 prompt 时，局部旋律改动会被复制覆盖
（写 `59→59` 想抹平转音，输出仍是 `61`）。换成同歌者另一段后生效。

**为什么按「发声段」对齐而不是裁剪后拉伸？**
`replace_region` 早期是 `trim_silence` 掉生成片段两端的静音、再拉伸到整个槽位
长度。这等于把静音的时间也分摊到歌声上：实测输入留 0.84 秒静音时，歌声被拉长
14.6%。现在只把「生成的发声段」缩放到「参考的发声段」，两端按参考区间补零，
同样的案例拉伸比降到 4.0%——剩下的 4% 是模型生成内容本身比原唱短，属于真偏差。
顺带一个结论：编辑前把选区贴到发声边界（界面上的「✂ 去首尾静音」）比留一段
空白更好，留多少都会被裁掉再补回来。

**为什么工作台将「连续编辑」与「导出混音」解耦？**
如果每次小改动（修一个音、加一段颤音、拉长半拍）都离线重混整首 4 分钟音频并整文件拉取解码，既耗时又会在版本切换时明显卡顿。现在工作台按 DAW 思路运作：编辑阶段只写入当前版本的 `vocals.wav`（若做了节拍伸缩则同步保存 `accompaniment.wav`），播放端直接用两路 HTTP 206 Range 流式 `<audio>` 进 Web Audio `GainNode` 实时混听（秒起播、实时调人声/伴奏 dB、随时切换单听人声/伴奏）；确认定稿后再点「↓ 导出」按需生成并下载成品 WAV（按当前版本与推子增益缓存）。CLI 仍保留 `stems`（默认）与 `delta` 两种混音模式。

**为什么 AI 只填表、不自动执行？**
一次合成几十秒到几分钟，而且「好不好听」只能靠耳朵判断，没有可自动化的验收标准。
让模型自己按按钮，省下的是一次点击，代价是「它连试三个方案你都不喜欢」的等待。
所以这一版只做解析：模型负责把「升高三度」翻成 `transpose=3`、把新词按原句对齐，
生成由人确认。省下来的算力比省下来的点击值钱。

**为什么 AI 的工具要绕一圈走任务队列？**
和 GUI 同一个理由：模型说「识别一下这段」和用户点「自动识别」必须是同一件事。
工具直接 `import asr` 会让两条路径悄悄分叉——界面加了降级、工具没加，出错时查不出来。

**为什么区间限定 2–15s？**
下界是工程可用值（更短提不出稳定旋律），上界取上游示例最长 14.51s 留余量。

---

## 已知限制

- 单音符槽的大幅跳变会被模型平滑（实测写 +13 半音只出 +1.1），
  `--max-jump` 默认 7 半音会告警。
- SVS 输出 24kHz，拼接前会重采样到目标采样率。
- 改词期间不改变字/节奏的大致对应关系，新词字数应与原词接近（如需单独延长/缩短某个字的时长，可配合「节拍伸缩」）。
- CLI 命令行单次调用面向单区间；连续多步编辑与版本回退请在 Web 工作台进行。
- AI 助手只生成计划不自动替代人工验收，也不校验「改完好不好听」。
