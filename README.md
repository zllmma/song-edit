# song-edit

用多个开源歌声模型编辑一首歌：**拆轨 → 改词 / 改旋律 → 混回原曲**。

- 改**歌词**（保旋律）→ YingMusic-Singer-Plus
- 改**旋律**（保歌词）→ SoulX-Singer（SVS，谱驱动）
- 拆**人声 / 伴奏** → MelBandRoformer
- 混**回成品** → 差分混音（区间外逐样本不变）

主包保持 **torch-free**：所有模型推理都在 `envs/<env>` 的子进程里跑，
通过文件交换数据。原因见下方「设计取舍」。

---

## 能力矩阵

| 操作 | 后端 | 输入 | 输出 |
|---|---|---|---|
| 改词 | YingMusic | 人声片段 + 原词 + 新词 | 改词后人声 |
| 改旋律 | SoulX-SVS | 人声片段 + 旋律计划 | 改旋律后人声 |
| 分离 | MelBandRoformer | 混音 | vocals.wav / accompaniment.wav |
| 混音 | 纯 DSP | 原曲 + 原始人声 + 编辑后人声 | 成品 |
| 一句话填表 | DeepSeek + 上面两个模型 | 一句自然语言 | 填好的表单参数 |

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
envs/install.sh yingmusic    # 改词 + 分离（torch 2.6 + cu124）
envs/install.sh soulx        # 改旋律（torch 2.2 + cu121）
envs/verify.sh               # 验收：版本 / CUDA / smoke imports
```

### 3. 权重

权重放在仓库根的 `pretrained/`（约 42G，已被 `.gitignore` 排除）：

```bash
scripts/models.py status     # 哪些模型就位、多大、软链是否正常
scripts/models.py plan       # 缺什么就输出 sudo + hf download 命令
scripts/models.py link       # 建立上游期望的相对路径软链
```

### 4. 上游源码

`libs/` 下是 5 个 git clone，按 commit 钉版本：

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

# 3) 混回原曲（缺省落到 outputs/<歌名>_<hash>/mixes/<时间戳>_mix_<hash>/）
song-edit mix \
  --mix 歌.wav \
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

## GUI

除了命令行，还有一套本地 web 界面：波形上拖区间、填词、拖音符、A/B 试听、一键混音。

**试验功能「AI 音高建议」**：打开纯人声，选中 2–15 秒，在「改旋律」中分析谱面，然后在「拖音符」模式点击「AI 音高建议（试验）」。它使用已有的 `DEEPSEEK_API_KEY` / `DEEPSEEK_MODEL` 配置，只向配置的模型服务发送 MIDI 音高、音节分组和时值，不发送音频、歌词或文件路径。建议只填入钢琴卷帘，每个音最多改两个半音，保留音符时值和手调过的槽。检查或修改候选后，再点「生成（改旋律）」让 SoulX-Singer 按谱重唱。这个入口用于试验无参考的局部音高建议，目前未验证真实演唱上的纠错准确率，也不负责节奏重写、编曲或正式制谱。

```bash
uv sync --extra dsp --extra gui    # 注意两个都要写；或 uv pip install -e ".[dsp,gui]"
song-edit gui                      # 默认 http://127.0.0.1:8770/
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

界面里能做的事：

- **找文件**：「浏览」弹窗可以直接输入路径跳转，范围默认是项目目录 + 家目录
- **选区间**：全曲概览 + 选区细节两级波形，拖动两端调整；也可以直接在
  「起」「止」两个框里输入秒数，和波形双向同步。超 2–15 秒标红并提示差多少
- **改词**：原词 / 新词按行输入，句数不一致立刻提示。原词旁边有「自动识别」，
  用 FireRedASR2S 把这段唱的什么词识别出来直接填进去，标点模型会顺手断好句
  （首次加载模型约 35 秒）；
  生成后原句 / 新句并排试听
- **改旋律**：先「分析」抽出谱面（25 音节 / 29 音符槽），再在钢琴卷帘上竖直拖音符，
  或者用移调 / 反转 / 倒序；拖完点生成才真正调用模型
- **旋律曲线**：改旋律完成后可画一张三线图——原曲 / 期望 / 实际，并给出
  跟随度统计（平均偏差几个半音、多少比例落在 ±0.5 内）
- **AI 指令**：选区旁边一个输入框，用一句话说怎么改（「升高三度」「改成夜来风雨声」），
  模型自己决定要不要先识别唱词 / 分析谱面，然后把参数填进下面两张表单——
  生成还是你自己点。见下方「AI 助手」
- **混音**：填原始混音路径，一键 delta 混回，出成品并能直接在波形里打开
- **历史**：顶栏「历史」列出所有运行记录（分离 / 改词 / 改旋律 / 混音），
  每条可试听、可在波形里打开。读 `outputs/index.jsonl`，不扫盘

前端是手写的原生 JS，没有 npm 依赖，也不从 CDN 拉资源，所以内网断网可用。
任务是服务端排队执行的，关掉网页不会中断正在跑的任务。

---

## AI 助手

选好区间后，在左侧指令框里说一句话，模型把它翻译成表单参数：

```
「升高三度，唱得更激昂」      → 改旋律 · 整体移调 +3 半音
「改成夜来风雨声花落知多少」  → 改词（原词自动用识别结果补齐）
「把这两句倒过来唱」          → 改旋律 · 音高倒序
「第三根柱子抬两个半音」      → 先分析谱面，再逐个音符槽改
「你觉得该怎么改？」          → 不动表单，直接回答
```

生成仍然由你自己点按钮。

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
| `mix` | 差分混音回原曲 |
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
│   ├── separate.py     分离后端（子进程）
│   ├── mix.py          差分混音
│   ├── pipeline.py     edit_vocals / edit_melody
│   ├── backends/       soulx_svs.py 等
│   ├── gui/            web 界面：app.py（FastAPI）+ jobs.py（子进程队列）+ static/
│   └── cli.py          命令行
├── envs/               每个上游库一个 venv（见 envs/README.md）
├── libs/               上游源码（gitignore，按 libs.lock.json 钉版本）
├── pretrained/         模型权重 42G（gitignore）
├── workers/            在某个 env 内执行的入口脚本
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
.venv/bin/python tests/run_all.py     # 37 项，不需要 pytest / GPU
```

覆盖：音频处理、区间校验、旋律变换、音节分组、后端参数构造。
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

**为什么混音用差分？**
`out = 原曲 + (编辑后人声 − 原始人声)`，区间外逐样本不变，
不用重调人声/伴奏平衡，也不重新引入分离误差。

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
- 编辑期间不改歌词/节奏的对应关系，新词字数应与原词接近。
- 只支持单区间编辑；多区间需要多次调用再自行合并。
- AI 助手只解析不执行，也不校验「改完好不好听」；区间是否选对、当前文件是不是
  分离后的人声，都按人工已确认处理。
