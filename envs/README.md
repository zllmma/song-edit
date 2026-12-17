# envs —— 每个上游库一个独立虚拟环境

完整安装上游库时沿用上游清单。只调用部分推理接口时，在对应环境下记录直接依赖、版本锁及兼容性说明。

## 为什么这样分

四个上游库的 torch 主版本两两互斥（2.2 / 2.4 / 2.6 / 2.10），一个 venv 装不下。
Python 版本诉求也不同（torch 2.2 时代的老包在 3.12 上基本没有可用的 wheel）。

它们同时还有**顶层包名冲突**：`seed-vc` 占着 `modules/`、`data/`、`configs/`，`YuE` 和
`YingMusic` 都叫 `src/`。所以**永远不要把上游 `pip install .` 进同一个环境**，
调用一律走「worker 进程 + 各自 sys.path 注入」。

## 环境一览

| env | 上游 | Python | torch | transformers | 特点 |
|---|---|---|---|---|---|
| `yue` | `libs/YuE` | 3.12 | **2.10.0** | 4.57.6 | 上游用 pyproject，editable 安装 |
| `soulx` | `libs/SoulX-Singer` | 3.10 | **2.2.0** | 4.41.2 | **需编译**（sageattention/pyworld） |
| `yingmusic` | `libs/YingMusic-Singer-Plus` | 3.10 | **2.6.0** | 4.57.6 | 老包多，3.10 才稳 |
| `seedvc` | `libs/seed-vc` | 3.10 | **2.4.0** | 4.46.3 | 剔除 3 行 nightly 源 |
| `asr` | `libs/FireRedASR2S` | **3.11** | **2.10.0** | **5.1.0** | pyproject 与 requirements 矛盾，取 pyproject；补 2 个漏声明包 |
| `separate` | `demucs` + `basic-pitch` | 3.10 | **2.6.0** | — | `htdemucs_6s` 多轨乐器分离 + ONNX 非人声转 MIDI |
| `stars` | `libs/huawei_beautify_project` | 3.10 | **2.1.0+cu118** | 4.51.3 | 歌声美化（RMVPE / 技巧检测 / FireRedVAD / NSF-HiFiGAN，一并复用 VAD） |
| `beat` | Beat This! + madmom | 3.10 | 2.6.0 | — | 拍点与强拍 |
| `arrange` | `libs/MIDI-SAG` | 3.10 | 2.6.0 | 4.47.1 | 人声转 MIDI、配和弦、重编 |
| `sa3` | `libs/stable-audio-3` | 3.10 | 2.6.0 | 5.20.2 | 两档伴奏风格润色 |

## 伴奏编辑与结构识别

以下命令在仓库根目录执行。验证平台为 Linux x86_64、Python 3.10、PyTorch 2.6.0 cu124 和 RTX 3090。需要 Git、curl、uv（含 uvx，验证版本 0.13.7）、hf、C 编译器和 Python 开发头文件。生成和结构识别需要 CUDA。分轨和乐器 MIDI 沿用工作台的 `yingmusic`、`separate` 环境和对应权重。

### 安装伴奏编辑

使用有访问权限的账号，先在 [Stable Audio Open](https://huggingface.co/stabilityai/stable-audio-open-1.0)、[Small Music](https://huggingface.co/stabilityai/stable-audio-3-small-music)、[Medium](https://huggingface.co/stabilityai/stable-audio-3-medium) 仓库按需申请访问并登录。下载阶段还需访问 GitHub、Google Drive 和 JKU。仅模型文件约 19 GiB，另需为虚拟环境和下载缓存预留空间。

```bash
hf auth login
python3 scripts/libs.py sync MIDI-SAG stable-audio-3 --write
bash envs/install-all.sh beat arrange sa3
python3 scripts/arrange_models.py download
```

- 只需拍点时，运行 `bash envs/install.sh beat` 和 `python3 scripts/arrange_models.py download beat` 即可。清唱自动配器再润色需要全部三个环境。
- `requirements.txt` 声明推理依赖，安装时用同目录的 `requirements.lock.txt` 约束间接依赖。拍点环境的 `uv.toml` 为 madmom 单独提供编译依赖。伴奏生成使用固定提交的 diffusers 分支。
- 润色进程从锁定的源码目录导入推理接口。上游完整包声明 torch 2.7.1，本项目单独验证了 torch 2.6.0 下的推理路径。无需安装上游 Web UI 或训练依赖。
- `arrange-models.lock.json` 记录来源、文件名与 SHA-256。拍点权重位于 `pretrained/beat_this/`，和弦模型位于 `libs/MIDI-SAG/GAME/GAME-1.0-medium/`，生成权重位于 `pretrained/{midi_sag,stable_audio_open_1}/`，润色权重位于 `pretrained/stable_audio_3/`。两档润色共享 `small-music/t5gemma-b-b-ul2/` 文本编码器。
- 下载脚本跳过已校验的文件。若校验失败，先移走报错文件再重试。离线部署可按清单从已授权机器复制上述文件及锁定版本的源码，在目标机执行下方检查。
- 已有 `.venv` 软链接时，安装器会阻止直接改写链接目标。若要改用独立环境，先确认路径是软链接，再移走链接并重新安装。普通目录使用 `--force` 会删除原环境。

### 安装结构识别

先装好 `yingmusic`，再运行 `bash scripts/setup-songformer.sh`。脚本校验主权重，把专用 Python 依赖放在 `envs/yingmusic/.venv/songformer/`。安装和启动工作台时保持相同的 Hugging Face 缓存目录，供离线推理读取编码器配置。

### 验证

```bash
python3 scripts/libs.py status MIDI-SAG stable-audio-3
bash envs/verify.sh beat arrange sa3
python3 scripts/arrange_models.py check
```

三项检查分别验证源码提交、Python 导入与权重内容。检查输出中还应能看到预期 GPU。安装后可用一段有明显节奏的清唱，在「伴奏编辑」里依次运行拍点检测、配和弦、智能重编和伴奏风格润色。在「修复结果」检查乐器轨及 MIDI，并切换历史版本确认恢复。

## 能力 → 环境 → 上游库

| 能力 | 环境 | 上游 | 入口 |
|---|---|---|---|
| 改词（保旋律） | `yingmusic` | `libs/YingMusic-Singer-Plus` | `src/song_edit/yingmusic.py` |
| 改旋律（保歌词） | `soulx` | `libs/SoulX-Singer`（SVS） | `src/song_edit/backends/soulx_svs.py` |
| 人声/伴奏分离 | `yingmusic` | `libs/YingMusic-Singer-Plus`（MelBandRoformer） | `src/song_edit/separate.py` |
| 多轨乐器分离（默认） | `yingmusic` | `BS-RoFormer-SW`（复用 MSST，6 轨） | `src/song_edit/separate.py` / `workers/separate_bsroformer.py` |
| 多轨乐器分离（回退）& MIDI | `separate` | `demucs` (`htdemucs_6s`) + `basic-pitch` | `src/song_edit/separate.py` / `stem_midi.py` |
| 歌声美化（检错 / 修复 / 选区技巧） | `stars` | `libs/huawei_beautify_project` | `src/song_edit/beautify.py` |
| 词级对齐 / 识别 | `asr` | `libs/FireRedASR2S` | `src/song_edit/asr.py` |
| 音乐生成（待接） | `yue`（未装） | `libs/YuE` | — |
| 音色转换（待接） | `seedvc` | `libs/seed-vc` | — |


## 模型权重放哪

基础模型放在仓库根目录的 `pretrained/`，由 `models.lock.json` 和 `scripts/models.py` 管理。伴奏模型另见[伴奏编辑与结构识别](#伴奏编辑与结构识别)。

```bash
scripts/models.py            # 状态表：就位情况、大小、软链
scripts/models.py plan       # 缺什么就输出要跑的 sudo + hf download 命令
scripts/models.py link       # 建立软链（可重复执行）
scripts/models.py doctor     # 体检：权限 / 余量 / 悬空软链
```

根目录的 `.gitignore` 排除 `pretrained/` 和 `libs/`。

`link` 为上游代码所需的相对路径创建软链接。

```
libs/SoulX-Singer/pretrained_models/SoulX-Singer -> pretrained/SoulX-Singer
libs/SoulX-Singer/pretrained_models/soulx-singer -> pretrained/SoulX-Singer   # 上游大小写不一致
libs/YingMusic-Singer-Plus/ckpts                 -> pretrained/YingMusic-Singer-Plus/ckpts
```

其余模型不需要软链——代码里用 `$MODELS_ROOT`（`envs/common.sh` 里定义为 `$REPO_ROOT/pretrained`）
或直接传绝对路径即可。**不要**再建 `libs/pretrained/`：模型已经在仓库根，多一层同名目录只会让人困惑。

| 模型 | 路径 | 体积 |
|---|---|---|
| soulx | `pretrained/SoulX-Singer` | 8.5G |
| yingmusic | `pretrained/YingMusic-Singer-Plus` | 12.2G |
| yue2-3b / yue2-vae / yue2-lora-inst / yue2-tokenizer | `pretrained/YuE2-*`、`pretrained/yue2-*` | 10.9G |
| sheetsage2 / mert-v2 / qwen3-aligner | `pretrained/<名>` | 4.3G |
| soulx-preprocess | `pretrained/SoulX-Singer-Preprocess` | 6.4G |
| firered-asr / firered-vad | `pretrained/FireRedASR2-AED`、`pretrained/FireRedVAD` | 4.4G |
| bs-roformer-sw | `pretrained/BS-RoFormer-SW` | 0.7G |

想让权重脱离仓库（避免 `rm -rf` 仓库时一起消失），把 `models.lock.json` 里各模型的
`path` 改成 `/data/local/models/<名字>` 再 `download` + `link` 即可；
脚本对相对/绝对路径一视同仁。

## 用法

```bash
# 单个 env：建 venv + 装上游依赖 + 生成 lock
envs/install.sh yue

# 只解析依赖，不下载（推荐先跑这个看冲突）
envs/install.sh soulx --dry-run

# 全部（失败不中断，最后汇总）
envs/install-all.sh

# 用某个 env 跑东西（会自动按 DEFAULT_GPU 绑卡）
envs/run.sh soulx python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
envs/run.sh soulx --gpu 2 python workers/soulx.py
```

## 目录约定

```
envs/
├── common.sh            # 共享函数：建 venv / 装依赖 / 编译环境 / 绑卡
├── install.sh           # 通用安装入口 <env>
├── install-all.sh       # 批量
├── run.sh               # 通用执行入口 <env> [--gpu N] <cmd>
├── <env>/env.conf       # 声明式配置（Python 版本、清单路径、剔除规则、默认卡）
├── <env>/NOTES.md       # 已知风险与验收记录
├── <env>/.venv/         # 虚拟环境（gitignore）
└── <env>/requirements.lock.txt  # 安装后冻结，入库
```

生成物说明：

- `requirements.effective.txt` —— 由 install.sh 拼装上游清单后生成，**可重建**，不入库。
- `requirements.lock.txt` —— `uv pip freeze` 的完整结果，**入库**，是复现的真相。

Python 来源：`3.12` 用 uv 托管的 `~/.local/share/uv/python/cpython-3.12.14`；
`3.10` 目前落到系统 `/usr/bin/python3.10`（3.10.12）。若要完全可复现，
可以 `uv python install 3.10` 换成托管版本，venv 用 `--force` 重建即可。

注意：`--dry-run` 只跳过「装包」和「freeze」，**仍会创建空 venv**
（`uv pip install --python` 需要一个解释器作目标）。所以第一次 dry-run 之后
看到四个 80K 的空 venv 是正常的。

## 加一个新 env

```bash
mkdir envs/<name> && cp envs/yue/env.conf envs/<name>/env.conf   # 改 PYTHON_VERSION / REQ_FILES
envs/install.sh <name> --dry-run    # 先看冲突
envs/install.sh <name>
```

## 注意

`/data/local` 当前只剩约 110G。四个 env 的 torch 版本互不相同，**无法跨 env 硬链接共享**，
预计占 15–25G。装之前先 `df -h /data/local` 确认。
