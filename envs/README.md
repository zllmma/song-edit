# envs —— 每个上游库一个独立虚拟环境

**原则：`libs/` 里的上游依赖清单原样使用，`envs/` 只做「建环境 + 安装 + 记录」。**
不在本目录重写版本号，不把上游 requirements 复制过来改，出现冲突时先把结论写进对应 `NOTES.md`。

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

**在仓库根的 `pretrained/`（约 44G，11 个目录，已全部就位）**，由根目录 `models.lock.json`
声明、`scripts/models.py` 管理：

```bash
scripts/models.py            # 状态表：就位情况、大小、软链
scripts/models.py plan       # 缺什么就输出要跑的 sudo + hf download 命令
scripts/models.py link       # 建立软链（可重复执行）
scripts/models.py doctor     # 体检：权限 / 余量 / 悬空软链
```

`pretrained/.gitignore` 是 `*`，所以这 43G **不会进 git**。

仓库里**只有两处软链**，都是为了让上游代码里写死的相对路径能用（`link` 生成，可重复执行）：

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

## 伴奏编辑与结构识别

在仓库根目录运行以下命令安装并检查实测拍点环境。

```bash
bash envs/install.sh beat
python3 scripts/arrange_models.py download beat
bash envs/verify.sh beat
```

智能重编还需安装伴奏生成环境，并使用已获得权重访问权限的账号登录。

```bash
hf auth login
python3 scripts/libs.py sync MIDI-SAG --write
bash envs/install.sh arrange
python3 scripts/arrange_models.py download arrange
bash envs/verify.sh arrange
```

结构识别需要先安装 yingmusic 环境，再运行 `bash scripts/setup-songformer.sh`。
