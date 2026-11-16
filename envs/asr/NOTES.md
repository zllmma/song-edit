# asr

**上游**：`libs/FireRedASR2S`（包名 `fireredasr2s`，CLI `fireredasr2s-cli`）
**Python**：3.11　**torch**：2.10.0　**GPU**：不固定

## 安装方式

```bash
envs/install.sh asr --dry-run   # 先看解析
envs/install.sh asr
```

内部执行：
1. `uv pip install -r envs/asr/requirements.extra.txt`（补漏声明）
2. `uv pip install -e libs/FireRedASR2S`（依赖来自 pyproject）

## 两份依赖清单的矛盾（重要）

| 来源 | torch | transformers | numpy |
|---|---|---|---|
| `requirements.txt` | 2.1.0+cu118 | 4.51.3 | 1.26.1 |
| `pyproject.toml` | **2.10.0** | **5.1.0** | **2.4.2** |

两者在同一个 commit（`4e7d9aa`）里并存，属于上游没同步。

**选择 pyproject** 的理由：与本机 torch 2.10 + cu128 的现有栈一致，且已在 `yue`
环境验证过这条路能跑；而 cu118 那条路要额外维护 numpy<2 的老栈。

## 补的两个包

`fireredasr2s/` 里有 `import kaldi_native_fbank` 和 `import peft`，
但 pyproject 没声明——只装 editable 会在运行时 ModuleNotFoundError。
所以放了一份 `requirements.extra.txt`，版本对齐上游 `requirements.txt`。

## 模型权重

上游期望 `pretrained_models/` 相对于**库根目录**：

```
libs/FireRedASR2S/pretrained_models/FireRedASR2-AED  ->  pretrained/FireRedASR2-AED
libs/FireRedASR2S/pretrained_models/FireRedVAD       ->  pretrained/FireRedVAD
```

这两个软链由 `scripts/models.py link` 生成（已在 `models.lock.json` 登记）。

**当前只下了 AED 和 VAD**。上游还支持：
- `FireRedLID`（语种识别）
- `FireRedPunc`（标点预测）
- `FireRedASR2-LLM`（LLM 版 ASR）

缺这些时，只能用「AED + VAD」这条路径；`fireredasr2s_cli` 里 `--lid_model_dir`
和 `--punc_model_dir` 是可选开关，需要时再补下载并加进 `models.lock.json`。

## 已知风险

1. `transformers==5.1.0` 是很新的大版本，若与代码里的旧 API 不兼容，
   首个报错点大概率在 `fireredasr2/` 的模型加载处。
2. `torch.load` 读 `model.pth.tar` 时，torch ≥2.6 默认 `weights_only=True`，
   带 pickle 的 checkpoint 需要显式传 `weights_only=False`——上游是否已处理需实测。
3. `kaldi_native_fbank==1.15` 只发布到 cp311 的 wheel（无 cp312），
   这就是本 env 用 3.11 而不是 3.12 的原因——宁可换 Python 也不改上游版本号。

## 真实推理验证（2026-11-16）

```bash
cd libs/FireRedASR2S
CUDA_VISIBLE_DEVICES=2 ../../envs/asr/.venv/bin/fireredasr2s-cli \
  --wav_paths assets/hello_zh.wav --outdir /tmp/asr_out \
  --enable_vad 0 --enable_lid 0 --enable_punc 0
```

结果（2.32s 音频，RTF 0.249）：

```
text: 你好世界   confidence: 0.971
逐字时间戳: 你 0.42-0.66 | 好 0.66-1.10 | 世 1.10-1.34 | 界 1.34-2.04
```

**这个逐字时间戳正好补上流水线缺的对齐能力**——之前区间是用户手填的，
以后可以用 ASR 自动把歌词行对齐到秒级。

模型 4396 MB（float32），加载约 12s。

## 安装耗时与一个小坑

首次安装用了 **24 分钟**，其中约 6G 是白下的：
`requirements.extra.txt` 先装时，`peft` 把 torch 拉到了最新 2.15.0，
随后 editable 安装又按 pyproject 降回 2.10.0。

已修：`envs/common.sh` 的 `install_deps` 改成**先 editable、后补充清单**，
新环境不会再重复下载。

## 待验证

- [x] `--dry-run` 通过
- [x] torch 2.10.0+cu128，CUDA 可用，RTX 3090
- [x] smoke imports 全过（含 kaldi_native_fbank / peft）
- [x] 真识别成功，带逐字时间戳
- [ ] 加 VAD / LID / Punc（需补下 FireRedLID、FireRedPunc 权重）
