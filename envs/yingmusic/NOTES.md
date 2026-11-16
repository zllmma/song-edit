# yingmusic

**上游**：`libs/YingMusic-Singer-Plus`
**Python**：3.10　**torch**：2.6.0（上游自钉）　**GPU**：2

## 安装方式

```bash
envs/install.sh yingmusic --dry-run
envs/install.sh yingmusic
```

## 为什么是 3.10

`requirements.txt` 里有相当多老包，3.12 上基本没有可用 wheel：

`descript-audiotools==0.7.2`、`nnaudio==0.3.3`、`julius==0.2.7`、`sox==1.5.0`、
`rapidfuzz==2.13.7`、`pylance==0.23.2`、`prefigure==0.0.10`、`argbind==0.3.9`。

## 已知风险

1. **`gradio` 未钉版本**（清单第 91 行）。会拉到最新 6.x，体积大且和 5.x API 不兼容。
   本 env 不需要 webui，若安装拖慢，可在 `REQ_DROP_PATTERNS` 加 `^gradio`。
2. `sox==1.5.0` 是 Python 绑定，需要系统 `libsox`；不在的话 import 时才报错，
   编译期看不出来。
3. `protobuf` 未钉版本，容易被其它包连带升级。
4. **`torchcodec==0.10.0`：装上了，但 import 直接崩 —— 已实测。**
   ```
   RuntimeError: Could not load libtorchcodec.
   ```
   根因不是 torch 版本，而是 **FFmpeg 太旧**：torchcodec 0.10 的 `.so` 明确依赖
   `libavcodec.so.62 / libavutil.so.60 / libavformat.so.62 / libavdevice.so.62 /
   libavfilter.so.11 / libswscale.so.9 / libswresample.so.6`（FFmpeg **6.x**），
   而本机 `/usr/lib/x86_64-linux-gnu` 只有 **FFmpeg 4.4**（soname 58/56）。`ldd` 可复核。
   **当前有隐患**：`transformers 4.57.6` 的 `is_torchcodec_available()` 会因
   `find_spec` 成功而返回 **True**，进而让 HF 音频/视频管线优先走 torchcodec 然后炸。
   本库自身不受影响（`YingMusicSinger.py` 直接用 `torchaudio.load`），
   所以**只有在接入 transformers 音频管线时才需要处理**：
   - 轻量方案：`uv pip uninstall torchcodec`，让 transformers 回退 torchvision/soundfile；
   - 彻底方案：装 FFmpeg 6 的运行时库（但会牵动系统包，不建议）。
   已在 `env.conf` 的 `SMOKE_IMPORTS` 里排除它，CI 不会被这个已知问题卡住。
5. 上游还有 `packages.txt`（系统级 apt 包），若报缺 `.so`，对照它补装。

## dry-run 结果（2026-11-16）

**通过**，共 258 个包（四个 env 里最大）。关键解析版本：

```
torch==2.6.0  torchaudio==2.6.0  torchvision==0.21.0  torchcodec==0.10.0
transformers==4.57.6  numpy==2.2.6  scipy==1.15.3
lightning==2.6.1  gradio==6.17.3  modelscope==1.32.0
```

两点值得注意：

- `numpy` 上游未钉，解析到 **2.2.6**（torch 2.6 支持 numpy 2，OK）。
  这意味着本 env 与 `soulx` / `seedvc`（都是 numpy 1.26.4）**不共享 C 扩展**。
- `gradio` 未钉 → 拉到 **6.17.3**，如预判。这个 env 不需要 webui，
  若安装体积/时间成问题，可在 `REQ_DROP_PATTERNS` 加 `^gradio`。

## 待验证

- [x] `--dry-run` 通过
- [x] torch 2.6.0+cu124 可用，见到 RTX 3090 / 23G
- [x] `dac`（descript-audio-codec）、`torchcrepe`、`vocos`、`peft`、`lightning` 导入正常
- [x] 权重实际加载并推理成功（见下）
- [x] 显存峰值 **6461 MiB**（GPU 2，采样间隔 3s）

## 真实推理验证（2026-11-16）

权重在 **`/data/local/models/yingmusic/`**（不在仓库里），用上游自带的 sing-edit 示例跑通：

```bash
cd libs/YingMusic-Singer-Plus
PYTHONPATH=. ../../envs/run.sh yingmusic python inference_mp.py \
  --input_type jsonl --input_path /data/local/tmp/ying_test/input.jsonl \
  --output_dir /data/local/tmp/ying_test/out \
  --ckpt_path /data/local/models/yingmusic --num_gpus 1
```

输入用官方示例 `examples/hf_space/lyric_edit/SingEdit_ZH_02.wav` + `infer_api.py` 文档里的
原词/改词对。

结果：`Loading weights from local directory`，1 条样本 **4.1s** 出结果，
产出 `/data/local/tmp/ying_test/out/zh02_smoke.wav`（14.5s / 44.1kHz / 立体声 / peak 0.49）。

### 运行期观察到的兼容性 warning（均不致命）

| 现象 | 说明 |
|---|---|
| `torch.cuda.amp.autocast` is deprecated | 上游代码用了旧 API，torch 2.6 仅警告 |
| `torch.backends.cuda.sdp_kernel()` is deprecated | 同上，属上游 `f5_tts` 老代码 |
| `No module named 'flash_attn'` | 未安装，自动关闭 Flash Attention，可接受 |
| onnxruntime `CUDAExecutionProvider` 不可用 | 回退 CPU 跑 g2p 的 poly_bert，稍慢但正常 |

后两条如果将来要提速，是明确的优化点（装 flash-attn / onnxruntime-gpu）。

## 安装状态

2026-11-16 由用户安装完成：`.venv` 6.7G，`requirements.lock.txt` 已生成。
