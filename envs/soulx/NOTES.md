# soulx

**上游**：`libs/SoulX-Singer`
**Python**：3.10　**torch**：2.2.0（上游自钉）　**GPU**：1

## 安装方式

```bash
envs/install.sh soulx --dry-run   # 先看冲突，这个 env 风险最高
envs/install.sh soulx
```

## 编译相关（重点）

上游清单里 **`sageattention==1.0.6`、`pyworld==0.3.5` 需要本地编译**。
本机 `nvcc` 不在 PATH，`CUDA_HOME` 也没设，所以 `env.conf` 里 `NEEDS_CUDA_BUILD=1`，
install.sh 会自动导出：

```
CUDA_HOME=/usr/local/cuda-12.8
PATH=$CUDA_HOME/bin:$PATH
TORCH_CUDA_ARCH_LIST=8.6
```

不设这些会直接报 "No CUDA toolchain found"，或者更糟——静默装成 CPU 版。

## 已知风险（安装前必读）

1. **`torchcodec==0.10.0`：能装上，但 import 直接崩 —— 已实测。**
   ```
   ImportError: cannot import name 'register_fake' from 'torch.library'
   ```
   torchcodec 0.10 要求 torch ≥ 2.4，与上游钉的 2.2.0 不兼容。
   元数据层不报错（`Requires-Dist: torch` 没卡下限），所以 resolver 拦不住。
   **当前无害**：`SoulX-Singer` 全库没有一处 `import torchcodec`，
   音频读取走 `torchaudio.load`（2.2 仍有该 API）；transformers 4.41 也还没有
   `is_torchcodec_available()` 这个钩子，不会被误判。
   若将来接入 HF 音频管线而踩到，处理方式：`uv pip uninstall torchcodec`
   或在 `REQ_DROP_PATTERNS` 加 `^torchcodec`。**不要**为了它把 torch 升上去。
2. `nemo_toolkit==2.6.1` 依赖极重（会带进 lightning、hydra、megatron 系），
   安装时间长、体积大。如果只做 SVC 不走 ASR，评估能否剔除。
3. `numpy<2.0.0` —— 与其它 env 不共享任何 C 扩展，不要试图复用 wheel cache 里的 numpy 2 包。
4. `funasr==1.3.0` + `modelscope` 会在首次运行时联网下载模型，注意别下到仓库里
   （`HF_HOME` / `MODELSCOPE_CACHE` 需指向仓库外）。

## dry-run 结果（2026-11-16）

`envs/install.sh soulx --dry-run` **通过**，共 177 个包。关键解析版本：

```
torch==2.2.0  torchaudio==2.2.0  torchcodec==0.10.0
transformers==4.41.2  numpy==1.26.4  scipy==1.15.3
sageattention==1.0.6  pyworld==0.3.5  nemo-toolkit==2.6.1
funasr==1.3.0  gradio==6.3.0  modelscope==1.40.3
```

note: `modelscope` 上游未钉版本，被 funasr/nemo 带到了 1.40.3；
`gradio` 是 6.3.0（上游钉的），本 env 不需要 webui，将来可考虑剔除。

## 待验证

- [x] `--dry-run` 通过（torchcodec 未报冲突）
- [x] torch 2.2.0+cu121 可用，见到 RTX 3090 / 23G
- [x] `sageattention` 编译成功（1.0.6）、`pyworld` 0.3.5 导入正常
- [x] `nemo_toolkit` 2.6.1 可用（**注意导入名是 `nemo`，不是 `nemo_toolkit`**）
- [x] `funasr` 1.3.0 / `librosa` 0.11.0 / `soundfile` 0.13.1 导入正常
- [x] 权重实际加载并推理成功（见下）
- [ ] 显存峰值实测（本次与其它任务共用 GPU 1，未单独采样）

## 真实推理验证（2026-11-16）

权重在 **`/data/local/models/soulxsinger/`**（不在仓库里），用上游自带的 SVC 示例跑通：

```bash
cd libs/SoulX-Singer
PYTHONPATH=. ../../envs/run.sh soulx python -m cli.inference_svc \
  --device cuda \
  --model_path /data/local/models/soulxsinger/model-svc.pt \
  --config soulxsinger/config/soulxsinger.yaml \
  --prompt_wav_path example/audio/zh_prompt.mp3 \
  --target_wav_path example/audio/music.mp3 \
  --prompt_f0_path example/audio/zh_prompt_f0.npy \
  --target_f0_path example/audio/music_f0.npy \
  --save_dir /data/local/tmp/soulx_test --auto_shift --pitch_shift 0 --fp16
```

结果：`Model parameters: 698.3 M`，FP16，4 段共 **16s** 推理完，
产出 `/data/local/tmp/soulx_test/generated.wav`（51.5s / 24kHz / 单声道 / peak 0.45）。

无报错。`--fp16` 下 mel 仍保持 FP32，属于上游设计，正常。

## 安装状态

2026-11-16 由用户安装完成：`.venv` 5.9G，`requirements.lock.txt` 已生成。

---

## SVS（改旋律）实测记录（2026-11-17）

`libs/SoulX-Singer/cli/inference.py` 已封装为 `src/song_edit/backends/soulx_svs.py`，
对外入口是 `song-edit melody`。

### 谱（metadata）从哪来

不是手填的，`preprocess.pipeline` 一次生成：

```
音频 ──rmvpe──→ 逐帧 f0
     ──rosvot──→ 音符（MIDI 音高 + 时长）
     ──paraformer / parakeet──→ 歌词
     ──g2p_transform()──→ 带声调音素
```

### 三种粒度（同一段 13.52s 实测）

| 粒度 | 数量 | 用途 |
|---|---|---|
| 总 token | 36 | 含 7 个 `<SP>` 静音 |
| **发声 token（音符槽）** | **29** | **改旋律的可编辑单位** |
| 音节 | 25 | 等于歌词字数 |

`note_type == 3` 是同一音节内的延续音（melisma），例如「愿」= `59 → 61`。
这段里有 4 个音节带转音：愿 / 你 / 的 / 开。

### 结论 1：prompt 必须用独立段

固定 target 谱（把「愿」的两个槽写成 59→61 / 59→59 / 59→72），只换 prompt：

| prompt | 写入 | 槽1 实测 | 槽2 实测 |
|---|---|---|---|
| 自引用 | 59 → 61 | 57.7 | 61.1 |
| 自引用 | **59 → 59** | 57.7 | **61.1** ← 抹不平 |
| 自引用 | **59 → 72** | 57.8 | **61.1** ← 没反应 |
| 独立 | 59 → 61 | 58.9 | 61.1 |
| 独立 | **59 → 59** | 58.9 | **59.0** ← 真的平了 |
| 独立 | **59 → 72** | 59.1 | 60.2 |

自引用 prompt 会把**局部**旋律细节复制回来；但整段旋律全改时，prompt 影响不了
（早期用错这个结论，因为只做了全局改动实验）。

所以 `edit_melody` 默认从同一人声里自动挑一段**与编辑区间不重叠**的参考
（默认距区间 20s 外），`--prompt-wav` 可覆盖。

### 结论 2：单槽大跳会被平滑

写 +13 半音只出来 +1.1。不是被忽略，是模型的音高惯性——0.3 秒的槽里不允许突变。
`--max-jump`（默认 7 半音）会对超限的槽告警。

### 结论 3：输出 24kHz

SVS 固定输出 24kHz 单声道，拼接前必须重采样。
曾因此触发一个 bug：`replace_region` 未先统一采样率，把 24k 的 324k 样本
和 44.1k 的 596k 槽位相比，误判成「生成片段短了 46%」。已修并加回归测试。

### 上游两个坑

1. `example/infer.sh` 里的 `control=score` 只是 shell 变量，**从没传给 CLI**，
   实际跑的是默认 `melody`。要用 score 必须显式加 `--control score`。
2. `--auto_shift` 会按 prompt 与 target 的 F0 中位数整体移调，
   会**抵消**我们写进谱里的音高改动。改旋律时不要开。
