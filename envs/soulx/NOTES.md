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
