# seedvc

**上游**：`libs/seed-vc`
**Python**：3.10　**torch**：2.4.0（上游自钉）　**GPU**：不固定（与其它 env 错峰）

## 安装方式

```bash
envs/install.sh seedvc --dry-run
envs/install.sh seedvc
```

## 唯一的一处剔除（必须记录）

`libs/seed-vc/requirements.txt` 第 1-3 行：

```
torch --pre --index-url https://download.pytorch.org/whl/nightly/cu126
torchvision --pre --index-url https://download.pytorch.org/whl/nightly/cu126
torchaudio --pre --index-url https://download.pytorch.org/whl/nightly/cu126
```

而第 5-7 行又钉死 `torch==2.4.0` / `torchvision==0.19.0` / `torchaudio==2.4.0`。
**两者矛盾**：nightly 源里没有 2.4.0 稳定版，按原样装会拉到 nightly 或直接解析失败。

处理方式最小化：只剔除这 3 行 `--pre/--index-url` 指令，**版本约束一行不动**。
剔除以正则可审计的形式写在 `env.conf` 的 `REQ_DROP_PATTERNS` 里，
生成的 `requirements.effective.txt` 可 diff 复核。

## 已知风险

1. **`torchaudio` 2.4 的 `torchaudio.load` 仍然可用**（2.9 起才迁 TorchCodec），
   所以这个 env 反而不需要改音频 I/O 代码。升级 torch 时要重新评估。
2. `resemblyzer`（未钉版本）依赖旧 numpy API，需配合清单里的 `numpy==1.26.4`。
3. `modelscope==1.18.1`、`funasr==1.1.5` 首次运行会联网下载模型，
   确保 `MODELSCOPE_CACHE` 指向仓库外。
4. `descript-audio-codec==1.0.0` 自带编译扩展，若装的是 sdists 会触发本地编译，
   此时同样需要 `CUDA_HOME`（本 env `NEEDS_CUDA_BUILD=0`，如遇失败改成 1）。
5. 上游另有一份 `conda-nix-vc-py310.yaml`，若 `requirements.txt` 装不干净，
   可对照它补系统依赖 —— 它也是选 3.10 的依据。

## dry-run 结果（2026-11-16）

`--dry-run` **通过**，共 173 个包，版本与上游清单完全一致（剔除 nightly 三行后无副作用）：

```
torch==2.4.0  torchaudio==2.4.0  torchvision==0.19.0
transformers==4.46.3  numpy==1.26.4  scipy==1.13.1  soundfile==0.12.1
gradio==5.23.0  funasr==1.1.5  modelscope==1.18.1
```

说明剔除规则命中的确实只有那 3 行 `--index-url` 指令，没有连带删掉任何约束。

## 待验证

- [x] `--dry-run` 通过
- [ ] `envs/run.sh seedvc python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`
- [ ] `libs/seed-vc/campplus_cn_common.bin` 能加载
- [ ] 单次推理显存峰值 < 24G（seed-vc 通常很小）
