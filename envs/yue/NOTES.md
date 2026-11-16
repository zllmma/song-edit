# yue

**上游**：`libs/YuE`（包名 `yue2-infer`，CLI `yue2`）
**Python**：3.12　**torch**：2.10.0（上游自钉）　**GPU**：0

## 安装方式

上游没有 `requirements.txt`，依赖全在 `pyproject.toml`：

```bash
envs/install.sh yue      # 内部执行 uv pip install -e libs/YuE
```

editable 安装会在 `libs/YuE` 里留下 `*.egg-info`，已被 `libs/.gitignore` 忽略。

## 取舍记录

- 上游 `requires-python >=3.10`，选 3.12 是因为主仓 `.venv` 也是 3.12，且 torch 2.10 完整支持。
- **不装 `fast` extra**（vllm 0.19 + triton 3.6）。vllm 会独占显存且和推理路径耦合，
  真要提速再单开一个 env，不要塞进这个。
- **不装 `xpu` extra**（本机是 NVIDIA）。
- `cuda` extra 的 `torch==2.10.0` 与基础依赖重复，所以只用基础安装。

## dry-run 结果（2026-11-16）

`--dry-run` **通过**。关键发现：**PyPI 默认的 `torch==2.10.0` 自带的就是 CUDA 12.8**
（`nvidia-*-cu12==12.8.x` 一整套），所以本 env 天然满足 cu128，无需额外 index。

```
torch==2.10.0  triton==3.6.0  transformers==4.57.6  numpy==2.2.6
safetensors==0.7.0  soundfile==0.13.1  tiktoken==0.12.0
nvidia-cuda-runtime-cu12==12.8.90  nvidia-cudnn-cu12==9.10.2.21
```

## 待验证

- [ ] `CUDA_VISIBLE_DEVICES=0 envs/run.sh yue yue2 --help` 能起来
- [ ] `envs/run.sh yue python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`
- [ ] PyPI 默认 torch wheel 自带的 CUDA 版本（预期 cu126 或 cu128，都兼容本机驱动 570）
- [ ] LoRA 权重（`YuE2-instrumental-cot-full-loras`、`yue2-mothersuperior-realaudio-tokenizer`）
      能正常加载（bf16，sm_86 支持）
      —— **注意：这些权重目前不在 `/data/local/models/` 下，需要先下载**
