#!/usr/bin/env bash
# The existing envs/yingmusic torch + muq stack is left untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
hf download ASLP-lab/SongFormer --revision a75880ed1b7375ac71860ec6c4fc9c899cf99515 \
    --include '*.json' --include '*.py' --include 'model.safetensors' --include 'README.md' \
    --local-dir pretrained/SongFormer
echo "8dcabf4ea19973edd51b9e5794004775fa7e8de3ecfa07eb1dbce00f516ce7f7  pretrained/SongFormer/model.safetensors" | sha256sum -c -
hf download facebook/wav2vec2-conformer-rope-large-960h-ft config.json
uv pip install --target envs/yingmusic/.venv/songformer --python envs/yingmusic/.venv/bin/python --no-deps \
  transformers==4.51.1 tokenizers==0.21.1 x-transformers==2.4.14 jaxtyping==0.3.1 wadler-lindig==0.1.8
