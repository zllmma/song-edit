"""Run the pinned ASLP-lab/SongFormer checkpoint offline using its own postprocessing."""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
weights = ROOT / "pretrained/SongFormer"
os.environ["SONGFORMER_LOCAL_DIR"] = str(weights)
os.environ["HF_HUB_OFFLINE"] = "1"
# The upstream evaluation-only method imports msaf at module scope. Defer that
# import in an isolated copy; the inference path and the checkpoint stay intact.
sandbox = tempfile.TemporaryDirectory(prefix="songformer-")
code = Path(sandbox.name)
for path in weights.rglob("*.py"):
    dest = code / path.relative_to(weights)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, dest)
p = code / "model.py"
p.write_text(
    p.read_text()
    .replace("from msaf.eval import compute_results", "")
    .replace(
        "        result = compute_results(",
        "        from msaf.eval import compute_results\n        result = compute_results(",
    )
)
sys.path[:0] = [str(ROOT / "envs/yingmusic/.venv/songformer"), str(code)]
import modeling_songformer as backend
import torch
from modeling_songformer import SongFormerConfig, SongFormerModel
from safetensors.torch import load_file

postprocess = backend.postprocess_functional_structure


def check_logits(logits, config):
    for name, values in logits.items():
        if torch.isnan(values).any():
            raise ValueError(f"Invalid {name} in retained output")
    return postprocess(logits, config)


backend.postprocess_functional_structure = check_logits

torch.manual_seed(42)
model = SongFormerModel(
    SongFormerConfig.from_pretrained(weights, local_files_only=True)
)
print("initialized", sum(p.numel() for p in model.parameters()), flush=True)
state = load_file(weights / "model.safetensors")
model.load_state_dict(state, strict=True)
del state
model.cuda().eval()


@torch.inference_mode()
def predict(path):
    # Upstream drops padded frames before check_logits.
    return model(str(path))


if __name__ == "__main__":
    print(
        json.dumps({"segments": predict(sys.argv[1])}, default=float, allow_nan=False)
    )
