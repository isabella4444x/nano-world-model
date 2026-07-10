import os
from pathlib import Path

import torch
import torch.nn as nn

torch.hub._validate_not_a_forked_repo = lambda a, b, c: True

NANO_ROOT = Path(os.environ.get("NANO_WORLD_MODEL_ROOT", "/root/nano-world-model"))
PRETRAINED_CKPT_DIR = Path(
    os.environ.get("NANO_PRETRAINED_CKPT_DIR", str(NANO_ROOT / "pretrained_ckpts"))
)
TORCH_HUB_DIR = PRETRAINED_CKPT_DIR / "torch_hub"


def _dinov2_weight_candidates(name):
    candidates = [f"{name}_pretrain.pth"]
    if name.endswith("_reg"):
        candidates.append(f"{name}4_pretrain.pth")
    return candidates


def _find_pretrained_weight(name):
    if not PRETRAINED_CKPT_DIR.exists():
        return None
    for filename in _dinov2_weight_candidates(name):
        direct_paths = [
            PRETRAINED_CKPT_DIR / filename,
            PRETRAINED_CKPT_DIR / "torch_hub" / "checkpoints" / filename,
            PRETRAINED_CKPT_DIR / "dinov2" / filename,
        ]
        for path in direct_paths:
            if path.is_file():
                return path
        matches = list(PRETRAINED_CKPT_DIR.rglob(filename))
        if matches:
            return matches[0]
    return None


def _load_dinov2(name):
    # Keep all torch.hub downloads and checkpoint lookups inside nano-world-model.
    TORCH_HUB_DIR.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(TORCH_HUB_DIR))

    local_repo = Path(
        os.environ.get("DINOV2_REPO", str(NANO_ROOT / "third_party" / "dinov2"))
    )
    local_weight = _find_pretrained_weight(name)
    kwargs = {"weights": str(local_weight)} if local_weight is not None else {}

    if local_repo.joinpath("hubconf.py").exists():
        return torch.hub.load(str(local_repo), name, source="local", **kwargs)
    return torch.hub.load("facebookresearch/dinov2", name, **kwargs)


class DinoV2Encoder(nn.Module):
    def __init__(self, name, feature_key):
        super().__init__()
        self.name = name
        self.base_model = _load_dinov2(name)
        self.feature_key = feature_key
        self.emb_dim = self.base_model.num_features
        if feature_key == "x_norm_patchtokens":
            self.latent_ndim = 2
        elif feature_key == "x_norm_clstoken":
            self.latent_ndim = 1
        else:
            raise ValueError(f"Invalid feature key: {feature_key}")

        self.patch_size = self.base_model.patch_size

    def forward(self, x):
        emb = self.base_model.forward_features(x)[self.feature_key]
        if self.latent_ndim == 1:
            emb = emb.unsqueeze(1)  # dummy patch dim
        return emb
