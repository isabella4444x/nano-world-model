from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class PatchFeatures:
    features: np.ndarray  # [T, Gh, Gw, D]
    image_sizes: list[tuple[int, int]]  # [(width, height)]


class DinoV2PatchEncoder:
    """Extract normalized DINOv2 patch tokens without the CLS token.

    This deliberately mirrors NanoWM's WebDINOLatentCodec representation, but
    retains the patch grid needed for semantic entity sampling.
    """

    def __init__(self, model_name: str = "facebook/dinov2-small", device: str = "cpu"):
        try:
            import torch
            from transformers import AutoImageProcessor, Dinov2Model
        except ImportError as exc:  # optional heavyweight path
            raise ImportError("Install with `pip install -e '.[dino]'`") from exc
        self.torch = torch
        self.device = torch.device(device)
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = Dinov2Model.from_pretrained(model_name).eval().to(self.device)

    def encode(self, images: Sequence[object]) -> PatchFeatures:
        sizes = [tuple(image.size) for image in images]
        batch = self.processor(images=list(images), return_tensors="pt")
        pixel_values = batch["pixel_values"].to(self.device)
        with self.torch.no_grad():
            tokens = self.model(pixel_values=pixel_values).last_hidden_state[:, 1:]
            tokens = self.torch.nn.functional.normalize(tokens.float(), dim=-1)
        patch = int(self.model.config.patch_size)
        gh, gw = pixel_values.shape[-2] // patch, pixel_values.shape[-1] // patch
        if gh * gw != tokens.shape[1]:
            raise RuntimeError(f"DINO token/grid mismatch: {tokens.shape[1]} vs {gh}x{gw}")
        features = tokens.reshape(len(images), gh, gw, -1).cpu().numpy()
        return PatchFeatures(features=features, image_sizes=sizes)

