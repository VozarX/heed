"""CLIP / SigLIP as a crop scorer for the namer (checklist 1.7.7): same `score_crops(crops, queries) -> logits` interface as the OWLv2 backend.

    CropClassifier("openai/clip-vit-large-patch14", device="cuda").score_crops(crops, queries)
    CropClassifier("google/siglip-base-patch16-224", device="cuda")

Whole-image classifiers see the greyed crop padded to a square, so they never pick one box among many (OWLv2 does). TidyBot reported CLIP on object crops far above
OWL-ViT on the same crops; this lets us check that on our crops before relying on it.
"""
from __future__ import annotations

import numpy as np


class CropClassifier:
    def __init__(self, model: str = "openai/clip-vit-large-patch14", device: str = "cpu"):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch, self.device, self.name = torch, device, model
        self.proc = AutoProcessor.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model).to(device).eval()
        self.siglip = "siglip" in model.lower()

    @staticmethod
    def _square(c: np.ndarray, grey: int = 128):
        from PIL import Image

        h, w = c.shape[:2]
        side = max(h, w)
        sq = np.full((side, side, 3), grey, np.uint8)
        sq[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = c
        return Image.fromarray(sq)

    def score_crops(self, crops, queries, batch: int = 32):
        out = []
        for i in range(0, len(crops), batch):
            imgs = [self._square(c) for c in crops[i:i + batch]]
            kw = dict(padding="max_length", max_length=64) if self.siglip else dict(padding=True)
            inp = self.proc(text=list(queries), images=imgs, return_tensors="pt", **kw).to(self.device)
            with self.torch.no_grad():
                out.append(self.model(**inp).logits_per_image.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(queries)))
