"""CLIP / SigLIP as a crop scorer for the namer (checklist 1.7.7): same `score_crops(crops, queries) -> logits` interface as the OWLv2 backend.

    CropClassifier("google/siglip-base-patch16-224", device="cuda").score_crops(crops, queries)

Whole-image classifiers see the greyed crop padded to a square, so they never pick one box among many (OWLv2 does).
`embed_images` / `embed_texts` expose the unit-length embeddings, and `PrototypeScorer` adds few-shot prototypes on top (the frozen model stays
frozen: a label with enrolled example crops gets `gamma * scale * cos(crop, mean example embedding)` added to its text logit).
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

    def _text_kw(self):
        return dict(padding="max_length", max_length=64) if self.siglip else dict(padding=True)

    def score_crops(self, crops, queries, batch: int = 32):
        out = []
        for i in range(0, len(crops), batch):
            imgs = [self._square(c) for c in crops[i:i + batch]]
            inp = self.proc(text=list(queries), images=imgs, return_tensors="pt", **self._text_kw()).to(self.device)
            with self.torch.no_grad():
                out.append(self.model(**inp).logits_per_image.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(queries)))

    def embed_images(self, crops, batch: int = 32) -> np.ndarray:
        """(n, d) unit-length image embeddings (from the normal forward pass, so they do not depend on the transformers version)."""
        out = []
        for i in range(0, len(crops), batch):
            imgs = [self._square(c) for c in crops[i:i + batch]]
            inp = self.proc(text=["a"], images=imgs, return_tensors="pt", **self._text_kw()).to(self.device)
            with self.torch.no_grad():
                f = self.model(**inp).image_embeds.float()
            out.append(torch_norm(f).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1))

    def embed_texts(self, queries) -> np.ndarray:
        from PIL import Image

        blank = Image.fromarray(np.full((64, 64, 3), 128, np.uint8))
        inp = self.proc(text=list(queries), images=[blank], return_tensors="pt", **self._text_kw()).to(self.device)
        with self.torch.no_grad():
            f = self.model(**inp).text_embeds.float()
        return torch_norm(f).cpu().numpy()

    def scale_bias(self) -> tuple[float, float]:
        """logit = scale * cos + bias, exactly what logits_per_image computes."""
        scale = float(self.model.logit_scale.exp().item())
        bias = float(self.model.logit_bias.item()) if self.siglip else 0.0
        return scale, bias


def torch_norm(f):
    return f / f.norm(dim=-1, keepdim=True)


class PrototypeScorer:
    """Text logits plus few-shot prototypes. `labels` is aligned with the `queries` passed to score_crops; `shots[label]` is a list of example crops (greyed, as the
    namer crops them). Labels without shots are scored by text alone."""

    def __init__(self, base: CropClassifier, labels, shots: dict[str, list], gamma: float = 0.5):
        self.base, self.labels, self.gamma = base, list(labels), gamma
        self.proto = {}
        for lab, crops in shots.items():
            if lab in self.labels and crops:
                e = base.embed_images(crops).mean(0)
                self.proto[lab] = e / np.linalg.norm(e)

    def score_crops(self, crops, queries):
        z = self.base.score_crops(crops, queries)
        if not self.proto:
            return z
        e = self.base.embed_images(crops)
        scale, _ = self.base.scale_bias()
        for lab, p in self.proto.items():
            z[:, self.labels.index(lab)] += self.gamma * scale * (e @ p)
        return z
