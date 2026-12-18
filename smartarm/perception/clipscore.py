"""CLIP / SigLIP as a crop scorer for the namer (checklist 1.7.7): same `score_crops(crops, queries) -> logits` interface as the OWLv2 backend.

    CropClassifier("google/siglip-base-patch16-224", device="cuda").score_crops(crops, queries)

Whole-image classifiers see the greyed crop padded to a square, so they never pick one box among many (OWLv2 does).
`embed_images` / `embed_texts` expose the unit-length embeddings, and `PrototypeScorer` adds few-shot prototypes on top (the frozen model stays
frozen: a label with enrolled example crops gets `gamma * scale * max(0, cos(crop, mean example embedding) - c0)` added to its text logit; the
hinge c0 matters, without it every crop gets the bonus and personal items leak).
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
    """Text logits plus few-shot prototypes, divided by a temperature. `labels` is aligned with the `queries` passed to score_crops; `set_shots` takes
    `{label: [example crops]}` (greyed, as the namer crops them). Labels without shots are scored by text alone, so with no shots this is plain SigLIP/CLIP."""

    def __init__(self, base: CropClassifier, labels, shots: dict[str, list] | None = None, gamma: float = 1.0, c0: float = 0.85, temperature: float = 1.0):
        self.base, self.labels, self.gamma, self.c0, self.temperature = base, list(labels), gamma, c0, temperature
        self.proto: dict[str, np.ndarray] = {}
        self._txt: dict[tuple, np.ndarray] = {}
        if shots:
            self.set_shots(shots)

    def set_shots(self, shots: dict[str, list]) -> None:
        self.proto = {}
        for lab, crops in shots.items():
            if lab in self.labels and len(crops):
                e = self.base.embed_images(crops).mean(0)
                self.proto[lab] = e / np.linalg.norm(e)

    def score_crops(self, crops, queries):
        """One image pass per call and the label texts encoded once (cached): logit = scale * cos + bias, the same numbers as the model's logits_per_image."""
        if not len(crops):
            return np.zeros((0, len(queries)))
        key = tuple(queries)
        if key not in self._txt:
            self._txt[key] = self.base.embed_texts(queries)
        e = self.base.embed_images(crops)
        scale, bias = self.base.scale_bias()
        z = scale * e @ self._txt[key].T + bias
        for lab, p in self.proto.items():
            z[:, self.labels.index(lab)] += self.gamma * scale * np.maximum(0.0, e @ p - self.c0)
        return z / self.temperature
