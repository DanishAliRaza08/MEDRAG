"""Specialist image classifiers: the trained, calibrated part of real-mode vision.

A small general vision-language model describes medical images fluently but unreliably. This module adds task-specific
classifiers whose accuracy has been *measured* on held-out real images (docs/results/), and lets them decide on the
findings they were trained for:

* **xray**: three public DenseNet-121 chest X-ray networks from torchxrayvision (trained on CheXpert, NIH ChestX-ray14
  and PadChest). The better-known "all" weights are deliberately NOT used: they were trained on OpenI, which is the IU
  X-ray collection MedRAG is evaluated on.
* **fundus**, **histopathology**: BiomedCLIP image embeddings.

On top of these frozen features sits one small logistic head per finding, trained by ``medrag train-heads`` (see
``train_heads.py``) and stored as plain JSON in ``medrag/imaging/heads/``: no pickles, reviewable, a few kB each.
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from ..accel import fast_inference
from .analysis import Finding
from .vlm import NORMAL_CONCEPT

HEADS_DIR = Path(__file__).resolve().parent / "heads"
XRV_WEIGHTS = ("densenet121-res224-chex", "densenet121-res224-nih", "densenet121-res224-pc")

# Text of the finding a positive head contributes to the draft. No location or severity: the heads do not predict them.
FINDING_TEXT = {
    "pleural effusion": "Appearances suggestive of a pleural effusion.",
    "cardiomegaly": "Enlarged cardiac silhouette, suggestive of cardiomegaly.",
    "consolidation": "Airspace opacity suggestive of consolidation.",
    "pneumothorax": "Appearances suspicious for a pneumothorax.",
    "atelectasis": "Opacity suggestive of atelectasis.",
    "nodule": "Possible pulmonary nodule.",
    "diabetic retinopathy": "Retinal changes suggestive of diabetic retinopathy.",
    "glaucoma": "Optic disc appearance suspicious for glaucoma.",
    "carcinoma": "Histological appearances suspicious for carcinoma.",
    "colorectal carcinoma": "Histological appearances suspicious for colorectal adenocarcinoma.",
    "tuberculosis": "Appearances suspicious for pulmonary tuberculosis.",
    "age-related macular degeneration": "Macular changes suggestive of age-related macular degeneration.",
}


class FeatureExtractor(Protocol):
    def features(self, image_png: bytes) -> np.ndarray: ...


def standardise(img: Image.Image) -> Image.Image:
    """The one resize step shared by training and production, so that both see identical pixels."""
    if max(img.size) > 1024:
        img = img.copy()
        img.thumbnail((1024, 1024), Image.BILINEAR)
    return img


def optic_disc_box(img: Image.Image) -> tuple[int, int, int, int]:
    """Square around the brightest blob of a fundus photograph, which is normally the optic disc."""
    from PIL import ImageFilter

    w, h = img.size
    small = img.convert("RGB").resize((256, max(1, round(256 * h / w))), Image.BILINEAR)
    a = np.asarray(small.filter(ImageFilter.GaussianBlur(5)), dtype=np.float32)
    lum = 0.5 * a[..., 0] + 0.5 * a[..., 1]
    wide = np.asarray(small.filter(ImageFilter.GaussianBlur(25)), dtype=np.float32)
    score = lum - 0.8 * (0.5 * wide[..., 0] + 0.5 * wide[..., 1])  # local contrast, robust to uneven illumination
    inner = np.asarray(small.convert("L").filter(ImageFilter.MinFilter(15))) > 15  # ignore the black surround
    score[~inner] = -1e9
    y, x = np.unravel_index(int(np.argmax(score)), score.shape)
    half = round(0.11 * w)
    cx, cy = (x + 0.5) * w / 256, (y + 0.5) * h / small.height
    left = int(min(max(0, cx - half), max(0, w - 2 * half)))
    top = int(min(max(0, cy - half), max(0, h - 2 * half)))
    return left, top, min(w, left + 2 * half), min(h, top + 2 * half)


class XrvFeatures:  # pragma: no cover - requires model weights
    """Concatenated finding logits of the chest X-ray DenseNets (only the findings each network was trained on)."""

    def __init__(self, weights: tuple[str, ...] = XRV_WEIGHTS):
        self.weights = weights
        self.description = "torchxrayvision " + ", ".join(weights)
        self._models = None

    def features(self, image_png: bytes) -> np.ndarray:
        return self.features_batch([image_png])[0]

    @staticmethod
    def _pixels(image_png: bytes) -> np.ndarray:
        img = standardise(Image.open(io.BytesIO(image_png))).convert("L")
        side = min(img.size)
        left, top = (img.width - side) // 2, (img.height - side) // 2
        img = img.crop((left, top, left + side, top + side)).resize((224, 224), Image.BILINEAR)
        return np.asarray(img, dtype=np.float32)[None] / 255 * 2048 - 1024

    def features_batch(self, images: list[bytes]) -> np.ndarray:
        import torch
        import torchxrayvision as xrv

        if self._models is None:
            self._models = [xrv.models.DenseNet(weights=w).eval() for w in self.weights]
        x = torch.from_numpy(np.stack([self._pixels(i) for i in images]))
        out = []
        with fast_inference():
            for m in self._models:
                logits = m.classifier(m.features2(x)).float().numpy()  # raw logits, before the op-point normalisation
                out.append(logits[:, [i for i, name in enumerate(m.pathologies) if name]])
        return np.concatenate(out, axis=1).astype(np.float32)


class ClipFeatures:
    """Embedding of the whole image by any encoder with ``encode_images`` (BiomedCLIP)."""

    description = "BiomedCLIP (whole image)"

    def __init__(self, encoder):
        self.encoder = encoder

    def features(self, image_png: bytes) -> np.ndarray:
        return self.features_batch([image_png])[0]

    def features_batch(self, images: list[bytes]) -> np.ndarray:
        return self.encoder.encode_images([standardise(Image.open(io.BytesIO(i))) for i in images])


class FundusFeatures(ClipFeatures):
    """Whole-image embedding + embedding of the optic-disc region (glaucoma is judged on the disc)."""

    description = "BiomedCLIP (whole image + optic-disc crop)"

    def features_batch(self, images: list[bytes]) -> np.ndarray:
        imgs = [standardise(Image.open(io.BytesIO(i))) for i in images]
        discs = [i.crop(optic_disc_box(i)) for i in imgs]
        return np.concatenate([self.encoder.encode_images(imgs), self.encoder.encode_images(discs)], axis=1)


def build_extractor(modality: str, clip_encoder) -> FeatureExtractor:
    if modality == "xray":
        return XrvFeatures()
    return FundusFeatures(clip_encoder) if modality == "fundus" else ClipFeatures(clip_encoder)


class SpecialistClassifier:
    """Logistic heads over frozen features; ``predict`` returns {concept: probability}."""

    name = "specialist"

    def __init__(self, extractors: dict[str, FeatureExtractor], heads_dir: Path = HEADS_DIR):
        self.extractors = extractors
        self.heads: dict[str, dict] = {}
        for modality in extractors:
            path = heads_dir / f"{modality}.json"
            if path.exists():
                self.heads[modality] = json.loads(path.read_text())

    def supports(self, modality: str) -> bool:
        return modality in self.heads

    def concepts(self, modality: str) -> list[str]:
        return list(self.heads[modality]["concepts"]) if self.supports(modality) else []

    def not_assessed(self, modality: str) -> list[str]:
        """Findings a head was tried for but is too unreliable to use."""
        return sorted(c for c, m in self.heads.get(modality, {}).get("metrics", {}).items() if not m["shipped"])

    def threshold(self, modality: str, concept: str) -> float:
        return float(self.heads[modality]["concepts"][concept]["threshold"])

    def predict(self, image_png: bytes, modality: str) -> dict[str, float]:
        if not self.supports(modality):
            return {}
        h = self.heads[modality]
        x = (self.extractors[modality].features(image_png) - np.asarray(h["mean"])) / np.asarray(h["scale"])
        domain = None
        if router := h.get("router"):  # e.g. breast or colorectal tissue: only the matching heads are valid
            domain = router["domains"][int(np.dot(x, np.asarray(router["coef"])) + router["intercept"] > 0)]
        out = {}
        for concept, c in h["concepts"].items():
            if domain and c.get("domain", domain) != domain:
                continue
            z = float(np.dot(x, np.asarray(c["coef"])) + c["intercept"])
            out[concept] = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))
        return out

    def describe(self, image_png: bytes, modality: str, question: str = "") -> list[Finding]:
        """The positive findings, most confident first; one explicit "normal" finding if there are none."""
        probs = self.predict(image_png, modality)
        pos = sorted(((p, c) for c, p in probs.items() if p >= self.threshold(modality, c)), reverse=True)
        if pos:
            return [Finding(FINDING_TEXT.get(c, f"Appearances suggestive of {c}."), c, "", round(p, 3))
                    for p, c in pos]
        assessed = sorted(probs)
        listed = " or ".join(filter(None, [", ".join(assessed[:-1]), *assessed[-1:]]))
        text = f"No {listed} detected by the {self.name} classifiers; only these findings were assessed."
        concept = NORMAL_CONCEPT.get(modality, "normal")
        return [Finding(text, concept, "", round(1 - max(probs.values(), default=0.0), 3))]


# words a VLM may use for a concept that a head decides on
SYNONYMS = {
    "pleural effusion": ("effusion", "costophrenic", "pleural fluid"),
    "cardiomegaly": ("cardiomegaly", "enlarged heart", "enlarged cardiac", "cardiac enlargement", "heart size"),
    "consolidation": ("consolidation", "infiltrate", "airspace", "pneumonia", "opacity", "opacities"),
    "pneumothorax": ("pneumothorax",),
    "atelectasis": ("atelecta",),
    "nodule": ("nodule", "mass"),
    "diabetic retinopathy": ("retinopathy", "haemorrhage", "hemorrhage", "microaneurysm", "exudate", "cotton wool"),
    "glaucoma": ("glaucoma", "cupping", "cup-to-disc"),
    "tuberculosis": ("tubercul", "cavitat"),
    "age-related macular degeneration": ("macular degeneration", "drusen", "geographic atrophy"),
    "colorectal carcinoma": ("carcinoma", "malignan", "cancer", "tumor", "tumour"),
    "carcinoma": ("carcinoma", "malignan", "cancer", "pleomorphi", "atypia", "tumor", "tumour"),
}


class SpecialistVLM:
    """Specialist classifiers decide; the vision-language model adds detail.

    * A finding covered by a head is reported only if the head is positive. The VLM's wording (which may add a side or
      zone) is kept for a finding both agree on.
    * A VLM finding covered by a head that is negative is dropped, and recorded in ``last_disagreements`` so that the
      agent trace shows the clinician what was overruled.
    * A VLM finding that no head covers (e.g. a fracture) is kept, marked "not confirmed by a specialist classifier".

    ``vlm`` may be None: then only the classifiers are used (no language model needed for the image step).
    """

    def __init__(self, classifier: SpecialistClassifier, vlm=None):
        self.classifier, self.vlm = classifier, vlm
        self.name = (vlm.name + "+" if vlm else "") + classifier.name
        self.last_disagreements: list[str] = []
        self.last_error: str = ""

    def limitation(self, modality: str) -> str:
        """Shown in every report summary, so that silence about a finding is never read as its absence."""
        missing = self.classifier.not_assessed(modality)
        note = f"Not reliably assessed on this image: {', '.join(missing)}. " if missing else ""
        return note + "A negative classifier result does not exclude disease."

    @staticmethod
    def _matches(f: Finding, concept: str) -> bool:
        # the VLM's own concept label decides; its free text is only consulted when it gave no label
        hay = (f.concept or f.text).lower()
        return any(s in hay for s in SYNONYMS.get(concept, (concept,)))

    def describe(self, image_png: bytes, modality: str, question: str = "") -> list[Finding]:
        self.last_disagreements, self.last_error = [], ""
        if not self.classifier.supports(modality):
            if self.vlm is None:
                raise RuntimeError(f"no specialist classifier for modality {modality!r} and no vision-language model")
            return self.vlm.describe(image_png, modality, question)
        spec = self.classifier.describe(image_png, modality, question)
        if self.vlm is None:
            return spec
        try:
            vlm = self.vlm.describe(image_png, modality, question)
        except Exception as e:
            # the classifiers still stand, but the agent must not present a degraded run as verified
            self.last_error = f"vision-language model failed: {e}"
            return spec
        normal = NORMAL_CONCEPT.get(modality, "normal")
        positive = {f.concept: f for f in spec if f.concept != normal}
        extra = []
        for f in vlm:
            if f.concept.startswith("normal") or f.concept == normal:
                continue
            covered = [c for c in self.classifier.concepts(modality) if self._matches(f, c)]
            agreed = [c for c in covered if c in positive]
            if agreed:
                c = agreed[0]
                if positive[c].text == FINDING_TEXT.get(c):  # first VLM description of this finding
                    positive[c] = Finding(f.text, c, f.location, positive[c].confidence)
            elif covered:
                self.last_disagreements.append(f"{f.concept or f.text[:60]} (classifier negative)")
            else:
                extra.append(Finding(f"{f.text.rstrip('.')} (not confirmed by a specialist classifier).", f.concept,
                                     f.location, min(f.confidence, 0.3)))
        out = list(positive.values()) + extra
        return out or spec
