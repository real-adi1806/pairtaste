"""Image embeddings (open_clip) and the generic aesthetic head.

Weights download on first use into the Hugging Face cache (embedding models) or `data/models`
(aesthetic head). Licences, from each source's own page: ViT-B-16-SigLIP and the OpenAI ViT-L/14
port are tagged apache-2.0 on their timm Hugging Face cards; the aesthetic head comes from
christophschuhmann/improved-aesthetic-predictor, Apache-2.0 per its GitHub licence file.
"""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

import numpy as np

MODELS = {
    "siglip": ("ViT-B-16-SigLIP", "webli"),     # the embedding every reward model here uses
    # Only feeds the generic aesthetic head. OpenAI trained CLIP with QuickGELU; plain "ViT-L-14"
    # loads these weights with the wrong activation (open_clip warns), so use the quickgelu config.
    "clip-l14": ("ViT-L-14-quickgelu", "openai"),
}
AESTHETIC_URL = ("https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/"
                 "sac+logos+ava1-l14-linearMSE.pth")
AESTHETIC_SIZE = 3_714_759
AESTHETIC_SHA256 = "21dd590f3ccdc646f0d53120778b296013b096a035a2718c9cb0d511bff0f1e0"
BATCH = 32


def pick_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class Embedder:
    """Wraps one open_clip image tower. Call it with image paths, get unit-length rows."""

    def __init__(self, key: str = "siglip", device: str | None = None):
        import open_clip

        name, tag = MODELS[key]
        self.key = key
        self.device = device or pick_device()
        model, _, self.preprocess = open_clip.create_model_and_transforms(
            name, pretrained=tag, device=self.device)
        self.model = model.eval()

    def __call__(self, paths: list[Path]) -> np.ndarray:
        import torch
        from PIL import Image

        rows = []
        for start in range(0, len(paths), BATCH):
            chunk = paths[start:start + BATCH]
            batch = torch.stack([self.preprocess(Image.open(p).convert("RGB")) for p in chunk])
            with torch.no_grad():
                rows.append(self.model.encode_image(batch.to(self.device)).float().cpu().numpy())
        return normalise(np.concatenate(rows)) if rows else np.zeros((0, 1))


def aesthetic_weights(model_dir: Path) -> Path:
    """Download the LAION improved aesthetic predictor head once and check its hash."""
    from pairtaste.data import sha256

    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / "sac+logos+ava1-l14-linearMSE.pth"
    if path.exists() and path.stat().st_size == AESTHETIC_SIZE and sha256(path) == AESTHETIC_SHA256:
        return path
    print("downloading the aesthetic head (3.7 MB)")
    with urllib.request.urlopen(AESTHETIC_URL, timeout=60) as r, open(path, "wb") as f:
        shutil.copyfileobj(r, f)
    if sha256(path) != AESTHETIC_SHA256:
        raise RuntimeError("aesthetic head does not match the expected sha256")
    return path


def aesthetic_scores(l14_embeddings: np.ndarray, weights_path: Path) -> np.ndarray:
    """Score unit-length ViT-L/14 embeddings with the LAION aesthetic head (higher is nicer)."""
    import torch
    from torch import nn

    net = nn.Sequential(
        nn.Linear(768, 1024), nn.Dropout(0.2), nn.Linear(1024, 128), nn.Dropout(0.2),
        nn.Linear(128, 64), nn.Dropout(0.1), nn.Linear(64, 16), nn.Linear(16, 1))
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    net.load_state_dict({k.replace("layers.", ""): v for k, v in state.items()})
    net.eval()
    with torch.no_grad():
        x = torch.tensor(np.asarray(l14_embeddings), dtype=torch.float32)
        return net(x).squeeze(1).numpy().astype(np.float64)
