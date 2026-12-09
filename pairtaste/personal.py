"""Train on my picks: embed a folder, fit the reward model, measure it on held-out picks.

The crowd model shipped in `crowd_siglip.json` is the population model of the experiment fit on
all ten HPDv2 test raters and all 400 prompts (`pairtaste crowd` rebuilds it). The default model
starts at zero and learns from your picks only. On HPDv2 a fine-tune of the crowd model never
moved measurably off the crowd model (results.json), so its ranking would just be the crowd's;
`--mode finetuned` is there for comparison, and the curve always shows both against the crowd.
"""

from __future__ import annotations

import csv
import json
from importlib import resources
from pathlib import Path

import numpy as np

from pairtaste import bt
from pairtaste.figures import picks_curve, ranking_grid
from pairtaste.picker import list_images, load_picks

HOLDOUT = 0.2
REPEATS = 50
SPLIT_SEED = 0
GRID_IMAGES = 10
FEW_PICKS = 50
MODES = ("personal", "finetuned")


def load_crowd() -> np.ndarray | None:
    path = resources.files("pairtaste").joinpath("crowd_siglip.json")
    if not path.is_file():
        return None
    return np.asarray(json.loads(path.read_text())["w"], dtype=np.float64)


def picks_to_pairs(picks: list[dict], index: dict[str, int]) -> np.ndarray:
    """(winner, loser) row indices for each pick."""
    rows = []
    for p in picks:
        for side in ("left", "right"):
            if p[side] not in index:
                raise ValueError(f"picked image {p[side]!r} is not in the folder any more")
        w, l = (p["left"], p["right"]) if p["chose"] == "left" else (p["right"], p["left"])
        rows.append((index[w], index[l]))
    return np.asarray(rows, dtype=np.int64).reshape(-1, 2)


def embed_folder(folder: Path, names: list[str], cache: Path, embed_fn) -> np.ndarray:
    """Embed images, reusing cached rows whose file size and mtime have not changed."""
    stamps = [f"{n}|{(folder / n).stat().st_size}|{(folder / n).stat().st_mtime_ns}" for n in names]
    known = {}
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        known = dict(zip(data["stamps"].tolist(), data["features"]))
    missing = [i for i, s in enumerate(stamps) if s not in known]
    if missing:
        new = embed_fn([folder / names[i] for i in missing])
        known.update({stamps[i]: row for i, row in zip(missing, new)})
    feats = np.stack([known[s] for s in stamps])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, stamps=np.asarray(stamps), features=feats)
    return feats


def train_sizes(n_train: int) -> list[int]:
    sizes = [k for k in (5, 10, 15, 20, 30, 40, 60, 80, 120, 160, 240, 320) if k < n_train]
    return sizes + [n_train]


def heldout_curve(feats: np.ndarray, pairs: np.ndarray, crowd: np.ndarray | None,
                  repeats: int = REPEATS, seed: int = SPLIT_SEED, l2: float = bt.DEFAULT_L2) -> dict:
    """Hold out 20% of picks, train on growing prefixes of the rest, repeat over random splits."""
    m = len(pairs)
    held = max(1, int(round(HOLDOUT * m)))
    if m - held < 1:
        raise ValueError("need at least two picks to hold any out")
    sizes = train_sizes(m - held)
    rng = np.random.default_rng(seed)
    acc = {"personal": np.zeros((repeats, len(sizes))), "finetuned": np.zeros((repeats, len(sizes)))}
    crowd_acc = []
    for r in range(repeats):
        order = rng.permutation(m)
        test, pool = pairs[order[:held]], pairs[order[held:]]
        if crowd is not None:
            crowd_acc.append(bt.pairwise_accuracy(feats @ crowd, test))
        for j, k in enumerate(sizes):
            diffs = bt.pair_diffs(feats, pool[:k])
            acc["personal"][r, j] = bt.pairwise_accuracy(feats @ bt.fit(diffs, l2=l2), test)
            if crowd is not None:
                acc["finetuned"][r, j] = bt.pairwise_accuracy(feats @ bt.fit(diffs, l2=l2, w0=crowd),
                                                              test)
    out = {"picks": m, "held_out": held, "repeats": repeats, "train_sizes": sizes,
           "crowd": float(np.mean(crowd_acc)) if crowd is not None else None}
    for key in ("personal", "finetuned") if crowd is not None else ("personal",):
        out[key] = {"mean": acc[key].mean(axis=0).tolist(), "sd": acc[key].std(axis=0).tolist()}
    return out


def _grid(folder: Path, names: list[str], scores: dict[str, np.ndarray], out: Path, mode: str):
    rng = np.random.default_rng(SPLIT_SEED)
    chosen = sorted(rng.choice(len(names), min(GRID_IMAGES, len(names)), replace=False))
    rows, titles, captions = [], [], []
    for key, title in (("crowd", "the crowd model"), (mode, "your model")):
        if key not in scores:
            continue
        order = sorted(chosen, key=lambda i: -scores[key][i])
        rows.append([folder / names[i] for i in order])
        titles.append(f"ranked by {title}, best on the left")
        captions.append([names[i][:18] for i in order])
    return ranking_grid(rows, titles, captions, "The same images, ranked two ways", out)


def train_on_picks(folder: Path, picks_path: Path, out_dir: Path, embed_fn=None,
                   crowd: np.ndarray | None = None, mode: str = "personal",
                   repeats: int = REPEATS) -> dict:
    """Fit on every pick, measure on held-out picks, write model, scores and two figures."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    folder, out_dir = Path(folder), Path(out_dir)
    names = list_images(folder)
    picks = load_picks(picks_path)
    if len(picks) < 2:
        raise ValueError(f"{picks_path} has {len(picks)} picks; make at least 2 (20 or more is better)")
    if embed_fn is None:
        from pairtaste.embed import Embedder

        embed_fn = Embedder("siglip")
    feats = embed_folder(folder, names, out_dir / "embeddings.npz", embed_fn)
    if crowd is not None and len(crowd) != feats.shape[1]:
        raise ValueError("crowd model and embeddings have different sizes")
    if crowd is None and mode == "finetuned":
        mode = "personal"
    pairs = picks_to_pairs(picks, {n: i for i, n in enumerate(names)})
    curve = heldout_curve(feats, pairs, crowd, repeats=repeats)
    diffs = bt.pair_diffs(feats, pairs)
    w = bt.fit(diffs, w0=crowd if mode == "finetuned" else None, dim=feats.shape[1])
    scores = {mode: feats @ w}
    if crowd is not None:
        scores["crowd"] = feats @ crowd
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model.json").write_text(json.dumps(
        {"embedding": "ViT-B-16-SigLIP webli", "mode": mode, "picks": len(picks),
         "l2": bt.DEFAULT_L2, "w": [round(float(v), 7) for v in w]}) + "\n")
    with open(out_dir / "scores.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "score", "rank"])
        for rank, i in enumerate(np.argsort(-scores[mode]), start=1):
            writer.writerow([names[i], f"{scores[mode][i]:.4f}", rank])
    picks_curve(curve, out_dir / "curve.png")
    _grid(folder, names, scores, out_dir / "grid.png", mode)
    summary = {"mode": mode, "picks": len(picks), "images": len(names), "curve": curve,
               "noisy": len(picks) < FEW_PICKS}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary
