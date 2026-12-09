"""The README grid and the shipped crowd model, both built from HPDv2 on the user's machine.

Grid selection rule, fixed in code before the grid was drawn:
- rater: the one who agrees least with the other nine raters' average ranking on the training
  prompts of split 0 (the most individual taste of the ten);
- model: that rater's personal model after 200 picks, the same picks the experiment drew
  (split 0, draw 0);
- prompt: among split 0's held-out prompts with nine images (the ten-image prompts read like COCO
  photo captions and some of their images look like real photographs, so the grid avoids them),
  the one where the generic and personal rankings disagree most (lowest Kendall tau), skipping
  any prompt listed in SKIP_PROMPTS.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from pairtaste import bt, experiment
from pairtaste.data import IMAGE_SUBDIR, aggregate, consensus_scores, load, rater_pairs
from pairtaste.figures import ranking_grid

GRID_PICKS = 200
GRID_SEED = 0
GRID_IMAGES = 9
SKIP_PROMPTS: dict[int, str] = {}  # prompt index: reason


def kendall_tau(a: np.ndarray, b: np.ndarray) -> float:
    s = 0
    pairs = list(itertools.combinations(range(len(a)), 2))
    for i, j in pairs:
        s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return float(s / len(pairs))


def fit_crowd(data_dir: Path, out: Path, l2: float = bt.DEFAULT_L2) -> Path:
    """Population model on every rater and every prompt: the crowd model `train` starts from."""
    ds = load(data_dir / "test.json")
    feats = np.load(data_dir / "emb_siglip.npy")
    pairs = np.concatenate([rater_pairs(ds, r) for r in range(len(ds.raters))])
    uniq, counts = aggregate(pairs)
    w = bt.fit(bt.pair_diffs(feats, uniq), counts, l2=l2, dim=feats.shape[1])
    out.write_text(json.dumps({
        "source": "HPDv2 test split (Apache-2.0), all 10 raters, all 400 prompts",
        "embedding": "ViT-B-16-SigLIP webli, unit length", "l2": l2, "picks": int(len(pairs)),
        "w": [round(float(v), 7) for v in w]}) + "\n")
    return out


def select(ds, feats: np.ndarray, generic: np.ndarray) -> dict:
    train_p, test_p = experiment.make_split(ds.n_prompts, GRID_SEED,
                                            experiment.PROTOCOL["test_prompts"])
    agreement = []
    for r in range(len(ds.raters)):
        agreement.append(bt.pairwise_accuracy(consensus_scores(ds, r),
                                              rater_pairs(ds, r, train_p)[:, :2]))
    rater = int(np.argmin(agreement))
    train = rater_pairs(ds, rater, train_p)
    order = np.random.default_rng([GRID_SEED, rater, 0]).permutation(len(train))
    w = bt.fit(bt.pair_diffs(feats, train[order[:GRID_PICKS], :2]), dim=feats.shape[1])
    personal = feats @ w
    candidates = []
    for p in test_p:
        if len(ds.ranks[rater][p]) != GRID_IMAGES or int(p) in SKIP_PROMPTS:
            continue
        idx = ds.images_of_prompt(p)
        candidates.append((kendall_tau(generic[idx], personal[idx]), int(p)))
    tau, prompt = sorted(candidates)[0]
    return {"rater": rater, "agreement_with_others": agreement, "prompt": prompt, "tau": tau,
            "personal": personal, "candidates": len(candidates)}


def experiment_grid(data_dir: Path, out: Path) -> dict:
    ds = load(data_dir / "test.json")
    feats = np.load(data_dir / "emb_siglip.npy")
    generic = np.load(data_dir / "generic_scores.npy")
    pick = select(ds, feats, generic)
    r, p = pick["rater"], pick["prompt"]
    idx = ds.images_of_prompt(p)
    truth = ds.ranks[r][p]  # 0 is this rater's favourite
    own_pairs = rater_pairs(ds, r, [p])[:, :2]
    rows, titles, captions = [], [], []
    for label, scores in (("generic aesthetic score", generic),
                          (f"model from {GRID_PICKS} of this rater's picks", pick["personal"])):
        order = idx[np.argsort(-scores[idx])]
        agree = bt.pairwise_accuracy(scores, own_pairs)
        rows.append([data_dir / IMAGE_SUBDIR / ds.image_files[i] for i in order])
        titles.append(f"ranked by the {label}: agrees with the rater on {100 * agree:.0f}% of pairs")
        captions.append([f"rater's #{truth[i - idx[0]] + 1}" for i in order])
    order = idx[np.argsort(truth)]
    rows.append([data_dir / IMAGE_SUBDIR / ds.image_files[i] for i in order])
    titles.append("the rater's own ranking")
    captions.append([f"#{k + 1}" for k in range(len(order))])
    prompt_text = ds.prompts[p].strip()
    ranking_grid(rows, titles, captions,
                 f'Rater {r + 1} of 10, held-out prompt: "{prompt_text}" (best on the left)',
                 out,
                 footnote="Images: HPDv2 test split (Apache-2.0). Selection rule in "
                          "pairtaste/showcase.py, fixed before drawing.")
    return {"rater": r + 1, "prompt_index": p, "prompt": prompt_text,
            "agreement_with_others_train": [round(a, 4) for a in pick["agreement_with_others"]],
            "kendall_tau_generic_vs_personal": round(pick["tau"], 4),
            "candidate_prompts": pick["candidates"],
            "agree_generic": bt.pairwise_accuracy(generic, own_pairs),
            "agree_personal": bt.pairwise_accuracy(pick["personal"], own_pairs),
            "images": [ds.image_files[i] for i in idx]}
