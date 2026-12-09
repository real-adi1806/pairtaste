"""HPDv2 steps behind the CLI: embed the images, run the experiment, write results.json."""

from __future__ import annotations

import json
import platform
import time
from datetime import date
from pathlib import Path

import numpy as np

from pairtaste import experiment
from pairtaste.data import IMAGE_SUBDIR, load, rater_pairs
from pairtaste.embed import MODELS, Embedder, aesthetic_scores, aesthetic_weights


def embedding_path(data_dir: Path, key: str) -> Path:
    return data_dir / f"emb_{key}.npy"


def embed_dataset(data_dir: Path, key: str) -> np.ndarray:
    """Embed every HPDv2 test image once with one model and cache the result."""
    out = embedding_path(data_dir, key)
    if out.exists():
        return np.load(out)
    ds = load(data_dir / "test.json")
    paths = [data_dir / IMAGE_SUBDIR / f for f in ds.image_files]
    t0 = time.time()
    emb = Embedder(key)
    feats = emb(paths)
    seconds = time.time() - t0
    np.save(out, feats)
    meta = {"model": MODELS[key], "images": len(paths), "seconds_including_load": round(seconds, 1),
            "device": emb.device}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"{key}: {len(paths)} images in {seconds:.0f}s on {emb.device}")
    return feats


def embedding_timings(data_dir: Path) -> dict:
    """Seconds each embedding pass took (model load included), from the files embed_dataset wrote."""
    out, device = {}, None
    for key in MODELS:
        meta = embedding_path(data_dir, key).with_suffix(".json")
        if meta.exists():
            m = json.loads(meta.read_text())
            out[key] = m["seconds_including_load"]
            device = m["device"]
    return {"embedding_seconds": out, "device": device}


def update_results(path: Path, section: str, value) -> None:
    """Replace one top-level section of results.json, keeping the others."""
    current = json.loads(path.read_text()) if path.exists() else {}
    current[section] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, indent=1) + "\n")


def check_split_manifest(splits_path: Path, n_prompts: int) -> None:
    """Write the split file on the first run; refuse to run if the protocol has drifted since."""
    manifest = experiment.split_manifest(n_prompts)
    fresh = json.loads(json.dumps(manifest))
    if splits_path.exists():
        if json.loads(splits_path.read_text()) != fresh:
            raise SystemExit(f"{splits_path} does not match PROTOCOL; the split was fixed first")
        return
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    splits_path.write_text(json.dumps(fresh, indent=1) + "\n")


def run_experiment(data_dir: Path, results_path: Path, splits_path: Path) -> dict:
    t0 = time.time()
    protocol_test = experiment.PROTOCOL["test_prompts"]
    ds = load(data_dir / "test.json")
    check_split_manifest(splits_path, ds.n_prompts)
    feats = embed_dataset(data_dir, "siglip")
    generic = aesthetic_scores(embed_dataset(data_dir, "clip-l14"),
                               aesthetic_weights(data_dir / "models"))
    np.save(data_dir / "generic_scores.npy", generic)
    main = experiment.run(ds, feats, generic)
    analysis = experiment.analyse(main)
    sensitivity = {}
    for l2 in experiment.PROTOCOL["sensitivity_l2"]:
        out = experiment.run(ds, feats, generic, l2=l2,
                             draws=experiment.PROTOCOL["sensitivity_draws"])
        a = experiment.analyse(out)
        sensitivity[str(l2)] = {m: {n: round(v["mean"], 4) for n, v in a["summary"][m].items()}
                                for m in ("population", "personal", "finetuned")}
    pairs_per_rater = [len(rater_pairs(ds, r)) for r in range(len(ds.raters))]
    train_sizes = [len(rater_pairs(ds, r, experiment.make_split(ds.n_prompts, s, protocol_test)[0]))
                   for s in experiment.PROTOCOL["split_seeds"] for r in range(len(ds.raters))]
    result = {
        "date": date.today().isoformat(),
        "dataset": {"name": "HPDv2 test split", "prompts": ds.n_prompts,
                    "images": len(ds.image_files), "raters": len(ds.raters),
                    "pairs_per_rater": pairs_per_rater,
                    "all_picks_mean": float(np.mean(train_sizes))},
        "protocol": experiment.PROTOCOL,
        "rank_direction_check": experiment.rank_direction_check(ds, generic),
        **analysis,
        "sensitivity_l2": sensitivity,
        "compute": {"experiment_seconds": round(time.time() - t0, 1),
                    "machine": f"{platform.system()} {platform.machine()}",
                    **embedding_timings(data_dir)},
    }
    update_results(results_path, "experiment", result)
    return result
