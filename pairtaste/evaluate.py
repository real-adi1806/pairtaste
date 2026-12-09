"""Summaries with spread: per-rater means, between-rater SD, bootstrap intervals over raters."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

BOOTSTRAP = 2000
BOOTSTRAP_SEED = 18
TIE_TOLERANCE = 1e-9  # identical models give means that differ only by float rounding


def bootstrap_ci(values, reps: int = BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    """95% percentile interval of the mean, resampling the given units with replacement."""
    v = np.asarray(values, dtype=np.float64)
    if len(v) == 1:
        return float(v[0]), float(v[0])
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(reps, len(v)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def describe(values) -> dict:
    """Mean, SD, 95% bootstrap CI, min and max over units (here: raters)."""
    v = np.asarray(values, dtype=np.float64)
    lo, hi = bootstrap_ci(v)
    return {
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
        "ci95": [lo, hi],
        "min": float(v.min()),
        "max": float(v.max()),
        "units": int(len(v)),
    }


def per_rater_means(records: list[dict], method: str, n) -> dict[int, float]:
    """Mean accuracy per rater for one method and pick count, over seeds and draws."""
    acc = defaultdict(list)
    for r in records:
        if r["method"] == method and r["n"] == n:
            acc[r["rater"]].append(r["acc"])
    return {k: float(np.mean(v)) for k, v in sorted(acc.items())}


def per_seed_means(records: list[dict], method: str, n) -> dict[int, float]:
    """Mean accuracy per split seed (over raters and draws), to show split-to-split spread."""
    acc = defaultdict(list)
    for r in records:
        if r["method"] == method and r["n"] == n:
            acc[r["seed"]].append(r["acc"])
    return {k: float(np.mean(v)) for k, v in sorted(acc.items())}


def summarise(records: list[dict], methods: list[str], ns: list) -> dict:
    """For each method and n: description over raters, plus the SD of the per-seed means."""
    out: dict = {}
    for m in methods:
        out[m] = {}
        for n in ns:
            by_rater = per_rater_means(records, m, n)
            if not by_rater:
                continue
            d = describe(list(by_rater.values()))
            seeds = list(per_seed_means(records, m, n).values())
            d["sd_over_seeds"] = float(np.std(seeds, ddof=1)) if len(seeds) > 1 else 0.0
            d["per_rater"] = list(by_rater.values())
            out[m][str(n)] = d
    return out


def paired_difference(records: list[dict], a: tuple[str, object], b: tuple[str, object]) -> dict:
    """Per-rater mean of method a minus method b; how many raters a beats b for."""
    ra, rb = per_rater_means(records, *a), per_rater_means(records, *b)
    raters = sorted(set(ra) & set(rb))
    diff = [ra[k] - rb[k] for k in raters]
    d = describe(diff)
    d["raters_a_better"] = int(sum(x > TIE_TOLERANCE for x in diff))
    d["raters_b_better"] = int(sum(x < -TIE_TOLERANCE for x in diff))
    return d


def first_n_reaching(summary: dict, method: str, target: float, ns: list):
    """Smallest n in the grid whose mean accuracy is at least `target`, else None."""
    for n in ns:
        row = summary.get(method, {}).get(str(n))
        if row is not None and row["mean"] >= target:
            return n
    return None
