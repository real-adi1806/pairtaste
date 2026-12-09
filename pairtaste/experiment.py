"""The core experiment: how many of one person's picks does a reward model need?

Protocol (fixed in PROTOCOL and written to splits/ before any result was looked at):
- Each split seed holds out 100 of the 400 prompts for testing, the same prompts for every
  rater. No model ever trains on a pick from a test prompt, including other raters' picks.
- For every rater and split, accuracy is measured on all of that rater's test-prompt pairs for
  (a) chance, (b) the generic aesthetic head, (c) a population model fit on the other nine
  raters' training-prompt picks, (d) a personal model fit on n of this rater's training-prompt
  picks only, and (e) the population model fine-tuned on the same n picks.
- Picks are drawn in a random order and the first n are used, so a larger n contains the
  smaller ones, like a person who keeps picking. Personal and fine-tuned see the same picks.
"""

from __future__ import annotations

import time

import numpy as np

from pairtaste import bt
from pairtaste.data import Dataset, aggregate, consensus_scores, rater_pairs
from pairtaste.evaluate import describe, first_n_reaching, paired_difference, summarise

PROTOCOL = {
    "split_seeds": [0, 1, 2, 3, 4],
    "split_rng_offset": 18,
    "test_prompts": 100,
    "picks": [0, 10, 25, 50, 100, 200, 500, 1000, "all"],
    "draws_per_seed": 4,
    "l2": 1.0,
    "sensitivity_l2": [0.1, 10.0],
    "sensitivity_draws": 1,
    "embedding": "siglip",
}
METHODS = ["generic", "population", "personal", "finetuned", "consensus_oracle"]


def make_split(n_prompts: int, seed: int, n_test: int, offset: int = PROTOCOL["split_rng_offset"]):
    """Sorted (train, test) prompt indices for one split seed."""
    perm = np.random.default_rng(offset + seed).permutation(n_prompts)
    return np.sort(perm[n_test:]), np.sort(perm[:n_test])


def split_manifest(n_prompts: int, protocol: dict = PROTOCOL) -> dict:
    return {
        "protocol": protocol,
        "splits": {
            str(s): {"test_prompts": make_split(n_prompts, s, protocol["test_prompts"])[1].tolist()}
            for s in protocol["split_seeds"]
        },
    }


def _population(ds: Dataset, features, train_pairs: dict, rater: int, l2: float):
    others = np.concatenate([train_pairs[k] for k in range(len(ds.raters)) if k != rater])
    uniq, counts = aggregate(others)
    return bt.fit(bt.pair_diffs(features, uniq), counts, l2=l2, dim=features.shape[1])


def _pick_curve(features, train, test, w_pop, rng, ns, l2):
    """Accuracy of personal and fine-tuned models at each n, on one random pick order."""
    order = rng.permutation(len(train))
    out = []
    for n in ns:
        k = len(train) if n == "all" else min(int(n), len(train))
        diffs = bt.pair_diffs(features, train[order[:k], :2])
        w_personal = bt.fit(diffs, l2=l2, dim=features.shape[1])
        w_tuned = bt.fit(diffs, l2=l2, w0=w_pop)
        out.append((n, bt.pairwise_accuracy(features @ w_personal, test),
                    bt.pairwise_accuracy(features @ w_tuned, test), w_personal))
    return out


def run(ds: Dataset, features: np.ndarray, generic: np.ndarray, protocol: dict = PROTOCOL,
        l2: float | None = None, draws: int | None = None, log=print) -> dict:
    """Every accuracy record for one regularisation strength. Returns records and extras."""
    l2 = protocol["l2"] if l2 is None else l2
    draws = protocol["draws_per_seed"] if draws is None else draws
    ns = protocol["picks"]
    n_raters = len(ds.raters)
    records, specificity = [], []
    for seed in protocol["split_seeds"]:
        train_p, test_p = make_split(ds.n_prompts, seed, protocol["test_prompts"],
                                     protocol["split_rng_offset"])
        train = {r: rater_pairs(ds, r, train_p) for r in range(n_raters)}
        test = {r: rater_pairs(ds, r, test_p)[:, :2] for r in range(n_raters)}
        for r in range(n_raters):
            t0 = time.time()
            base = {"seed": seed, "rater": r, "draw": 0, "n": 0}
            records.append({**base, "method": "generic",
                            "acc": bt.pairwise_accuracy(generic, test[r])})
            records.append({**base, "method": "consensus_oracle",
                            "acc": bt.pairwise_accuracy(consensus_scores(ds, r), test[r])})
            w_pop = _population(ds, features, train, r, l2)
            records.append({**base, "method": "population",
                            "acc": bt.pairwise_accuracy(features @ w_pop, test[r])})
            for d in range(draws):
                rng = np.random.default_rng([seed, r, d])
                # "all" uses every training pick, so the pick order cannot matter: draw 0 only
                draw_ns = ns if d == 0 else [n for n in ns if n != "all"]
                for n, acc_p, acc_t, w_personal in _pick_curve(features, train[r], test[r],
                                                               w_pop, rng, draw_ns, l2):
                    rec = {"seed": seed, "rater": r, "draw": d, "n": n}
                    records.append({**rec, "method": "personal", "acc": acc_p})
                    records.append({**rec, "method": "finetuned", "acc": acc_t})
                    if n == "all" and d == 0:
                        scores = features @ w_personal
                        other = [bt.pairwise_accuracy(scores, test[k]) for k in range(n_raters)
                                 if k != r]
                        specificity.append({"seed": seed, "rater": r, "own": acc_p,
                                            "others_mean": float(np.mean(other))})
            log(f"l2={l2} seed {seed} rater {r}: {time.time() - t0:.1f}s")
    return {"records": records, "specificity": specificity}


def analyse(out: dict, protocol: dict = PROTOCOL) -> dict:
    """Turn raw records into the summary tables that results.json and the README use."""
    ns = protocol["picks"]
    rec = out["records"]
    summary = summarise(rec, METHODS, ns)
    diffs = {}
    for n in ns:
        diffs[str(n)] = {
            "finetuned_minus_population": paired_difference(rec, ("finetuned", n), ("population", 0)),
            "personal_minus_population": paired_difference(rec, ("personal", n), ("population", 0)),
            "personal_minus_generic": paired_difference(rec, ("personal", n), ("generic", 0)),
            "finetuned_minus_personal": paired_difference(rec, ("finetuned", n), ("personal", n)),
        }
    spec = out["specificity"]
    own = {}
    for row in spec:
        own.setdefault(row["rater"], []).append(row["own"] - row["others_mean"])
    gap = describe([float(np.mean(v)) for _, v in sorted(own.items())])
    gap["own_mean"] = float(np.mean([r["own"] for r in spec]))
    gap["others_mean"] = float(np.mean([r["others_mean"] for r in spec]))
    numeric = [n for n in ns if n != "all"]
    crossings = {
        "personal_reaches_generic": first_n_reaching(summary, "personal",
                                                     summary["generic"]["0"]["mean"], numeric),
        "personal_reaches_population": first_n_reaching(summary, "personal",
                                                        summary["population"]["0"]["mean"], numeric),
    }
    return {"summary": summary, "differences": diffs, "specificity": gap, "crossings": crossings}


def rank_direction_check(ds: Dataset, generic: np.ndarray) -> dict:
    """Generic accuracy over all pairs when rank 0 is read as best, and as worst."""
    out = {}
    for label, lower in (("lower_rank_is_better", True), ("higher_rank_is_better", False)):
        accs = [bt.pairwise_accuracy(generic, rater_pairs(ds, r, lower_is_better=lower)[:, :2])
                for r in range(len(ds.raters))]
        out[label] = float(np.mean(accs))
    return out
