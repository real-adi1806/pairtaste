import json
from pathlib import Path

import numpy as np
import pytest

from pairtaste import evaluate, experiment
from pairtaste.data import Dataset, rater_pairs

ROOT = Path(__file__).resolve().parents[1]
SMALL = {**experiment.PROTOCOL, "split_seeds": [0, 1], "test_prompts": 6,
         "picks": [0, 5, 20, "all"], "draws_per_seed": 2}


def synthetic(n_prompts=24, per_prompt=4, n_raters=3, dim=8, seed=0):
    """Raters share most of a taste direction and differ a little."""
    rng = np.random.default_rng(seed)
    feats = rng.normal(size=(n_prompts * per_prompt, dim))
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    shared = rng.normal(size=dim) * 3
    ranks = []
    for _ in range(n_raters):
        w = shared + rng.normal(size=dim)
        util = feats @ w + rng.normal(scale=0.3, size=len(feats))
        ranks.append([np.argsort(np.argsort(-util[p * per_prompt:(p + 1) * per_prompt]))
                      for p in range(n_prompts)])
    ds = Dataset(prompts=[f"p{i}" for i in range(n_prompts)],
                 image_files=[f"{i:05d}.jpg" for i in range(len(feats))],
                 prompt_of_image=np.repeat(np.arange(n_prompts), per_prompt),
                 offsets=np.arange(n_prompts) * per_prompt,
                 raters=list(range(100, 100 + n_raters)), ranks=ranks)
    generic = feats @ shared + rng.normal(scale=2.0, size=len(feats))
    return ds, feats, generic


def test_split_is_fixed_disjoint_and_complete():
    train, test = experiment.make_split(400, 0, 100)
    again_train, again_test = experiment.make_split(400, 0, 100)
    assert np.array_equal(test, again_test) and np.array_equal(train, again_train)
    assert len(test) == 100 and len(train) == 300
    assert not set(train) & set(test) and set(train) | set(test) == set(range(400))
    assert not np.array_equal(test, experiment.make_split(400, 1, 100)[1])


def test_committed_split_file_matches_the_protocol():
    committed = json.loads((ROOT / "splits" / "hpdv2_test_split.json").read_text())
    assert committed == json.loads(json.dumps(experiment.split_manifest(400)))


def test_training_pairs_never_touch_test_prompts():
    ds, _, _ = synthetic()
    train_p, test_p = experiment.make_split(ds.n_prompts, 0, 6)
    for r in range(len(ds.raters)):
        assert not set(rater_pairs(ds, r, train_p)[:, 2]) & set(test_p)


def test_run_produces_sane_records_and_summary():
    ds, feats, generic = synthetic()
    out = experiment.run(ds, feats, generic, SMALL, log=lambda *_: None)
    recs = out["records"]
    assert all(0.0 <= r["acc"] <= 1.0 for r in recs)
    assert {r["acc"] for r in recs if r["method"] == "personal" and r["n"] == 0} == {0.5}
    pop = {(r["seed"], r["rater"]): r["acc"] for r in recs if r["method"] == "population"}
    for r in recs:
        if r["method"] == "finetuned" and r["n"] == 0:
            assert r["acc"] == pop[(r["seed"], r["rater"])], "no picks means the crowd model"
    assert len([r for r in recs if r["method"] == "personal" and r["n"] == "all"]) == 2 * 3
    res = experiment.analyse(out, SMALL)
    s = res["summary"]
    assert set(s) == set(experiment.METHODS)
    assert s["personal"]["all"]["mean"] > 0.75, "a clear synthetic taste is learnable"
    assert s["personal"]["all"]["mean"] > s["personal"]["5"]["mean"]
    d = res["differences"]["20"]["finetuned_minus_population"]
    assert d["units"] == 3 and d["raters_a_better"] + d["raters_b_better"] <= 3
    assert len(res["specificity"]["ci95"]) == 2


def test_rank_direction_check_is_complementary_without_ties():
    ds, feats, generic = synthetic()
    check = experiment.rank_direction_check(ds, generic)
    assert check["lower_rank_is_better"] + check["higher_rank_is_better"] == pytest.approx(1.0)
    assert check["lower_rank_is_better"] > 0.5


def test_describe_and_bootstrap():
    d = evaluate.describe([0.6, 0.7, 0.8])
    assert d["mean"] == pytest.approx(0.7) and d["ci95"][0] <= 0.7 <= d["ci95"][1]
    assert evaluate.bootstrap_ci([0.4]) == (0.4, 0.4)


def test_paired_difference_counts_raters():
    recs = [{"seed": 0, "rater": r, "draw": 0, "n": 0, "method": m, "acc": a}
            for r, (a_acc, b_acc) in enumerate([(0.7, 0.6), (0.5, 0.6), (0.8, 0.7)])
            for m, a in (("a", a_acc), ("b", b_acc))]
    d = evaluate.paired_difference(recs, ("a", 0), ("b", 0))
    assert d["raters_a_better"] == 2 and d["raters_b_better"] == 1
    assert d["mean"] == pytest.approx((0.1 - 0.1 + 0.1) / 3)


def test_first_n_reaching():
    summary = {"m": {"0": {"mean": 0.5}, "10": {"mean": 0.7}, "25": {"mean": 0.8}}}
    assert evaluate.first_n_reaching(summary, "m", 0.75, [0, 10, 25]) == 25
    assert evaluate.first_n_reaching(summary, "m", 0.9, [0, 10, 25]) is None
