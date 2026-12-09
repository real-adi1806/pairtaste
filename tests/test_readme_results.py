"""Every generated README block must equal what report.py renders from results/results.json."""

import json
import re
from pathlib import Path

import pytest

from pairtaste import report

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def results():
    return json.loads((ROOT / "results" / "results.json").read_text())


def test_readme_blocks_match_results(results):
    readme = (ROOT / "README.md").read_text()
    for name, body in report.render(results).items():
        m = re.search(rf"<!-- {name}:start -->\n(.*?)\n<!-- {name}:end -->", readme, re.S)
        assert m, f"README is missing the {name} block"
        assert m.group(1) == body, f"README {name} block is stale: run `uv run pairtaste report`"


def test_headline_opens_the_readme():
    assert (ROOT / "README.md").read_text().startswith("<!-- headline:start -->\n**Verdict:**")


def test_fill_replaces_only_marked_blocks():
    text = "a\n<!-- x:start -->\nold\n<!-- x:end -->\nb\n<!-- y:start -->\n<!-- y:end -->\n"
    out = report.fill(text, {"x": "new", "y": "fresh"})
    assert out == "a\n<!-- x:start -->\nnew\n<!-- x:end -->\nb\n<!-- y:start -->\nfresh\n<!-- y:end -->\n"
    with pytest.raises(ValueError):
        report.fill("nothing here", {"x": "new"})


def test_gap_words_follow_the_interval():
    assert report.verdict_on_gap({"ci95": [0.01, 0.02]}) == "better"
    assert report.verdict_on_gap({"ci95": [-0.02, -0.01]}) == "worse"
    assert report.verdict_on_gap({"ci95": [-0.01, 0.02]}) == "no different"


def test_results_cover_the_protocol(results):
    e = results["experiment"]
    assert e["dataset"]["raters"] == 10 and len(e["protocol"]["split_seeds"]) == 5
    for method in ("personal", "finetuned"):
        assert set(e["summary"][method]) == {str(n) for n in e["protocol"]["picks"]}
    assert e["rank_direction_check"]["lower_rank_is_better"] > 0.5


def test_hand_written_facts_match_results(results):
    """The few numbers typed into README prose must agree with results.json."""
    e = results["experiment"]
    readme = (ROOT / "README.md").read_text()
    per_rater = set(e["dataset"]["pairs_per_rater"])
    assert len(per_rater) == 1 and f"{per_rater.pop():,} picks per rater" in readme
    assert f"all {e['dataset']['prompts']} prompts" in readme
    assert f"{len(e['protocol']['split_seeds'])} split\nseeds" in readme
    assert f"same {e['protocol']['test_prompts']} prompts" in readme
    assert f"({e['protocol']['draws_per_seed']} orders per split)" in readme
    picks = ", ".join(str(n) for n in e["protocol"]["picks"] if n != "all")
    assert f"for n = {picks} and all" in readme


def test_kendall_tau():
    import numpy as np

    from pairtaste.showcase import kendall_tau

    a = np.array([3.0, 2.0, 1.0])
    assert kendall_tau(a, a) == 1.0 and kendall_tau(a, -a) == -1.0
    assert kendall_tau(a, np.array([1.0, 3.0, 2.0])) == -1 / 3
