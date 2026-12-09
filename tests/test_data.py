import json
from pathlib import Path

import numpy as np
import pytest

from pairtaste import data

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_test.json"


@pytest.fixture
def ds():
    return data.load(FIXTURE)


def test_load_orders_raters_images_and_offsets(ds):
    assert ds.raters == [111, 222]
    assert ds.image_files[0] == "00000.jpg" and len(ds.image_files) == 9
    assert ds.offsets.tolist() == [0, 3, 7]
    assert ds.prompt_of_image.tolist() == [0, 0, 0, 1, 1, 1, 1, 2, 2]
    assert ds.images_of_prompt(1).tolist() == [3, 4, 5, 6]


def test_pairs_lower_rank_wins_and_ties_are_dropped(ds):
    pairs = data.rater_pairs(ds, 0)  # rater 111
    got = {(int(w), int(l)) for w, l, _ in pairs}
    expected = {(1, 0), (2, 0), (1, 2),                    # prompt 0, ranks [2, 0, 1]
                (3, 5), (3, 6), (4, 5), (4, 6), (5, 6),    # prompt 1, ranks [0, 0, 1, 2]: 3 vs 4 tie
                (8, 7)}                                    # prompt 2, ranks [1, 0]
    assert got == expected
    assert len(data.rater_pairs(ds, 1)) == 3 + 6 + 1


def test_pairs_for_a_subset_of_prompts_and_reversed_reading(ds):
    sub = data.rater_pairs(ds, 1, prompt_ids=[2])
    assert sub.tolist() == [[7, 8, 2]]
    flipped = data.rater_pairs(ds, 1, prompt_ids=[2], lower_is_better=False)
    assert flipped.tolist() == [[8, 7, 2]]


def test_aggregate_counts_repeated_picks():
    pairs = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [2, 3, 1]])
    uniq, counts = data.aggregate(pairs)
    assert {tuple(u): c for u, c in zip(uniq.tolist(), counts)} == {(0, 1): 1, (1, 0): 2, (2, 3): 1}


def test_consensus_leaves_the_rater_out(ds):
    scores = data.consensus_scores(ds, exclude_rater=0)
    assert scores[:3].tolist() == [0, -1, -2]  # only rater 222 is left: ranks [0, 1, 2]


def test_load_rejects_missing_rater(tmp_path):
    entries = json.loads(FIXTURE.read_text())
    entries[2]["raw_annotations"] = entries[2]["raw_annotations"][:1]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="no ranking"):
        data.load(bad)


def test_download_skips_verified_files_without_network(tmp_path, monkeypatch):
    for name in ("test.json", "test.tar.gz"):
        (tmp_path / name).write_bytes(name.encode())
    files = {n: (len(n), data.sha256(tmp_path / n)) for n in ("test.json", "test.tar.gz")}
    monkeypatch.setattr(data, "FILES", files)
    monkeypatch.setattr(data, "EXPECTED_IMAGES", 2)
    (tmp_path / "test").mkdir()
    for i in range(2):
        (tmp_path / "test" / f"{i}.jpg").write_bytes(b"x")

    def no_network(*a, **k):
        raise AssertionError("should not download verified files")

    monkeypatch.setattr(data.urllib.request, "urlopen", no_network)
    assert data.download(tmp_path) == tmp_path
