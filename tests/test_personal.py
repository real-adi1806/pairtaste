"""Train on my picks, end to end through the real picker server, with a stand-in embedder."""

import json
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pairtaste import personal, picker

ROOT = Path(__file__).resolve().parents[1]


def redness(name: str) -> int:
    return int(name.split("_")[1].split(".")[0])


def make_folder(path: Path, n: int = 16) -> Path:
    path.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        red = int(rng.integers(0, 256))
        Image.new("RGB", (16, 16), (red, int(rng.integers(0, 256)), 90)).save(path / f"c{i:02d}_{red}.png")
    return path


def fake_embed(paths):
    """Mean colour plus a few noise dimensions, unit length: a stand-in for SigLIP."""
    rng = np.random.default_rng(len(paths))
    rows = []
    for p in paths:
        rgb = np.asarray(Image.open(p).convert("RGB"), dtype=float).mean(axis=(0, 1)) / 255
        rows.append(np.concatenate([rgb - 0.5, 0.05 * rng.normal(size=5)]))
    rows = np.asarray(rows)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())


def test_pick_then_train_end_to_end(tmp_path):
    folder = make_folder(tmp_path / "imgs")
    picks_path = folder / "picks.json"
    state = picker.PickerState(folder, picks_path, target=60, seed=3)
    server = picker.start_server(state)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        snap = json.loads(urllib.request.urlopen(base + "/api/state", timeout=5).read())
        while snap["pair"] is not None:  # a person who always prefers the redder image
            left, right = snap["pair"]["left"], snap["pair"]["right"]
            snap = post(base + "/api/pick", {"left": left, "right": right,
                                             "chose": "left" if redness(left) > redness(right) else "right"})
    finally:
        server.shutdown()
        server.server_close()
    assert len(json.loads(picks_path.read_text())["picks"]) == 60

    out = tmp_path / "out"
    crowd = np.zeros(8)
    crowd[1] = 1.0  # a crowd that likes green, not red
    summary = personal.train_on_picks(folder, picks_path, out, embed_fn=fake_embed, crowd=crowd,
                                      mode="finetuned", repeats=10)
    for f in ("model.json", "scores.csv", "curve.png", "grid.png", "summary.json", "embeddings.npz"):
        assert (out / f).exists(), f
    curve = summary["curve"]
    assert curve["held_out"] == 12 and curve["train_sizes"][-1] == 48
    assert curve["finetuned"]["mean"][-1] > 0.85
    assert curve["personal"]["mean"][-1] > 0.85
    assert curve["crowd"] < 0.75, "the green-loving crowd should not predict a red lover"
    top = (out / "scores.csv").read_text().splitlines()[1].split(",")[0]
    reds = sorted((redness(p.name) for p in folder.glob("*.png")), reverse=True)
    assert redness(top) in reds[:3]
    model = json.loads((out / "model.json").read_text())
    assert model["picks"] == 60 and len(model["w"]) == 8


def test_embedding_cache_is_reused(tmp_path):
    folder = make_folder(tmp_path / "imgs", n=4)
    names = picker.list_images(folder)
    calls = []

    def counting(paths):
        calls.append(len(paths))
        return fake_embed(paths)

    cache = tmp_path / "emb.npz"
    first = personal.embed_folder(folder, names, cache, counting)
    second = personal.embed_folder(folder, names, cache, counting)
    assert calls == [4] and np.array_equal(first, second)


def test_unknown_picked_image_is_a_clear_error():
    with pytest.raises(ValueError, match="not in the folder"):
        personal.picks_to_pairs([{"left": "a", "right": "gone", "chose": "left"}], {"a": 0})


def test_too_few_picks(tmp_path):
    folder = make_folder(tmp_path / "imgs", n=3)
    picker.save_picks(folder / "picks.json", [])
    with pytest.raises(ValueError, match="0 picks"):
        personal.train_on_picks(folder, folder / "picks.json", tmp_path / "o", embed_fn=fake_embed)


def test_shipped_crowd_model_matches_siglip_size():
    data = json.loads((ROOT / "pairtaste" / "crowd_siglip.json").read_text())
    assert len(data["w"]) == 768 and data["picks"] > 0
    assert personal.load_crowd().shape == (768,)
