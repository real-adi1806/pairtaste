"""Headless end-to-end check of `pick` then `train` with the real SigLIP embedder.

A simulated person who always prefers the brighter image makes 40 picks through the picker's
HTTP endpoints (no browser), then `train_on_picks` runs exactly as `pairtaste train` does. The
rule is synthetic on purpose: it gives a known right answer to measure against.

    uv run python scripts/picker_demo.py
"""

from __future__ import annotations

import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pairtaste import picker  # noqa: E402
from pairtaste.data import IMAGE_SUBDIR, load  # noqa: E402
from pairtaste.personal import load_crowd, train_on_picks  # noqa: E402
from pairtaste.pipeline import update_results  # noqa: E402

DATA = ROOT / "data"
FOLDER = DATA / "demo_folder"
OUT = DATA / "demo_out"
N_IMAGES = 60
N_PICKS = 40
SEED = 7


def brightness(path: Path) -> float:
    return float(np.asarray(Image.open(path).convert("L"), dtype=float).mean())


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def main() -> None:
    t0 = time.time()
    ds = load(DATA / "test.json")
    nine = [i for i, p in enumerate(ds.prompt_of_image) if len(ds.ranks[0][p]) == 9]
    chosen = np.random.default_rng(SEED).choice(nine, N_IMAGES, replace=False)
    shutil.rmtree(FOLDER, ignore_errors=True)
    shutil.rmtree(OUT, ignore_errors=True)
    FOLDER.mkdir(parents=True)
    for i in chosen:
        shutil.copy(DATA / IMAGE_SUBDIR / ds.image_files[i], FOLDER / ds.image_files[i])

    state = picker.PickerState(FOLDER, FOLDER / "picks.json", target=N_PICKS, seed=SEED)
    server = picker.start_server(state)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        snap = json.loads(urllib.request.urlopen(base + "/api/state", timeout=10).read())
        while snap["pair"] is not None:
            left, right = snap["pair"]["left"], snap["pair"]["right"]
            chose = "left" if brightness(FOLDER / left) > brightness(FOLDER / right) else "right"
            snap = post(base + "/api/pick", {"left": left, "right": right, "chose": chose})
    finally:
        server.shutdown()
        server.server_close()

    summary = train_on_picks(FOLDER, FOLDER / "picks.json", OUT, crowd=load_crowd())
    c = summary["curve"]
    result = {
        "what": "simulated person who always prefers the brighter image, 40 picks through the "
                "picker's HTTP endpoints, then train_on_picks with SigLIP; synthetic rule",
        "images": N_IMAGES, "picks": summary["picks"], "held_out": c["held_out"],
        "repeats": c["repeats"], "train_picks_max": c["train_sizes"][-1],
        "finetuned_heldout": c["finetuned"]["mean"][-1], "finetuned_sd": c["finetuned"]["sd"][-1],
        "personal_heldout": c["personal"]["mean"][-1], "personal_sd": c["personal"]["sd"][-1],
        "crowd_heldout": c["crowd"], "seconds": round(time.time() - t0, 1),
    }
    update_results(ROOT / "results" / "results.json", "picker_demo", result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
