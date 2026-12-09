"""HPDv2 test split: download, verify, load, and expand each rater's rankings into picks.

HPDv2 (https://huggingface.co/datasets/ymhao/HPDv2, Apache-2.0 per its card) has a test split
where 10 raters each ranked every image of all 400 prompts. The card says `rank` holds the
ranking result "for image at the same index in image_path", so annotation[i] is the rank of
image i. Lower is better: `pairtaste experiment` records the generic model's accuracy under both
readings as a check (results.json, `rank_direction_check`).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import shutil
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BASE_URL = "https://huggingface.co/datasets/ymhao/HPDv2/resolve/main/"
FILES = {
    # name: (bytes, sha256). Sizes from the Hugging Face file listing; the tarball hash is its
    # LFS id there; the json hash was computed from the downloaded file.
    "test.json": (436_405, "b128a23dec4c43a2736e22d081b7d69c1333b2d43fc311aab4c83b7eeb2ab07b"),
    "test.tar.gz": (157_586_976, "943c3d68a50890c9baf0204d56681759f5f9b7e00bca4777ef20288acd16cc76"),
}
IMAGE_SUBDIR = "test"
EXPECTED_IMAGES = 3700


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _verified(path: Path, size: int, digest: str) -> bool:
    return path.exists() and path.stat().st_size == size and sha256(path) == digest


def download(data_dir: Path) -> Path:
    """Fetch test.json and test.tar.gz once, check size and hash, unpack the images."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, (size, digest) in FILES.items():
        target = data_dir / name
        if _verified(target, size, digest):
            print(f"{name}: present and verified")
            continue
        print(f"{name}: downloading {size / 1e6:.1f} MB from Hugging Face")
        partial = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(BASE_URL + name, timeout=60) as r, open(partial, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 20)
        partial.replace(target)
        if not _verified(target, size, digest):
            raise RuntimeError(f"{name} does not match the expected size and sha256")
    image_dir = data_dir / IMAGE_SUBDIR
    if not image_dir.exists() or len(list(image_dir.glob("*.jpg"))) < EXPECTED_IMAGES:
        print("unpacking images")
        with tarfile.open(data_dir / "test.tar.gz") as tar:
            tar.extractall(data_dir, filter="data")
    return data_dir


@dataclass(frozen=True)
class Dataset:
    prompts: list[str]
    image_files: list[str]          # global image order, file names only
    prompt_of_image: np.ndarray     # prompt index for each image
    offsets: np.ndarray             # first global image index of each prompt
    raters: list[int]               # sorted rater ids (user_hash)
    ranks: list[list[np.ndarray]]   # ranks[rater][prompt][i] = rank of image i, 0 is best

    @property
    def n_prompts(self) -> int:
        return len(self.prompts)

    def images_of_prompt(self, p: int) -> np.ndarray:
        return self.offsets[p] + np.arange(len(self.ranks[0][p]))


def load(json_path: Path) -> Dataset:
    entries = json.loads(Path(json_path).read_text())
    raters = sorted({a["user_hash"] for e in entries for a in e["raw_annotations"]})
    prompts, files, prompt_of_image, offsets = [], [], [], []
    ranks: list[list[np.ndarray]] = [[] for _ in raters]
    for p, e in enumerate(entries):
        offsets.append(len(files))
        prompts.append(e["prompt"])
        files.extend(e["image_path"])
        prompt_of_image.extend([p] * len(e["image_path"]))
        by_rater = {a["user_hash"]: a["annotation"] for a in e["raw_annotations"]}
        for k, u in enumerate(raters):
            if u not in by_rater:
                raise ValueError(f"prompt {p} has no ranking from rater {k}")
            ann = np.asarray(by_rater[u])
            if len(ann) != len(e["image_path"]):
                raise ValueError(f"prompt {p}: ranking length does not match image count")
            ranks[k].append(ann)
    return Dataset(prompts, files, np.asarray(prompt_of_image), np.asarray(offsets), raters, ranks)


def rater_pairs(ds: Dataset, rater: int, prompt_ids=None, lower_is_better: bool = True) -> np.ndarray:
    """All (winner, loser, prompt) picks implied by one rater's rankings. Ties are dropped."""
    out = []
    prompt_ids = range(ds.n_prompts) if prompt_ids is None else prompt_ids
    for p in prompt_ids:
        rank = ds.ranks[rater][p]
        base = ds.offsets[p]
        for i, j in itertools.combinations(range(len(rank)), 2):
            if rank[i] == rank[j]:
                continue
            i_wins = rank[i] < rank[j] if lower_is_better else rank[i] > rank[j]
            w, l = (i, j) if i_wins else (j, i)
            out.append((base + w, base + l, p))
    return np.asarray(out, dtype=np.int64).reshape(-1, 3)


def aggregate(pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Collapse repeated (winner, loser) rows into unique rows with counts."""
    uniq, counts = np.unique(np.asarray(pairs)[:, :2], axis=0, return_counts=True)
    return uniq, counts.astype(np.float64)


def consensus_scores(ds: Dataset, exclude_rater: int) -> np.ndarray:
    """Minus the mean rank each image got from every rater except one (higher is better)."""
    others = [k for k in range(len(ds.raters)) if k != exclude_rater]
    scores = np.zeros(len(ds.image_files))
    for p in range(ds.n_prompts):
        mean_rank = np.mean([ds.ranks[k][p] for k in others], axis=0)
        scores[ds.images_of_prompt(p)] = -mean_rank
    return scores

