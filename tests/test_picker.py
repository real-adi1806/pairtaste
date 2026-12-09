import json
import urllib.error
import urllib.request
from itertools import combinations
from pathlib import Path

import pytest
from PIL import Image

from pairtaste import picker

ROOT = Path(__file__).resolve().parents[1]


def make_folder(path: Path, n: int = 4) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        Image.new("RGB", (8, 8), (40 * i, 10, 200 - 40 * i)).save(path / f"img{i}.png")
    (path / "notes.txt").write_text("not an image")
    (path / ".hidden.png").write_bytes(b"")
    return path


@pytest.fixture
def served(tmp_path):
    folder = make_folder(tmp_path / "imgs")
    state = picker.PickerState(folder, tmp_path / "picks.json", target=3, seed=1)
    server = picker.start_server(state)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield state, base, server
    server.shutdown()
    server.server_close()


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_list_images_skips_other_files(tmp_path):
    assert picker.list_images(make_folder(tmp_path / "a")) == [f"img{i}.png" for i in range(4)]
    with pytest.raises(ValueError):
        picker.list_images(make_folder(tmp_path / "b", n=1))


def test_sampler_covers_every_pair_once_and_balances():
    names = [f"{i}.jpg" for i in range(6)]
    s = picker.PairSampler(names, seed=0)
    seen = []
    while (pair := s.next_pair()) is not None:
        seen.append(frozenset(pair))
        s.mark(*pair)
        counts = sorted(s.shown.values())
        assert counts[-1] - counts[0] <= 2
    assert len(seen) == len(set(seen)) == len(list(combinations(names, 2)))


def test_sampler_resumes_from_history():
    history = [{"left": "a", "right": "b", "chose": "left"}]
    s = picker.PairSampler(["a", "b", "c"], history=history)
    for _ in range(2):
        pair = s.next_pair()
        assert set(pair) != {"a", "b"}
        s.mark(*pair)
    assert s.next_pair() is None


def test_free_port_starts_at_9100():
    port = picker.find_free_port()
    assert port >= 9100 and not 8796 <= port <= 8799


def test_page_and_state_endpoints(served):
    state, base, server = served
    assert server.server_address[0] == "127.0.0.1"
    code, ctype, body = get(base + "/")
    assert code == 200 and ctype.startswith("text/html") and b"Which one do you prefer?" in body
    code, _, body = get(base + "/api/state")
    snap = json.loads(body)
    assert snap["done"] == 0 and snap["target"] == 3 and set(snap["pair"]) == {"left", "right"}


def test_image_endpoint_serves_only_folder_images(served):
    state, base, _ = served
    code, ctype, body = get(base + "/img/img0.png")
    assert code == 200 and ctype == "image/png" and body[:4] == b"\x89PNG"
    for bad in ("/img/notes.txt", "/img/..%2Fpicks.json", "/img/../picks.json", "/nope"):
        with pytest.raises(urllib.error.HTTPError) as e:
            get(base + bad)
        assert e.value.code == 404


def test_pick_writes_json_and_rejects_bad_input(served, tmp_path):
    state, base, _ = served
    pair = state.snapshot()["pair"]
    code, err = post(base + "/api/pick", {"left": pair["right"], "right": pair["left"], "chose": "left"})
    assert code == 400 and "pair" in err["error"]
    code, err = post(base + "/api/pick", {**pair, "chose": "both"})
    assert code == 400
    code, snap = post(base + "/api/pick", {**pair, "chose": "right"})
    assert code == 200 and snap["done"] == 1
    saved = json.loads((tmp_path / "picks.json").read_text())
    assert saved["picks"] == [{"left": pair["left"], "right": pair["right"], "chose": "right"}]
    assert "/" not in json.dumps(saved), "file names only, never paths"


def test_skip_then_finish_at_target(served):
    state, base, _ = served
    before = state.snapshot()["pair"]
    code, snap = post(base + "/api/skip", {})
    assert code == 200 and snap["pair"] != before and snap["done"] == 0
    for _ in range(3):
        snap = post(base + "/api/pick", {**snap["pair"], "chose": "left"})[1]
    assert snap["done"] == 3 and snap["pair"] is None


def test_body_size_limit(served):
    _, base, _ = served
    code, err = post(base + "/api/pick", {"left": "x" * 20_000})
    assert code == 413


def test_resume_counts_existing_picks(tmp_path):
    folder = make_folder(tmp_path / "imgs")
    picks = tmp_path / "picks.json"
    picker.save_picks(picks, [{"left": "img0.png", "right": "img1.png", "chose": "left"}])
    state = picker.PickerState(folder, picks, target=5)
    assert state.snapshot()["done"] == 1
    assert set(state.pair) != {"img0.png", "img1.png"}


def test_terminal_loop(tmp_path):
    folder = make_folder(tmp_path / "imgs")
    state = picker.PickerState(folder, tmp_path / "picks.json", target=2)
    answers = iter(["s", "1", "x", "2"])
    lines = []
    done = picker.terminal_loop(state, read=lambda _: next(answers), write=lines.append)
    assert done == 2 and [p["chose"] for p in state.picks] == ["left", "right"]
    assert lines[-1].startswith("done: 2 picks")


def test_page_is_plain():
    html = (ROOT / "pairtaste" / "static" / "picker.html").read_text().lower()
    for banned in ("gradient", "box-shadow", "text-shadow", "blur(", "backdrop-filter", "animation"):
        assert banned not in html
    assert "innerhtml" not in html, "file names go in with textContent only"
