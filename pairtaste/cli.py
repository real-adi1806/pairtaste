"""pairtaste command line: data, experiment, figures, picker, and train on my picks."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

DEFAULT_DATA = Path("data")
DEFAULT_RESULTS = Path("results/results.json")
DEFAULT_SPLITS = Path("splits/hpdv2_test_split.json")
DEFAULT_FIGURES = Path("figures")
DEFAULT_PAIRS = 40


def cmd_download(a) -> None:
    from pairtaste.data import download

    download(a.data)


def cmd_embed(a) -> None:
    from pairtaste.pipeline import embed_dataset

    for key in (["siglip", "clip-l14"] if a.model == "both" else [a.model]):
        embed_dataset(a.data, key)


def cmd_experiment(a) -> None:
    from pairtaste.pipeline import run_experiment

    res = run_experiment(a.data, a.results, a.splits)
    print(f"wrote {a.results} ({res['compute']['experiment_seconds']:.0f}s)")


def cmd_crowd(a) -> None:
    from pairtaste.showcase import fit_crowd

    print(f"wrote {fit_crowd(a.data, Path(__file__).parent / 'crowd_siglip.json')}")


def cmd_figures(a) -> None:
    from pairtaste.figures import experiment_curve
    from pairtaste.pipeline import update_results
    from pairtaste.showcase import experiment_grid

    results = json.loads(a.results.read_text())
    print(f"wrote {experiment_curve(results['experiment'], a.out / 'curve.png')}")
    grid = experiment_grid(a.data, a.out / "grid.jpg")
    update_results(a.results, "grid", grid)
    print(f"wrote {a.out / 'grid.jpg'} (rater {grid['rater']}, prompt {grid['prompt_index']})")


def cmd_report(a) -> None:
    from pairtaste.report import update_readme

    update_readme(a.readme, json.loads(a.results.read_text()))
    print(f"updated {a.readme}")


def cmd_all(a) -> None:
    for step in (cmd_download, cmd_embed, cmd_experiment, cmd_figures, cmd_report):
        step(a)


def cmd_pick(a) -> None:
    from pairtaste.picker import PickerState, start_server, terminal_loop

    picks = a.picks or a.images / "picks.json"
    state = PickerState(a.images, picks, target=a.pairs, seed=a.seed)
    print(f"{len(state.names)} images, {len(state.picks)} picks so far, aiming for {a.pairs}")
    if a.terminal:
        terminal_loop(state)
        return
    server = start_server(state, a.port)
    print(f"open http://127.0.0.1:{server.server_address[1]}/ in your browser "
          f"(Ctrl+C to stop; every pick is saved to {picks.name} as you go)")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.shutdown()
        print(f"\nstopped with {len(state.picks)} picks")


def cmd_train(a) -> None:
    from pairtaste.personal import load_crowd, train_on_picks

    picks = a.picks or a.images / "picks.json"
    out = a.out or a.images / "pairtaste-out"
    crowd = load_crowd()
    s = train_on_picks(a.images, picks, out, crowd=crowd, mode=a.mode)
    c = s["curve"]
    last = c[s["mode"]]["mean"][-1] if s["mode"] in c else c["personal"]["mean"][-1]
    print(f"{s['picks']} picks: your model predicts {100 * last:.0f}% of held-out picks "
          f"(chance 50%" + (f", crowd model {100 * c['crowd']:.0f}%)" if c["crowd"] is not None
                            else ")"))
    if s["noisy"]:
        print("fewer than 50 picks: these numbers move a lot from split to split")
    print(f"wrote model.json, scores.csv, curve.png and grid.png to {out}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pairtaste", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_text, data=True, results=False):
        s = sub.add_parser(name, help=help_text)
        if data:
            s.add_argument("--data", type=Path, default=DEFAULT_DATA)
        if results:
            s.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
        s.set_defaults(fn=fn)
        return s

    add("download", cmd_download, "fetch the HPDv2 test split (157 MB) and check its hash")
    add("embed", cmd_embed, "embed every HPDv2 test image").add_argument(
        "--model", choices=["siglip", "clip-l14", "both"], default="both")
    add("experiment", cmd_experiment, "run the picks-to-accuracy experiment",
        results=True).add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    add("crowd", cmd_crowd, "rebuild the shipped crowd model from all HPDv2 raters")
    add("figures", cmd_figures, "draw curve.png and grid.jpg", results=True).add_argument(
        "--out", type=Path, default=DEFAULT_FIGURES)
    add("report", cmd_report, "write README numbers from results.json", data=False,
        results=True).add_argument("--readme", type=Path, default=Path("README.md"))
    s = add("all", cmd_all, "download, embed, experiment, figures, report", results=True)
    s.add_argument("--model", default="both")
    s.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    s.add_argument("--out", type=Path, default=DEFAULT_FIGURES)
    s.add_argument("--readme", type=Path, default=Path("README.md"))

    s = add("pick", cmd_pick, "pick between pairs of your own images", data=False)
    s.add_argument("--images", type=Path, required=True)
    s.add_argument("--picks", type=Path, help="default: IMAGES/picks.json")
    s.add_argument("--pairs", type=int, default=DEFAULT_PAIRS)
    s.add_argument("--port", type=int, help="default: first free port from 9100")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--terminal", action="store_true", help="pick in the terminal instead")

    s = add("train", cmd_train, "train on my picks and measure it", data=False)
    s.add_argument("--images", type=Path, required=True)
    s.add_argument("--picks", type=Path, help="default: IMAGES/picks.json")
    s.add_argument("--out", type=Path, help="default: IMAGES/pairtaste-out")
    s.add_argument("--mode", choices=["personal", "finetuned"], default="personal",
                   help="personal: your picks only (default); finetuned: the crowd model nudged "
                        "by your picks")
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
