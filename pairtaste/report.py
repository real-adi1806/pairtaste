"""Write the README's numbers from results.json, so no number in the README is typed by hand.

Each generated block sits between `<!-- name:start -->` and `<!-- name:end -->` markers.
"""

from __future__ import annotations

import re
from pathlib import Path

SHOWN_PICKS = ["0", "10", "25", "50", "100", "200", "500", "1000", "all"]


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def pts(x: float) -> str:
    """Percentage points with a sign; anything that rounds to zero prints as 0.00."""
    return "0.00" if abs(100 * x) < 0.005 else f"{100 * x:+.2f}"


def ci(row: dict) -> str:
    lo, hi = row["ci95"]
    return f"{100 * lo:.1f} to {100 * hi:.1f}"


def gap_text(d: dict) -> str:
    return f"{pts(d['mean'])} points (95% CI {pts(d['ci95'][0])} to {pts(d['ci95'][1])})"


def verdict_on_gap(d: dict) -> str:
    """Plain words for a paired difference, decided by whether its 95% interval crosses zero."""
    lo, hi = d["ci95"]
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    return "no different"


def personal_beats_crowd(e: dict) -> bool:
    """True if, at any pick count, picks reliably beat the crowd model (interval above zero)."""
    for diffs in e["differences"].values():
        for key in ("finetuned_minus_population", "personal_minus_population"):
            if verdict_on_gap(diffs[key]) == "better":
                return True
    return False


def headline(res: dict) -> str:
    e = res["experiment"]
    s, d = e["summary"], e["differences"]
    pop, gen = s["population"]["0"]["mean"], s["generic"]["0"]["mean"]
    reach = e["crossings"]["personal_reaches_population"]
    all_n = f"{e['dataset']['all_picks_mean']:,.0f}"
    if reach is not None:
        catch_up = (f"The model from a rater's picks alone matched the crowd model after about "
                    f"{reach} picks.")
    else:
        gap = d["all"]["personal_minus_population"]
        catch_up = (f"The model from a rater's picks alone matched the crowd model only when it had "
                    f"all ~{all_n} of that rater's training picks: {pct(s['personal']['all']['mean'])}, "
                    f"{pts(gap['mean'])} points against the crowd (95% CI {pts(gap['ci95'][0])} to "
                    f"{pts(gap['ci95'][1])}).")
    opener = ("On public data, one person's picks did not beat a model of the crowd."
              if not personal_beats_crowd(e) else
              "On public data, one person's picks did beat a model of the crowd, by a little.")
    return (f"**Verdict:** {opener} A reward model trained only on one rater's picks predicted which "
            f"of two images they prefer {pct(s['personal']['25']['mean'])} of the time after 25 picks "
            f"and {pct(s['personal']['200']['mean'])} after 200 (chance 50%, "
            f"{e['dataset']['raters']} HPDv2 raters, held-out prompts). A crowd model trained on the "
            f"other nine raters got {pct(pop)} with none of that rater's picks, and fine-tuning it on "
            f"200 of their picks changed it by {gap_text(d['200']['finetuned_minus_population'])}. "
            f"{catch_up} A generic aesthetic score got {pct(gen)}.")


def results_table(res: dict) -> str:
    e = res["experiment"]
    s, d = e["summary"], e["differences"]
    lines = ["| Your picks | Your picks only | Crowd model + your picks | Fine-tuned minus crowd, "
             "percentage points (raters better) |", "|---|---|---|---|"]
    for n in SHOWN_PICKS:
        if n not in s["personal"]:
            continue
        label = n if n != "all" else f"all (~{e['dataset']['all_picks_mean']:,.0f})"
        p, f = s["personal"][n], s["finetuned"][n]
        g = d[n]["finetuned_minus_population"]
        p_cell = "50.0% (chance)" if n == "0" else f"{pct(p['mean'])} ({ci(p)})"
        lines.append(f"| {label} | {p_cell} | {pct(f['mean'])} ({ci(f)}) | {pts(g['mean'])} "
                     f"({pts(g['ci95'][0])} to {pts(g['ci95'][1])}; {g['raters_a_better']} of "
                     f"{g['units']}) |")
    return "\n".join(lines)


def baselines_table(res: dict) -> str:
    s = res["experiment"]["summary"]
    rows = [
        ("Chance", "50.0%", "", ""),
        ("Generic aesthetic score (LAION head on CLIP ViT-L/14)", pct(s["generic"]["0"]["mean"]),
         ci(s["generic"]["0"]), f"{100 * s['generic']['0']['sd']:.1f}"),
        ("Crowd model: same reward model, trained on the other raters", pct(s["population"]["0"]["mean"]),
         ci(s["population"]["0"]), f"{100 * s['population']['0']['sd']:.1f}"),
        ("Oracle: the other raters' average ranking of the same test images",
         pct(s["consensus_oracle"]["0"]["mean"]), ci(s["consensus_oracle"]["0"]),
         f"{100 * s['consensus_oracle']['0']['sd']:.1f}"),
    ]
    lines = ["| Zero picks from you | Accuracy | 95% CI over raters | SD between raters, points |",
             "|---|---|---|---|"]
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    return "\n".join(lines)


def details(res: dict) -> str:
    e = res["experiment"]
    s, spec = e["summary"], e["specificity"]
    sens = e["sensitivity_l2"]
    rd = e["rank_direction_check"]
    seeds_sd = max(s[m][n]["sd_over_seeds"] for m in ("personal", "finetuned") for n in SHOWN_PICKS
                   if n in s[m])
    out = [
        f"- **Is it your taste or just taste?** A model trained on all of one rater's training "
        f"picks scores {pct(spec['own_mean'])} on that rater's held-out picks and "
        f"{pct(spec['others_mean'])} on the other raters' held-out picks: a gap of "
        f"{pts(spec['mean'])} points (95% CI {pts(spec['ci95'][0])} to {pts(spec['ci95'][1])}). "
        f"That gap is all the personal taste this model could find in the data.",
        f"- **Spread.** Bands and intervals are over the {e['dataset']['raters']} raters (each "
        f"rater's number is the mean of {len(e['protocol']['split_seeds'])} splits x "
        f"{e['protocol']['draws_per_seed']} random pick orders). The largest standard deviation "
        f"between the {len(e['protocol']['split_seeds'])} splits' means, for any row above, is "
        f"{100 * seeds_sd:.1f} points.",
        f"- **Regularisation.** The L2 strength was fixed at {e['protocol']['l2']} before the run. "
        f"With 0.1 or 10 instead (one pick order per split), the crowd model scores "
        f"{pct(sens['0.1']['population']['0'])} and {pct(sens['10.0']['population']['0'])}, your "
        f"picks only at 200 picks {pct(sens['0.1']['personal']['200'])} and "
        f"{pct(sens['10.0']['personal']['200'])}, and the fine-tune at 200 picks "
        f"{pct(sens['0.1']['finetuned']['200'])} and {pct(sens['10.0']['finetuned']['200'])}.",
        f"- **Rank direction.** HPDv2 stores a rank per image. Reading rank 0 as best, the generic "
        f"score agrees with raters {pct(rd['lower_rank_is_better'])} of the time; reading it as "
        f"worst, {pct(rd['higher_rank_is_better'])}. So rank 0 is best.",
    ]
    if "picker_demo" in res:
        pd = res["picker_demo"]
        out.append(
            f"- **Picker, end to end.** A simulated person who always prefers the brighter image "
            f"made {pd['picks']} picks through the picker's HTTP endpoints on {pd['images']} "
            f"HPDv2 images (no browser), then `train` ran with SigLIP. Trained on "
            f"{pd['train_picks_max']} picks, the default model (your picks only) predicted "
            f"{pct(pd['personal_heldout'], 0)} of the {pd['held_out']} held-out picks (SD "
            f"{100 * pd['personal_sd']:.0f} points over {pd['repeats']} splits), the fine-tuned "
            f"crowd model {pct(pd['finetuned_heldout'], 0)}, the crowd model alone "
            f"{pct(pd['crowd_heldout'], 0)}. With {pd['held_out']} held-out picks these numbers are "
            f"rough. "
            f"Whole run: {pd['seconds']:.0f} s.")
    if "grid" in res:
        g = res["grid"]
        out.append(
            f"- **The grid** shows rater {g['rater']}, the rater who agrees least with the others "
            f"({pct(min(g['agreement_with_others_train']))} on training prompts), on the held-out "
            f"prompt where the generic and personal rankings differ most (Kendall tau "
            f"{g['kendall_tau_generic_vs_personal']:.2f}, out of {g['candidate_prompts']} candidate "
            f"prompts). It is the case picked to make a difference visible, not a typical one. On "
            f"this prompt the personal model agrees with the rater on "
            f"{pct(g['agree_personal'], 0)} of pairs and the generic score on "
            f"{pct(g['agree_generic'], 0)}.")
    return "\n".join(out)


def compute(res: dict) -> str:
    c = res["experiment"]["compute"]
    emb = c.get("embedding_seconds", {})
    parts = [f"{k} embeddings {v:.0f} s" for k, v in sorted(emb.items())]
    return (f"Measured on the machine that made `results/results.json` ({c['machine']}, "
            f"{c.get('device', 'unknown device')}): " + ", ".join(parts) +
            f", the experiment itself {c['experiment_seconds']:.0f} s.")


BLOCKS = {"headline": headline, "results": results_table, "baselines": baselines_table,
          "details": details, "compute": compute}


def render(res: dict) -> dict[str, str]:
    return {name: fn(res) for name, fn in BLOCKS.items()}


def fill(text: str, blocks: dict[str, str]) -> str:
    for name, body in blocks.items():
        pattern = re.compile(rf"(<!-- {name}:start -->\n)(?:.*?\n)?(<!-- {name}:end -->)", re.S)
        if not pattern.search(text):
            raise ValueError(f"README has no {name} block")
        text = pattern.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)
    return text


def update_readme(readme: Path, res: dict) -> None:
    readme.write_text(fill(readme.read_text(), render(res)))
