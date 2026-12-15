"""Screen second-stage candidates 1 (possession scenarios with team style) and 2 (situation analogues) on the new base:
the per-horizon stack of the four (slow LQR, ridge with C, graph A, graph B) on 1-10 s, then the chosen second-stage
ridge. Each candidate is blended in at 11-40 s as in second_stage_candidates/screen.py, on the base and on
the base with graph B already blended in. Writes screen_1_2.csv, own_errors_1_2.csv, blend_weights_1_2.csv,
matches_worse_1_2.csv, choices_1_2.csv and the held-out forecasts (forecasts.npz) here."""

import os
import sys
from pathlib import Path

# archived outside experiments/: work from the repository root, as when it was run
ROOT = next(folder for folder in Path(__file__).resolve().parents if (folder / "main.py").exists())
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DATA = Path("experiments") / "second_stage_v2"  # the data and outputs stay there
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "second_stage_candidates"))
sys.path.insert(0, str(HERE.parent / "graph_models"))
import base_graph  # noqa: E402
import c_features  # noqa: E402
import candidates  # noqa: E402
import combined  # noqa: E402
import dataset  # noqa: E402
import evaluate  # noqa: E402
import harness  # noqa: E402
import screen  # noqa: E402
from pitch_control_forecast.fields import CONTROL_FEATURES  # noqa: E402

THE_FOUR = ["LQR slow", "ridge + C", "graph A", "graph B"]
BASE, BASE_B = "the four", "the four, B blended in"
FORECASTS = DATA / "forecasts.npz"


def base_forecasts(nb: dict, data: dict) -> dict[str, np.ndarray]:
    """The base's held-out forecasts and graph B's, read from FORECASTS if made before."""
    if FORECASTS.exists():
        with np.load(FORECASTS, allow_pickle=False) as saved:
            if BASE in saved.files:
                return {name: saved[name] for name in (BASE, "graph B")}
    rows = base_graph.rows_of(data, nb["cutoffs"])
    c_all = c_features.build(nb["halves"], data)
    nb["forecasts"]["ridge + C"] = evaluate.ridge_forecasts(nb, data, np.hstack([data["graph"][:, 1:], c_all]), rows)
    for name in ("A", "B"):
        nb["forecasts"][f"graph {name}"] = evaluate.load_forecasts(base_graph.forecast_path(name))
    return {BASE: combined.two_stage_held_out(nb, THE_FOUR), "graph B": screen.held_out(nb["forecasts"]["graph B"], nb)}


def main() -> None:
    nb = harness.load()
    data = dataset.build(nb["halves"], nb["cutoffs"])
    forecasts = base_forecasts(nb, data)
    np.savez(FORECASTS, **forecasts)
    print("base ready", flush=True)

    style, style_choices = candidates.possession_style(nb)
    print("candidate 1 ready", pd.DataFrame(style_choices).to_string(index=False), sep="\n", flush=True)
    rows = base_graph.rows_of(data, nb["cutoffs"])
    analogues, analogue_choices = candidates.analogues(nb, data, rows, CONTROL_FEATURES)
    print("candidate 2 ready", pd.DataFrame(analogue_choices).to_string(index=False), sep="\n", flush=True)
    found = {"possession style": style, **analogues}
    forecasts |= found
    np.savez(FORECASTS, **forecasts)

    report(nb, forecasts, found, "1_2")
    pd.DataFrame(style_choices).merge(pd.DataFrame(analogue_choices), on="held out").to_csv(
        DATA / "choices_1_2.csv", index=False
    )


def report(nb: dict, forecasts: dict, found: dict, suffix: str) -> None:
    """Blend each of `found` (name: held-out forecasts) into the base and into the base with graph B blended in, at
    11-40 s; print and write the band errors, own errors, blend weights and matches worse with the suffix."""
    with_b, _ = screen.blended(nb, forecasts[BASE], forecasts["graph B"])
    scores = [screen.band_scores(nb, BASE, forecasts[BASE]), screen.band_scores(nb, BASE_B, with_b)]
    own, weights = {}, {}
    for name, candidate in found.items():
        for label, base in ((BASE, forecasts[BASE]), (BASE_B, with_b)):
            forecast, fold_weights = screen.blended(nb, base, candidate)
            scores.append(screen.band_scores(nb, f"{label} + {name}", forecast))
            weights[f"{label} + {name}"] = fold_weights.mean(axis=0)[[10, 14, 19, 29, 39]]
        own[name] = screen.own_errors(nb, forecasts[BASE], candidate)
    scores = pd.concat(scores)
    table = nb["pooled"](scores)
    worse = nb["matches_hurt"](nb["by_match_of"](scores), BASE)
    own = pd.DataFrame(own).T
    weights = pd.DataFrame(weights, index=["11 s", "15 s", "20 s", "30 s", "40 s"]).T
    table.to_csv(DATA / f"screen_{suffix}.csv", index=False)
    own.to_csv(DATA / f"own_errors_{suffix}.csv")
    weights.to_csv(DATA / f"blend_weights_{suffix}.csv")
    worse.to_csv(DATA / f"matches_worse_{suffix}.csv")
    pd.set_option("display.width", 220)
    print(table.round(3).to_string(index=False))
    print(own.round(3).to_string())
    print(weights.round(2).to_string())
    print(worse.to_string())


if __name__ == "__main__":
    main()
