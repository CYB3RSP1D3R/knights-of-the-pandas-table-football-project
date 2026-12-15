"""Candidate models for the second stage (10-40 s after the cutoff) that read behaviour rather than physics. Each
returns held-out forecasts: the change of the home control from the cutoff at 1-40 s (cutoffs, 40) for every cutoff of
the notebook's table, each from a model fitted without its match.

1. possession scenarios with team style: the home control while each team had the ball in the half so far, mixed by
   the chance that the home team has the ball at each depth (a two-state model drifting from who has it now to the
   half's possession share);
2. situation analogues: the mean future control path of the most similar situations in the training matches (ball,
   possession, the teams' positions and lines, the control and its trend)."""

import warnings

import numpy as np

from pitch_control_forecast.fields import FRAMERATE

DEPTHS_S = np.arange(1, 41)
POSSESSION_TAUS_S = (5.0, 10.0, 20.0, 40.0, 80.0)
STYLE_PRIORS_S = (0.0, 30.0, 120.0, 600.0)  # seconds of the half mean added to each team's level (shrinkage)
NEIGHBOURS = (25, 50, 100, 200, 400)
HALF_LENGTH_M, HALF_WIDTH_M = 52.5, 34.0


# --- 1. possession scenarios with team style -------------------------------------------------------------------


def style_inputs(fields: dict, cutoff: int) -> dict:
    """Over the half so far, once a second: the home control's sums and counts while home and away had the ball, its
    mean, the home team's share of the seconds with a known possession, and who has the ball at the cutoff."""
    seconds = np.arange(cutoff % FRAMERATE, cutoff + 1, FRAMERATE)
    control = fields["control"][seconds, 0]
    possession = fields["possession"][seconds]
    known = np.isfinite(control)
    sides = {side: known & (possession == side) for side in (1, 2)}
    owned = possession[possession > 0]
    flagged = fields["possession"][: cutoff + 1]
    flagged = flagged[flagged > 0]
    return {
        "home sum": control[sides[1]].sum(),
        "home count": sides[1].sum(),
        "away sum": control[sides[2]].sum(),
        "away count": sides[2].sum(),
        "half mean": control[known].mean() if known.any() else 0.5,
        "home share": (owned == 1).mean() if len(owned) else 0.5,
        "now": float(flagged[-1] == 1) if len(flagged) else np.nan,
    }


def style_table(nb: dict) -> dict[str, np.ndarray]:
    """style_inputs of every cutoff of the notebook's table, column by column."""
    rows = [
        style_inputs(nb["halves"][match, half], cutoff)
        for match, half, cutoff in nb["cutoffs"][["match", "half", "cutoff"]].to_numpy()
    ]
    return {name: np.array([row[name] for row in rows], dtype=float) for name in rows[0]}


def style_forecast(table: dict, current: np.ndarray, tau_s: float, prior_s: float) -> np.ndarray:
    """(cutoffs, 40) the change of the home control: C_home P(t) + C_away (1 - P(t)) minus the control now, C_side the
    home control while that side had the ball (shrunk to the half mean by prior_s seconds), P(t) the chance that home
    has the ball t s later, drifting from now to the home share with time constant tau_s."""
    mean = table["half mean"]
    home_level = (table["home sum"] + prior_s * mean) / np.maximum(table["home count"] + prior_s, 1e-9)
    away_level = (table["away sum"] + prior_s * mean) / np.maximum(table["away count"] + prior_s, 1e-9)
    home_level = np.where(table["home count"] + prior_s > 0, home_level, mean)
    away_level = np.where(table["away count"] + prior_s > 0, away_level, mean)
    start = np.where(np.isnan(table["now"]), table["home share"], table["now"])
    fade = np.exp(-DEPTHS_S / tau_s)
    chance = table["home share"][:, None] + (start - table["home share"])[:, None] * fade
    return home_level[:, None] * chance + away_level[:, None] * (1 - chance) - current[:, None]


def possession_style(nb: dict) -> tuple[np.ndarray, list[dict]]:
    """Candidate 1's held-out forecasts, tau and prior chosen without each match by the mean absolute error at 11-40 s
    over the other matches' in-play cutoffs; and the choices."""
    table = style_table(nb)
    current = nb["cutoffs"]["current control"].to_numpy()
    matches, in_play = nb["cutoffs"]["match"].to_numpy(), nb["cutoffs"]["in play"].to_numpy()
    targets = nb["targets"][:, 10:]
    errors = {}
    for tau in POSSESSION_TAUS_S:
        for prior in STYLE_PRIORS_S:
            errors[tau, prior] = np.abs(style_forecast(table, current, tau, prior)[:, 10:] - targets)
    forecast, choices = np.full(nb["targets"].shape, np.nan), []
    for match in nb["MATCHES"]:
        training = in_play & (matches != match)
        best = min(errors, key=lambda key: np.nanmean(errors[key][training]))
        forecast[matches == match] = style_forecast(table, current, *best)[matches == match]
        choices.append({"held out": match, "tau (s)": best[0], "prior (s)": best[1]})
    return forecast, choices


# --- 2. situation analogues -------------------------------------------------------------------------------------

SITUATION = [
    "ball x",
    "ball |y|",
    "ball vx",
    "ball change x 3 s",
    "home has ball",
    "away has ball",
    "home mean x",
    "away mean x",
    "home spread",
    "away spread",
    "home last line x",
    "away last line x",
    "control - 0.5",
    "control - half mean",
    "control change 5 s",
]


def situations(data: dict, rows: np.ndarray, control_columns: list[str]) -> np.ndarray:
    """(rows, SITUATION) at the data's `rows` (graphs turned so that the home team attacks towards +x)."""
    nodes, mask = data["nodes"][rows].astype(float), data["mask"][rows]
    graph = data["graph"][rows].astype(float)
    is_ball = nodes[..., 17] == 1
    ball = np.where(is_ball[..., None], nodes, 0).sum(axis=1)
    x, y = nodes[..., 0] * HALF_LENGTH_M, nodes[..., 1] * HALF_WIDTH_M
    columns = {
        "ball x": ball[:, 0] * HALF_LENGTH_M,
        "ball |y|": np.abs(ball[:, 1] * HALF_WIDTH_M),
        "ball vx": ball[:, 2] * 5,
        "ball change x 3 s": ball[:, 7] * 10,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a team without tracked players gives NaN, filled below
        for side, flag, line in (("home", 15, 1), ("away", 16, -1)):
            on = mask & (nodes[..., flag] == 1)
            team_x, team_y = np.where(on, x, np.nan), np.where(on, y, np.nan)
            columns[f"{side} mean x"] = np.nanmean(team_x, axis=1)
            columns[f"{side} spread"] = np.nanmean(
                np.hypot(
                    team_x - np.nanmean(team_x, axis=1, keepdims=True),
                    team_y - np.nanmean(team_y, axis=1, keepdims=True),
                ),
                axis=1,
            )
            ordered = np.sort(team_x * line, axis=1)  # the deepest outfield player: the second deepest, past the keeper
            columns[f"{side} last line x"] = ordered[:, 1] * line
    index = {name: control_columns.index(name) for name in control_columns}
    home_ball = ((nodes[..., 15] == 1) & (nodes[..., 18] == 1)).any(axis=1)
    away_ball = ((nodes[..., 16] == 1) & (nodes[..., 18] == 1)).any(axis=1)
    columns["home has ball"], columns["away has ball"] = home_ball.astype(float), away_ball.astype(float)
    columns["control - 0.5"] = graph[:, 0]
    columns["control - half mean"] = graph[:, 1 + index["from half mean"]]
    columns["control change 5 s"] = graph[:, 1 + index["change over 5 s"]]
    table = np.column_stack([columns[name] for name in SITUATION])
    return np.where(np.isfinite(table), table, np.nanmean(table, axis=0))


def swapped(table: np.ndarray) -> np.ndarray:
    """The same situations with home and away swapped (the pitch turned half a turn): the analogue of a home
    situation can be an away one, its future control path negated."""
    position = {name: i for i, name in enumerate(SITUATION)}
    result = table.copy()
    for name in ("ball x", "ball vx", "ball change x 3 s"):
        result[:, position[name]] = -table[:, position[name]]
    for first, second in (("home has ball", "away has ball"), ("home spread", "away spread")):
        result[:, position[first]], result[:, position[second]] = table[:, position[second]], table[:, position[first]]
    for first, second in (("home mean x", "away mean x"), ("home last line x", "away last line x")):
        result[:, position[first]], result[:, position[second]] = (
            -table[:, position[second]],
            -table[:, position[first]],
        )
    for name in ("control - 0.5", "control - half mean", "control change 5 s"):
        result[:, position[name]] = -table[:, position[name]]
    return result


def neighbour_paths(pool: np.ndarray, paths: np.ndarray, queries: np.ndarray, most: int) -> np.ndarray:
    """(queries, most, 40) the future paths of each query's `most` nearest pool situations (standardised distance),
    nearest first."""
    scale = pool.std(axis=0) + 1e-9
    pool, queries = pool / scale, queries / scale
    result = np.empty((len(queries), most, paths.shape[1]))
    for first in range(0, len(queries), 256):
        chunk = queries[first : first + 256]
        distance = (chunk**2).sum(1)[:, None] - 2 * chunk @ pool.T + (pool**2).sum(1)[None]
        nearest = np.argpartition(distance, most, axis=1)[:, :most]
        order = np.take_along_axis(distance, nearest, axis=1).argsort(axis=1)
        result[first : first + 256] = paths[np.take_along_axis(nearest, order, axis=1)]
    return result


def analogues(nb: dict, data: dict, scored_rows: np.ndarray, control_columns: list[str]) -> tuple[dict, list[dict]]:
    """Candidate 2's held-out forecasts, mean and median of the k nearest paths, k chosen without each match by
    leaving each training match out in turn (its in-play cutoffs against the other training matches); and the choices.
    """
    pool_rows = np.flatnonzero(data["trained"] & np.isfinite(data["control_targets"]).all(axis=1))
    pool = situations(data, pool_rows, control_columns)
    pool_paths = data["control_targets"][pool_rows].astype(float)
    pool_match = data["match"][pool_rows]
    queries = situations(data, scored_rows, control_columns)
    matches, in_play = nb["cutoffs"]["match"].to_numpy(), nb["cutoffs"]["in play"].to_numpy()
    targets = nb["targets"][:, 10:]
    most = max(NEIGHBOURS)

    def paths_for(query_rows: np.ndarray, excluded: list[str]) -> np.ndarray:
        keep = ~np.isin(pool_match, excluded)
        both = np.vstack([pool[keep], swapped(pool[keep])])
        both_paths = np.vstack([pool_paths[keep], -pool_paths[keep]])
        return neighbour_paths(both, both_paths, queries[query_rows], most)

    forecasts = {
        "analogues, mean": np.full(nb["targets"].shape, np.nan),
        "analogues, median": np.full(nb["targets"].shape, np.nan),
    }
    choices = []
    for match in nb["MATCHES"]:
        inner = {(k, how): [] for k in NEIGHBOURS for how in ("mean", "median")}
        for other in nb["MATCHES"]:
            if other == match:
                continue
            rows = np.flatnonzero((matches == other) & in_play)
            paths = paths_for(rows, [match, other])
            for k in NEIGHBOURS:
                for how, reduce in (("mean", np.mean), ("median", np.median)):
                    inner[k, how].append(np.abs(reduce(paths[:, :k, 10:], axis=1) - targets[rows]))
        rows = np.flatnonzero(matches == match)
        paths = paths_for(rows, [match])
        choice = {"held out": match}
        for how, reduce in (("mean", np.mean), ("median", np.median)):
            k = min(NEIGHBOURS, key=lambda k: np.nanmean(np.vstack(inner[k, how])))
            forecasts[f"analogues, {how}"][rows] = reduce(paths[:, :k], axis=1)
            choice[f"k ({how})"] = k
        choices.append(choice)
    return forecasts, choices
