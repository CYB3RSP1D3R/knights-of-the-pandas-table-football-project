"""Candidate 3: the phase of play from the events (as the kit gives them, read through pipelines.possession_data),
each event used only from its event_available_time on. Features per side: the pass tempo, how passes are played (long,
high, into the opposition half, completed) and the time since its last shot, foul and won tackle; and for the game:
the time since the last event, the last restart and its kind, and the last change of possession. A ridge and a random
forest forecast the change of the home control 1-40 s after the cutoff from these and the control features."""

import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pitch_control_forecast.fields import FRAMERATE
from pipelines.possession_data import match_halves

RESTARTS = ("ThrowIn", "FreeKick", "GoalKick", "CornerKick", "KickOff")
CAP_S = 600.0  # "never so far in the half" counts as this many seconds
RECENT_S, LONGER_S, STYLE_S = 30.0, 120.0, 300.0
PRIOR_PASSES = 10  # passes of the half-wide share added to each style share (shrinkage)
SIDES = ("home", "away")
FEATURES = [
    *[f"{side} {name}" for side in SIDES for name in ("passes 30 s", "passes 120 s", "completed share")],
    *[f"{side} {name}" for side in SIDES for name in ("long share", "high share", "opposition half share")],
    *[f"{side} since {name}" for side in SIDES for name in ("shot", "foul", "tackle won")],
    "since event",
    "since restart",
    *[f"last restart {kind}" for kind in RESTARTS],
    "since possession change",
]
ALPHAS = (1.0, 10.0, 100.0, 1000.0)


def team_sides(fields: dict) -> dict[str, int]:
    """{DFL team id: +1 home, -1 away} from the players of the half's passes."""
    home, away, votes = set(fields["home_ids"]), set(fields["away_ids"]), {}
    for attributes in fields["event_attributes"]:
        attributes = json.loads(attributes)
        if "Team" in attributes and "Player" in attributes:
            side = 1 if attributes["Player"] in home else -1 if attributes["Player"] in away else 0
            votes.setdefault(attributes["Team"], []).append(side)
    return {team: int(np.sign(np.sum(sides))) for team, sides in votes.items()}


def event_table(fields: dict) -> dict[str, np.ndarray]:
    """One entry per event, sorted by availability: when it is available, its kind, its side (+1 home, -1 away, 0
    unknown; a kick-off names no team, so it counts from a second later, with the side then in possession) and, for
    passes, whether it was long, high, from the opposition half and completed."""
    sides = team_sides(fields)
    table = {name: [] for name in ("available", "kind", "side", "long", "high", "forward", "completed")}
    team_key = {"Foul": "TeamFouler", "TacklingGame": "WinnerTeam"}
    last_frame = len(fields["possession"]) - 1
    for available, kind, attributes in zip(
        fields["event_available_time"], fields["event_type"], fields["event_attributes"]
    ):
        attributes = json.loads(attributes)
        side = sides.get(attributes.get(team_key.get(str(kind), "Team")), 0)
        if kind == "KickOff":
            available = available + 1  # known only once that possession is
            side = {1: 1, 2: -1}.get(int(fields["possession"][min(int(available * FRAMERATE), last_frame)]), 0)
        table["available"].append(available)
        table["kind"].append(str(kind))
        table["side"].append(side)
        table["long"].append(attributes.get("Distance") == "long")
        table["high"].append(attributes.get("Height") == "high")
        table["forward"].append(attributes.get("PlayOrigin") == "oppositionHalf")
        table["completed"].append(attributes.get("Evaluation") in ("successfullyCompleted", "successful"))
    order = np.argsort(table["available"], kind="stable")
    return {name: np.array(values)[order] for name, values in table.items()}


def since(times: np.ndarray, now: np.ndarray) -> np.ndarray:
    """(now,) seconds since the latest of the sorted `times` at or before each `now`, CAP_S if none."""
    return np.minimum(now - latest_of(times, times, now, now - CAP_S), CAP_S)


def latest_index(times: np.ndarray, now: np.ndarray) -> np.ndarray:
    """(now,) the index of the latest of the sorted `times` at or before each `now`, -1 if none."""
    return np.searchsorted(times, now, side="right") - 1


def latest_of(times: np.ndarray, values: np.ndarray, now: np.ndarray, missing) -> np.ndarray:
    """(now,) the value of the latest of the sorted `times` at or before each `now`, `missing` if none."""
    latest = latest_index(times, now)
    if not len(times):
        return np.full(len(now), missing)
    return np.where(latest >= 0, values[np.maximum(latest, 0)], missing)


def counted(times: np.ndarray, now: np.ndarray, window_s: float) -> np.ndarray:
    """(now,) how many of the sorted `times` fall in (now - window_s, now]."""
    return np.searchsorted(times, now, side="right") - np.searchsorted(times, now - window_s, side="right")


def share(times: np.ndarray, flags: np.ndarray, now: np.ndarray, window_s: float, prior: float) -> np.ndarray:
    """(now,) the share of `flags` among the sorted `times` in (now - window_s, now], with PRIOR_PASSES of `prior`."""
    totals = np.concatenate([[0], np.cumsum(flags)])
    end = np.searchsorted(times, now, side="right")
    start = np.searchsorted(times, now - window_s, side="right")
    return (totals[end] - totals[start] + PRIOR_PASSES * prior) / (end - start + PRIOR_PASSES)


def half_features(fields: dict, events: dict, cutoffs: np.ndarray) -> np.ndarray:
    """(cutoffs, FEATURES) at `cutoffs` (frames) of one half."""
    now = cutoffs / FRAMERATE
    columns = {}
    passes = events["kind"] == "Play"
    for side, sign in zip(SIDES, (1, -1)):
        mine = passes & (events["side"] == sign)
        times = events["available"][mine]
        columns[f"{side} passes 30 s"] = counted(times, now, RECENT_S)
        columns[f"{side} passes 120 s"] = counted(times, now, LONGER_S)
        for name, flag, window in (
            ("completed share", "completed", LONGER_S),
            ("long share", "long", STYLE_S),
            ("high share", "high", STYLE_S),
            ("opposition half share", "forward", STYLE_S),
        ):
            prior = events[flag][passes].mean() if passes.any() else 0.0
            columns[f"{side} {name}"] = share(times, events[flag][mine], now, window, prior)
        for name, kind in (("shot", "ShotAtGoal"), ("foul", "Foul"), ("tackle won", "TacklingGame")):
            chosen = (events["kind"] == kind) & (events["side"] == sign)
            columns[f"{side} since {name}"] = since(events["available"][chosen], now)
    columns["since event"] = since(events["available"], now)
    restart = np.isin(events["kind"], RESTARTS)
    columns["since restart"] = since(events["available"][restart], now)
    last_kind = latest_of(events["available"][restart], events["kind"][restart], now, "")
    last_side = latest_of(events["available"][restart], events["side"][restart], now, 0)
    for kind in RESTARTS:
        columns[f"last restart {kind}"] = (last_kind == kind) * last_side  # +1 home's restart, -1 away's
    possession = fields["possession"]
    changes = np.flatnonzero((possession[1:] != possession[:-1]) & (possession[1:] > 0)) + 1
    columns["since possession change"] = since(changes / FRAMERATE, now)
    return np.column_stack([columns[name] for name in FEATURES]).astype(float)


def feature_table(halves: dict, data: dict) -> np.ndarray:
    """(data rows, FEATURES) at every row of the graph data (match, half, cutoff)."""
    table = np.full((len(data["match"]), len(FEATURES)), np.nan)
    for match in np.unique(data["match"]):
        kit = match_halves(match.removeprefix("DFL-MAT-"))
        for half in np.unique(data["half"][data["match"] == match]):
            rows = np.flatnonzero((data["match"] == match) & (data["half"] == half))
            fields = kit[half] | {"possession": halves[match, half]["possession"]}
            table[rows] = half_features(fields, event_table(fields), data["cutoff"][rows])
    return table


def held_out(
    nb: dict, data: dict, features: np.ndarray, scored_rows: np.ndarray, label: str = "phase"
) -> tuple[dict, list[dict]]:
    """The held-out forecasts at the scored rows, named after `label`: a ridge (alpha chosen by leaving each training
    match out) and a random forest on the control features and `features`, fitted on the other matches' training
    rows; and the ridge's alpha per held-out match."""
    inputs = np.hstack([data["graph"], features])
    targets = data["control_targets"].astype(float)
    usable = data["trained"] & np.isfinite(targets).all(axis=1)
    forecasts = {f"{label}, {model}": np.full(nb["targets"].shape, np.nan) for model in ("ridge", "forest")}
    matches, choices = nb["cutoffs"]["match"].to_numpy(), []
    for match in nb["MATCHES"]:
        training = usable & (data["match"] != match)
        inner = {alpha: [] for alpha in ALPHAS}
        for other in nb["MATCHES"]:
            if other == match:
                continue
            fit, check = training & (data["match"] != other), training & (data["match"] == other)
            for alpha in ALPHAS:
                model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(inputs[fit], targets[fit])
                inner[alpha].append(np.abs(model.predict(inputs[check])[:, 10:] - targets[check, 10:]))
        alpha = min(ALPHAS, key=lambda alpha: np.vstack(inner[alpha]).mean())
        test = matches == match
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(inputs[training], targets[training])
        forecasts[f"{label}, ridge"][test] = ridge.predict(inputs[scored_rows[test]])
        forest = RandomForestRegressor(300, min_samples_leaf=50, max_features=0.33, n_jobs=-1, random_state=0)
        forest.fit(inputs[training], targets[training])
        forecasts[f"{label}, forest"][test] = forest.predict(inputs[scored_rows[test]])
        choices.append({"held out": match, "ridge alpha": alpha})
        print(f"{label}, held out {match}", flush=True)
    return forecasts, choices
