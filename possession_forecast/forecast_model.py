"""Possession forecast: Home (1) or Away (2) for each of the next 1,000 frames after the cutoff. Task 1 of the
submission; the control model (pitch_control_forecast/graph_stack.py) also uses its forecast in its second stage.

Acknowledgements: We used Claude Code to help fix the reading of the course kit's input (_is_kit_dict, _kit_arrays) and
to write its tests (tests/test_forecast_model.py), and I validated the results by trying to evaluate the results on
public data. We also used Claude Code to help add the recent-event features (event_table, event_features), the Poisson
model of the number of switches (ForecastModel.switches, poisson_median) and the reading of the weights and the flip
threshold from forecast_weights.npz, and I validated the results by running and evaluating the metrics on the public data.

    model = ForecastModel(submission_dir)
    labels = model.predict(tracking)          # int array, shape (1000,), frame order preserved

How it works
  1. Label per frame. Logistic models give P(the side in possession at the cutoff still has the ball k frames later) for
     k = 25, 50, ..., 250 (1 s to 10 s). A frame gets the current side while that probability is >= 0.5, the other side
     otherwise; after 10 s the label reached at 10 s is held. Beyond 10 s nothing tested beats holding.
     These models use the 50 features of compute_features, the recent events (event_features) and whether the side in
     possession is the home side (own_is_home), and were trained on a cutoff every second of every half.
  2. Number of switches. The sequence is brought to a number of label changes: by merging its shortest segments, or
     with single-frame flips placed late in the window, where the label is least certain, at a cost of one frame each.
     The number is the median of a Poisson distribution whose rate a Poisson regression (log link) predicts from the
     50 features; it was trained on the cutoffs with the ball in play over the 40 s before them.
The weights are read from forecast_weights.npz in submission_dir, written by pipelines/possession.py (python3 main.py
possession); the other ways of training it that were compared are in archived_experiments/possession_forecast/.
They may set another flip threshold than 0.5 (labels_threshold). Without positions the label is held; without events
their features take their training medians. Without the weights file, or when the input cannot be read, the model
falls back to holding the last known label with two switches.

`tracking` can be the course kit's dict of arrays (possession, active, ball, and home / away of shape (frames, players,
2), over the half up to the cutoff), a pandas DataFrame in long format (one row per object and frame, as in the DFL
positions XML: an object id column, a frame column, x, y, the ball's BallPossession and BallStatus, and a home / away
column for players), a DataFrame in wide format (one row per frame, ball_x / ball_y / possession columns and
<player>_x / <player>_y columns), or a dict of arrays with the keys of ForecastModel.predict_from_arrays. Only numpy is
required; pandas is used if the input is a DataFrame.
"""

import json, os
import numpy as np

FPS, N_FUTURE = 25, 1000
WEIGHTS_FILE = "forecast_weights.npz"
VEL_LAG = 5  # frames between the two snapshots used for velocities (0.2 s)
HIST_WINDOWS = (250, 1000, 3000)  # frames: 10 s, 40 s, 2 min
GRID = tuple(range(25, 251, 25))  # horizons (frames) with their own model; the label at 250 is held afterwards
SWITCHES = 2  # label changes of the fallback forecast: the median number in the training windows
BALL_IDS = ("DFL-OBJ-0000XT", "BALL", "ball", "Ball")
HIST_FEATURES = [
    "in_play",
    "log_flag_age",
    "log_dead_age",
    "log_play_age",
    "log_prev_run",
    "log_prev2_run",
    "sw_10s",
    "sw_40s",
    "sw_2min",
    "inplay_10s",
    "inplay_40s",
    "inplay_2min",
    "own_share_40s",
    "own_share_2min",
    "own_share_5min",
    "own_share_all",
    "sw_rate_all",
]
GEO_FEATURES = [
    "depth",
    "wide",
    "ball_speed",
    "ball_fwd",
    "log_own_d",
    "log_opp_d",
    "d_diff",
    "log_own_d2",
    "log_opp_d2",
    "own_in5",
    "opp_in5",
    "own_in10",
    "opp_in10",
    "d_diff_05",
    "d_diff_1",
    "d_diff_2",
    "log_opp_d_1",
    "log_own_d_1",
    "log_car_opp_d",
    "car_opp_closing",
    "car_speed",
    "car_fwd",
    "mates_in10",
    "mates_ahead",
    "opp_ahead",
    "pressure_car",
    "pressure_ball",
    "own_centroid",
    "opp_centroid",
    "opp_line",
    "own_back",
    "own_width",
    "opp_width",
]
FEATURES = HIST_FEATURES + GEO_FEATURES
LAST_EVENT_TYPES = {
    "Play": "play",
    "TacklingGame": "tackle",
    "OtherBallAction": "other",
    "BallClaiming": "claim",
    "ShotAtGoal": "shot",
}
LAST_EVENT_FEATURES = [f"e_last_{short}_{side}" for short in LAST_EVENT_TYPES.values() for side in ("own", "opp")]
LAST_PASS_FAILED_FEATURES = [f"e_last_play_{side}_failed" for side in ("own", "opp")]
EVENT_FEATURES = (
    [
        "e_log_since_last",
        "e_last_own",
        "e_last_play",
        "e_last_tackle",
        "e_last_claim",
        "e_events_10s",
        "e_own_plays_10s",
        "e_opp_plays_10s",
        "e_own_failed_plays_10s",
        "e_opp_failed_plays_10s",
        "e_own_tackles_won_10s",
        "e_opp_tackles_won_10s",
        "e_possession_changes_10s",
    ]
    + LAST_EVENT_FEATURES
    + LAST_PASS_FAILED_FEATURES
)
SIDE_FEATURES = ["own_is_home"]
ALL_FEATURES = FEATURES + EVENT_FEATURES + SIDE_FEATURES
KIT_EVENT_FIELDS = ("event_time", "event_available_time", "event_type", "event_attributes", "home_ids", "away_ids")
RECENT_S = 10.0  # seconds of events counted by event_features
NO_EVENT_S = 600.0  # seconds since the last event when there is none


# ----------------------------------------------------------------------------------------------------------------------
# features for one cutoff (pipelines/possession.py trains on these functions, so training and prediction cannot differ)
# ----------------------------------------------------------------------------------------------------------------------
def _run_lengths_back(v):
    # lengths (frames) of the current run of equal values and of the two runs before it; 9999 where there is none
    n = len(v)
    starts = np.r_[0, np.flatnonzero(v[1:] != v[:-1]) + 1]
    ends = np.r_[starts[1:], n]
    L = (ends - starts)[::-1]
    return int(L[0]), (int(L[1]) if len(L) > 1 else 9999), (int(L[2]) if len(L) > 2 else 9999)


def attack_sign_home(home, away):
    # +1 if the home side attacks towards +x: the deepest player at each end is almost always a goalkeeper
    h, a = home[~np.isnan(home[:, 0]), 0], away[~np.isnan(away[:, 0]), 0]
    if len(h) == 0 or len(a) == 0:
        return 1.0
    return 1.0 if (a.min() - h.min()) + (a.max() - h.max()) > 0 else -1.0


def compute_features(lab, ip=None, bx=None, by=None, home_now=None, home_prev=None, away_now=None, away_prev=None):
    """Feature vector (order = FEATURES) for one cutoff.
    lab: possession history up to and including the cutoff frame, 1 = home, 2 = away; ip: ball in play 0/1 (same
    length); bx, by: ball position history (same length); *_now / *_prev: (players, 2) positions at the cutoff and
    VEL_LAG frames earlier, NaN for players not on the pitch. Everything is seen from the side in possession at the
    cutoff ('own'). Geometry features are NaN when positions are not given."""
    f = dict.fromkeys(FEATURES, np.nan)
    lab = np.asarray(lab)
    n = len(lab)
    cur = lab[-1]
    ip = np.ones(n, dtype=int) if ip is None else np.asarray(ip).astype(int)
    # ---- possession-flag and ball-status history ----
    age, prev, prev2 = _run_lengths_back(lab)
    ipage = _run_lengths_back(ip)[0]
    f["in_play"] = float(ip[-1])
    f["log_flag_age"] = np.log1p(min(age, 7500))
    f["log_dead_age"] = np.log1p(min(ipage, 7500)) if ip[-1] == 0 else 0.0
    f["log_play_age"] = np.log1p(min(ipage, 7500)) if ip[-1] == 1 else 0.0
    f["log_prev_run"] = np.log1p(min(prev, 7500))
    f["log_prev2_run"] = np.log1p(min(prev2, 7500))
    chg = lab[1:] != lab[:-1]
    for w, k in zip(HIST_WINDOWS, ("10s", "40s", "2min")):
        f["sw_" + k] = float(chg[-w:].sum())
        f["inplay_" + k] = float(ip[-w:].mean())
    own = lab == cur
    f["own_share_40s"] = float(own[-1000:].mean())
    f["own_share_2min"] = float(own[-3000:].mean())
    f["own_share_5min"] = float(own[-7500:].mean())
    f["own_share_all"] = float(own.mean())
    f["sw_rate_all"] = float(chg.sum()) / n * 1000
    if home_now is None or away_now is None or bx is None or by is None:
        return np.array([f[c] for c in FEATURES], dtype=float)
    # ---- geometry at the cutoff ----
    bx, by = np.asarray(bx, float), np.asarray(by, float)
    home_now, away_now = np.asarray(home_now, float), np.asarray(away_now, float)
    home_prev = home_now if home_prev is None else np.asarray(home_prev, float)
    away_prev = away_now if away_prev is None else np.asarray(away_prev, float)
    a_home = attack_sign_home(home_now, away_now)
    att = a_home if cur == 1 else -a_home
    ownp, ownq, oppp, oppq = (
        (home_now, home_prev, away_now, away_prev) if cur == 1 else (away_now, away_prev, home_now, home_prev)
    )
    ko, kp = ~np.isnan(ownp[:, 0]), ~np.isnan(oppp[:, 0])
    ownp, ownq, oppp, oppq = ownp[ko], ownq[ko], oppp[kp], oppq[kp]
    if len(ownp) < 3 or len(oppp) < 3 or np.isnan(bx[-1]) or np.isnan(by[-1]):
        return np.array([f[c] for c in FEATURES], dtype=float)
    dt = VEL_LAG / FPS  # velocities are clipped: raw tracking has glitches
    ownv = np.clip(np.nan_to_num((ownp - ownq) / dt), -12, 12)
    oppv = np.clip(np.nan_to_num((oppp - oppq) / dt), -12, 12)
    b = np.array([bx[-1], by[-1]])
    j = len(bx) - 1 - VEL_LAG
    bv = (
        np.clip(np.array([bx[-1] - bx[j], by[-1] - by[j]]) / dt, -40, 40)
        if j >= 0 and not np.isnan(bx[j])
        else np.zeros(2)
    )
    f["depth"] = b[0] * att
    f["wide"] = abs(b[1])
    f["ball_speed"] = float(np.hypot(*bv))
    f["ball_fwd"] = bv[0] * att
    do, dp = np.hypot(*(ownp - b).T), np.hypot(*(oppp - b).T)  # distances to the ball
    so, sp = np.sort(do), np.sort(dp)
    f["log_own_d"] = np.log(max(so[0], 0.1))
    f["log_opp_d"] = np.log(max(sp[0], 0.1))
    f["d_diff"] = np.clip(sp[0] - so[0], -30, 30)
    f["log_own_d2"] = np.log(max(so[1], 0.1))
    f["log_opp_d2"] = np.log(max(sp[1], 0.1))
    f["own_in5"] = float((do < 5).sum())
    f["opp_in5"] = float((dp < 5).sum())
    f["own_in10"] = float((do < 10).sum())
    f["opp_in10"] = float((dp < 10).sum())
    for h, k in ((0.5, "05"), (1.0, "1"), (2.0, "2")):  # who is nearer to where ball and players are heading
        bh = b + bv * h
        doh = np.hypot(*(ownp + ownv * min(h, 1.0) - bh).T).min()
        dph = np.hypot(*(oppp + oppv * min(h, 1.0) - bh).T).min()
        f["d_diff_" + k] = np.clip(dph - doh, -30, 30)
        if k == "1":
            f["log_opp_d_1"] = np.log(max(dph, 0.1))
            f["log_own_d_1"] = np.log(max(doh, 0.1))
    c = int(np.argmin(do))
    car, carv = ownp[c], ownv[c]  # carrier = own player nearest the ball
    dc = np.hypot(*(oppp - car).T)
    o = int(np.argmin(dc))
    u = (car - oppp[o]) / max(dc[o], 0.1)
    f["log_car_opp_d"] = np.log(max(dc[o], 0.1))
    f["car_opp_closing"] = float((oppv[o] - carv) @ u)
    f["car_speed"] = float(np.hypot(*carv))
    f["car_fwd"] = carv[0] * att
    dm = np.hypot(*(ownp - car).T)
    mate = np.arange(len(ownp)) != c
    f["mates_in10"] = float((dm[mate] < 10).sum())
    f["mates_ahead"] = float((((ownp[mate, 0] - b[0]) * att) > 0).sum())
    f["opp_ahead"] = float((((oppp[:, 0] - b[0]) * att) > 0).sum())
    f["pressure_car"] = float(np.exp(-dc / 5).sum())
    f["pressure_ball"] = float(np.exp(-dp / 5).sum())
    f["own_centroid"] = ownp[:, 0].mean() * att
    f["opp_centroid"] = oppp[:, 0].mean() * att
    f["opp_line"] = np.sort(oppp[:, 0] * att)[-2]  # deepest opponent bar the keeper
    f["own_back"] = np.sort(ownp[:, 0] * att)[1]
    f["own_width"] = ownp[:, 1].std()
    f["opp_width"] = oppp[:, 1].std()
    return np.array([f[c] for c in FEATURES], dtype=float)


def event_table(tracking):
    """One entry per event of the kit's dict `tracking`: time, available time, type, the side that acted (1 home,
    2 away, 0 unknown; for a tackle its winner), whether a pass failed and whether a tackle changed possession. A
    club is matched to its side through the events that name both a player and a club."""
    sides = {player: 1 for player in tracking["home_ids"]} | {player: 2 for player in tracking["away_ids"]}
    attributes = [json.loads(text) for text in tracking["event_attributes"]]
    club_side = {}
    for item in attributes:
        if item.get("Player") in sides and "Team" in item:
            club_side.setdefault(item["Team"], sides[item["Player"]])
    acted = []
    for item in attributes:
        player, club = item.get("Winner", item.get("Player")), item.get("WinnerTeam", item.get("Team"))
        acted.append(sides.get(player, club_side.get(club, 0)))
    return {
        "time": np.asarray(tracking["event_time"], float),
        "available": np.asarray(tracking["event_available_time"], float),
        "type": np.asarray(tracking["event_type"], str),
        "side": np.array(acted, dtype=int),
        "failed": np.array([item.get("Evaluation") == "unsuccessful" for item in attributes], dtype=bool),
        "possession_change": np.array([item.get("PossessionChange") == "true" for item in attributes], dtype=bool),
    }


def event_features(events, cutoff_time, current):
    """EVENT_FEATURES at `cutoff_time` (s) from event_table's `events`, seen from the side `current` (1 or 2) in
    possession, using only the events that happened and were available by then (as the kit's history.prefix keeps
    them): the time since the last event, who acted in it and its type, one flag per type of LAST_EVENT_TYPES and side
    of the last event ('own' the side `current`, 'opp' the other), whether it was a failed pass of either side, and
    counts over the last RECENT_S seconds."""
    known = (events["time"] <= cutoff_time) & (events["available"] <= cutoff_time)
    time, kind, side = events["time"][known], events["type"][known], events["side"][known]
    failed, changed = events["failed"][known], events["possession_change"][known]
    recent = time > cutoff_time - RECENT_S
    own, opponent = side == current, side == 3 - current
    plays, tackles = kind == "Play", kind == "TacklingGame"
    last = int(np.argmax(time)) if len(time) else None
    features = {
        "e_log_since_last": np.log1p(cutoff_time - time[last] if last is not None else NO_EVENT_S),
        "e_last_own": float(own[last]) if last is not None and side[last] else np.nan,
        "e_last_play": float(last is not None and plays[last]),
        "e_last_tackle": float(last is not None and tackles[last]),
        "e_last_claim": float(last is not None and kind[last] == "BallClaiming"),
        "e_events_10s": recent.sum(),
        "e_own_plays_10s": (recent & plays & own).sum(),
        "e_opp_plays_10s": (recent & plays & opponent).sum(),
        "e_own_failed_plays_10s": (recent & plays & own & failed).sum(),
        "e_opp_failed_plays_10s": (recent & plays & opponent & failed).sum(),
        "e_own_tackles_won_10s": (recent & tackles & own).sum(),
        "e_opp_tackles_won_10s": (recent & tackles & opponent).sum(),
        "e_possession_changes_10s": (recent & tackles & changed).sum(),
    }
    last_type = LAST_EVENT_TYPES.get(str(kind[last])) if last is not None else None
    last_side = {current: "own", 3 - current: "opp"}.get(int(side[last])) if last is not None else None
    for name in LAST_EVENT_FEATURES:
        features[name] = float(name == f"e_last_{last_type}_{last_side}")
    for name in LAST_PASS_FAILED_FEATURES:
        features[name] = float(name == f"e_last_{last_type}_{last_side}_failed" and bool(failed[last]))
    return np.array([features[name] for name in EVENT_FEATURES], dtype=float)


def feature_values(
    lab,
    ip=None,
    bx=None,
    by=None,
    home_now=None,
    home_prev=None,
    away_now=None,
    away_prev=None,
    events=None,
    cutoff_time=None,
):
    """{name: value} of ALL_FEATURES at the cutoff: compute_features' (arguments as there, `lab` without gaps),
    event_features' (`events` from event_table, `cutoff_time` in s; NaN without events) and own_is_home (1 if the side
    in possession at the cutoff is the home side, 0 if not)."""
    values = dict(zip(FEATURES, compute_features(lab, ip, bx, by, home_now, home_prev, away_now, away_prev)))
    if events is not None and cutoff_time is not None:
        values |= dict(zip(EVENT_FEATURES, event_features(events, cutoff_time, int(lab[-1]))))
    else:
        values |= dict.fromkeys(EVENT_FEATURES, np.nan)
    values["own_is_home"] = float(lab[-1] == 1)
    return values


# ----------------------------------------------------------------------------------------------------------------------
# from probabilities to a sequence of 1,000 labels
# ----------------------------------------------------------------------------------------------------------------------
def count_switches(seq):
    return int((seq[1:] != seq[:-1]).sum())


def assemble_sequence(cur, p_same, n_switches, blip_len=1, threshold=0.5):
    """cur: label at the cutoff (1 or 2); p_same: P(same side) at each horizon of GRID; n_switches: target number of
    adjacent-label changes inside the 1,000 frames; the other side is predicted where p_same is below `threshold`.
    Returns the int array of labels."""
    other = 3 - cur
    seq = np.full(N_FUTURE, cur, dtype=int)
    for i, k in enumerate(GRID):  # frames (k-25, k] take the decision at horizon k
        if p_same[i] < threshold:
            seq[k - 25 : k] = other
    seq[GRID[-1] :] = seq[GRID[-1] - 1]  # hold after the last modelled horizon
    n_switches = int(max(0, min(n_switches, 40)))
    while count_switches(seq) > n_switches:  # too many: absorb the shortest segment into its neighbour
        starts = np.r_[0, np.flatnonzero(seq[1:] != seq[:-1]) + 1]
        ends = np.r_[starts[1:], N_FUTURE]
        i = int(np.argmin(ends - starts))
        seq[starts[i] : ends[i]] = seq[starts[i] - 1] if i > 0 else seq[ends[i]]
    need = n_switches - count_switches(seq)
    if need > 0:  # too few: short flips late in the window, 2 switches each
        n_blips, odd = need // 2, need % 2
        lo = max(GRID[-1] + 2 * blip_len, 300)
        hi = N_FUTURE - 3 * blip_len - 2
        for pos in np.linspace(lo, hi, n_blips + 2)[1:-1].astype(int) if n_blips else []:
            seq[pos : pos + blip_len] = 3 - seq[pos - 1]
        if odd:
            seq[-blip_len:] = 3 - seq[-blip_len - 1]  # one more switch: flip the tail
    return seq


def poisson_median(rate):
    """The median of a Poisson distribution with mean `rate`: the smallest k with P(X <= k) >= 0.5."""
    k, probability = 0, np.exp(-rate)
    total = probability
    while total < 0.5:
        k += 1
        probability *= rate / k  # P(X = k) from P(X = k - 1)
        total += probability
    return k


# ----------------------------------------------------------------------------------------------------------------------
# reading `tracking`
# ----------------------------------------------------------------------------------------------------------------------
def _find(cols, names):
    low = {str(c).lower().replace("_", "").replace(" ", ""): c for c in cols}
    for nm in names:
        if nm in low:
            return low[nm]
    return None


def _lower(values):
    # lower-cased strings of a column, via its distinct values (fast on millions of rows)
    import pandas as pd

    codes, uniques = pd.factorize(np.asarray(values, dtype=object), use_na_sentinel=False)
    return np.array([str(u).lower() for u in uniques], dtype=object)[codes]


def _to_label(v):
    # possession values -> 1 (home) / 2 (away); anything else NaN
    out = np.full(len(v), np.nan)
    s = np.asarray(v)
    if s.dtype.kind in "fiu":
        out[s == 1] = 1
        out[s == 2] = 2
    else:
        s = np.char.lower(s.astype(str))
        out[np.isin(s, ["1", "1.0", "home", "h"])] = 1
        out[np.isin(s, ["2", "2.0", "away", "a"])] = 2
    return out


def _to_inplay(v):
    s = np.asarray(v)
    if s.dtype.kind in "fiub":
        return (np.nan_to_num(s.astype(float), nan=1.0) > 0).astype(int)
    s = np.char.lower(s.astype(str))
    return np.isin(s, ["1", "1.0", "true", "alive", "inplay", "in_play"]).astype(int)


def _ffill(a):
    a = np.asarray(a, float).copy()
    ok = ~np.isnan(a)
    if not ok.any():
        return a
    idx = np.maximum.accumulate(np.where(ok, np.arange(len(a)), 0))
    a = a[idx]
    a[: np.argmax(ok)] = a[np.argmax(ok)]
    return a


def _is_normalised(*arrays):
    # True if positions look normalised to 0..1 instead of DFL metres (pitch centre = 0, 0)
    flat = np.concatenate([np.ravel(a) for a in arrays if a is not None])
    flat = flat[~np.isnan(flat)]
    return (len(flat) > 0) and (np.abs(flat).max() <= 1.5) and (flat.min() >= -0.01)


def _is_kit_dict(tracking):
    # the course kit's input: a dict of arrays over the half so far, with players as (frames, players, 2)
    return isinstance(tracking, dict) and "possession" in tracking and np.ndim(tracking.get("home")) == 3


def _kit_arrays(tracking):
    """Map the course kit's dict onto the arrays of ForecastModel.predict_from_arrays.

    tracking: dict with possession (T,) 1 = home, 2 = away, 0 = unavailable; active (T,) bool; ball (T, 2);
    home, away (T, P, 2), NaN for players off the pitch; coordinates in metres, pitch centre (0, 0).
    Returns the dict of arrays; possession 0 becomes NaN, which predict_from_arrays fills from the frames before.
    Player positions VEL_LAG frames before the cutoff are None when the history is shorter than that. The events
    (event_table) and cutoff time are None when the dict does not hold them."""
    ball = np.asarray(tracking["ball"], float)
    home = np.asarray(tracking["home"], float)
    away = np.asarray(tracking["away"], float)
    previous = len(ball) - 1 - VEL_LAG
    return {
        "lab": _to_label(tracking["possession"]),
        "ip": _to_inplay(tracking["active"]),
        "bx": ball[:, 0],
        "by": ball[:, 1],
        "home_now": home[-1],
        "home_prev": home[previous] if previous >= 0 else None,
        "away_now": away[-1],
        "away_prev": away[previous] if previous >= 0 else None,
        "events": event_table(tracking) if all(name in tracking for name in KIT_EVENT_FIELDS) else None,
        "cutoff_time": float(tracking["cutoff_time"]) if "cutoff_time" in tracking else None,
    }


def parse_tracking(tracking):
    """Returns a dict with lab, ip, bx, by (history arrays, frame order) and home_now, home_prev, away_now, away_prev
    (or None where the input does not hold them)."""
    if isinstance(tracking, dict) and "lab" in tracking:
        return {k: tracking.get(k) for k in ["lab", "ip", "bx", "by", "home_now", "home_prev", "away_now", "away_prev"]}
    if _is_kit_dict(tracking):
        return _kit_arrays(tracking)
    if isinstance(tracking, (tuple, list)) and len(tracking) and hasattr(tracking[0], "columns"):
        import pandas as pd

        tracking = pd.concat(list(tracking), ignore_index=True)
    if isinstance(tracking, dict):
        import pandas as pd

        tracking = pd.DataFrame(tracking)
    df = tracking
    cols = list(df.columns)
    c_poss = _find(cols, ["ballpossession", "possession", "ballowningteam", "ballowningteamid", "poss"])
    c_stat = _find(cols, ["ballstatus", "inplay", "ballstate", "status"])
    c_frame = _find(cols, ["frame", "n", "frameid", "framenumber", "frameidx"])
    c_half = _find(cols, ["half", "gamesection", "period", "periodid", "section"])
    c_obj = _find(cols, ["person", "personid", "objectid", "playerid", "object", "player", "id"])
    c_x, c_y = _find(cols, ["x"]), _find(cols, ["y"])
    if c_half is not None:  # keep the half the cutoff is in
        df = df[(df[c_half] == df[c_half].iloc[-1]).to_numpy()]
    out = dict.fromkeys(["lab", "ip", "bx", "by", "home_now", "home_prev", "away_now", "away_prev"])
    long_format = c_obj is not None and c_x is not None and c_frame is not None  # one row per object and frame
    if long_format:
        c_side = _find(cols, ["side", "homeaway", "teamside", "ground", "team", "teamid"])
        obj = _lower(df[c_obj])
        side = _lower(df[c_side]) if c_side is not None else None
        is_ball = np.isin(obj, [b.lower() for b in BALL_IDS])
        if side is not None:
            is_ball |= side == "ball"
        if not is_ball.any() and c_poss is not None:
            is_ball = df[c_poss].notna().to_numpy()
        ball = df[is_ball].sort_values(c_frame, kind="stable")
        frames = ball[c_frame].to_numpy()
        out["lab"] = _to_label(ball[c_poss].to_numpy()) if c_poss is not None else None
        out["ip"] = _to_inplay(ball[c_stat].to_numpy()) if c_stat is not None else None
        out["bx"], out["by"] = ball[c_x].to_numpy(float), ball[c_y].to_numpy(float)
        if side is not None and len(frames):
            pl, side, fr = df[~is_ball], side[~is_ball], df[c_frame].to_numpy()[~is_ball]
            t = frames[-1]
            if not np.isin(side[fr == t], ["home", "away"]).all():  # team ids instead of home / away
                side = _sides_from_data(pl, fr, side, ball, frames, out["lab"], c_x, c_y)
            now, prev, s_now = pl[fr == t], pl[fr == t - VEL_LAG], side[fr == t]
            prev_xy = prev.set_index(c_obj)[[c_x, c_y]]
            prev_xy = prev_xy[~prev_xy.index.duplicated()].reindex(now[c_obj].to_numpy()).to_numpy(float)
            xy = now[[c_x, c_y]].to_numpy(float)
            for s in ("home", "away"):
                out[s + "_now"], out[s + "_prev"] = xy[s_now == s], prev_xy[s_now == s]
    else:  # wide format: one row per frame
        if c_frame is not None:
            df = df.sort_values(c_frame, kind="stable")
        out["lab"] = _to_label(df[c_poss].to_numpy()) if c_poss is not None else None
        out["ip"] = _to_inplay(df[c_stat].to_numpy()) if c_stat is not None else None
        cbx, cby = _find(cols, ["ballx", "bx"]), _find(cols, ["bally", "by"])
        if cbx is not None:
            out["bx"], out["by"] = df[cbx].to_numpy(float), df[cby].to_numpy(float)
        xs = [c for c in cols if str(c).lower().endswith("_x") and not str(c).lower().startswith("ball")]
        tail = df.iloc[[-1 - VEL_LAG, -1]] if len(df) > VEL_LAG else df.iloc[[-1, -1]]
        for s in ("home", "away"):
            sx = [c for c in xs if s in str(c).lower()]
            if sx:
                sy = [str(c)[:-1] + ("y" if str(c)[-1] == "x" else "Y") for c in sx]
                out[s + "_prev"] = np.stack([tail[sx].iloc[0].to_numpy(float), tail[sy].iloc[0].to_numpy(float)], 1)
                out[s + "_now"] = np.stack([tail[sx].iloc[1].to_numpy(float), tail[sy].iloc[1].to_numpy(float)], 1)
    if out["bx"] is not None and _is_normalised(out["bx"], out["home_now"], out["away_now"]):
        out["bx"], out["by"] = out["bx"] * 105 - 52.5, out["by"] * 68 - 34
        for k in ("home_now", "home_prev", "away_now", "away_prev"):
            if out[k] is not None:
                out[k] = out[k] * np.array([105, 68]) - np.array([52.5, 34])
    return out


def _sides_from_data(pl, fr, team, ball, frames, lab, c_x, c_y):
    # two team ids, no home / away column: the team whose player is nearest the ball when the label is 1 is the home
    # team (referees and other ids are left out: the two ids with most objects at the last frame are the teams)
    last = team[fr == frames[-1]]
    names, counts = np.unique(last[~np.isin(last, ["nan", "none", ""])], return_counts=True)
    ids = list(names[np.argsort(-counts)][:2])
    if len(ids) < 2 or lab is None:
        return np.where(team == (ids[0] if ids else ""), "home", "other")
    common = np.intersect1d(frames, fr)  # frames that hold both the ball and players
    sample = common[np.linspace(0, len(common) - 1, min(400, len(common))).astype(int)] if len(common) else common
    keep = np.isin(fr, sample)
    fr_s, team_s = fr[keep], team[keep]
    px, py = pl[c_x].to_numpy(float)[keep], pl[c_y].to_numpy(float)[keep]
    bx, by, at = ball[c_x].to_numpy(float), ball[c_y].to_numpy(float), {f: i for i, f in enumerate(frames)}
    votes = 0
    for fno in sample:
        i = at[fno]
        m = fr_s == fno
        if np.isnan(lab[i]):
            continue
        d = np.hypot(px[m] - bx[i], py[m] - by[i])
        if np.isnan(d).all():
            continue
        votes += 1 if (team_s[m][int(np.nanargmin(d))] == ids[0]) == (lab[i] == 1) else -1
    home, away = (ids[0], ids[1]) if votes >= 0 else (ids[1], ids[0])
    return np.where(team == home, "home", np.where(team == away, "away", "other"))


# ----------------------------------------------------------------------------------------------------------------------
# the model
# ----------------------------------------------------------------------------------------------------------------------
def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


class ForecastModel:
    def __init__(self, submission_dir=".", weights=None, blip_len=1, strict=False):
        """`weights`: the arrays of WEIGHTS_FILE (labels_* for probabilities, count_* for switches, labels_threshold);
        read from submission_dir when not given. strict=True re-raises errors met while reading `tracking` (for
        tests); by default predict() never fails."""
        self.submission_dir = submission_dir
        self.blip_len = blip_len
        self.weights = weights
        self.strict = strict
        self.last_error = None
        path = os.path.join(str(submission_dir), WEIGHTS_FILE)
        if weights is None and os.path.exists(path):
            with np.load(path, allow_pickle=False) as stored:
                self.weights = {name: stored[name] for name in stored.files}
        self.threshold = float((self.weights or {}).get("labels_threshold", 0.5))  # flip threshold, 0.5 unless stored

    # -- the three levels of the interface: tracking -> arrays -> features -> labels --
    def predict(self, tracking):
        try:
            self.last_error = None
            return self.predict_from_arrays(**parse_tracking(tracking))
        except Exception as err:  # never fail a submission: hold the last label
            if self.strict:
                raise
            self.last_error = repr(err)
            return self._fallback(tracking)

    def predict_from_arrays(
        self,
        lab,
        ip=None,
        bx=None,
        by=None,
        home_now=None,
        home_prev=None,
        away_now=None,
        away_prev=None,
        events=None,
        cutoff_time=None,
    ):
        lab = np.asarray(lab, float)
        keep = ~np.isnan(lab)
        if not keep.any():
            return assemble_sequence(1, np.ones(len(GRID)), SWITCHES, self.blip_len)
        lab = _ffill(lab).astype(int)
        values = feature_values(lab, ip, bx, by, home_now, home_prev, away_now, away_prev, events, cutoff_time)
        return self.predict_from_features(int(lab[-1]), values)

    def predict_from_features(self, cur, values):
        """The label sequence from the label `cur` at the cutoff and the {name: value} of feature_values."""
        if self.weights is None:
            return assemble_sequence(cur, np.ones(len(GRID)), SWITCHES, self.blip_len)
        return assemble_sequence(cur, self.probabilities(values), self.switches(values), self.blip_len, self.threshold)

    def probabilities(self, values):
        """P(same side) at each horizon of GRID (the 'labels' models) from the {name: value} of feature_values.
        Without positions the label is held (P = 1)."""
        if all(np.isnan(values[name]) for name in GEO_FEATURES):
            return np.ones(len(GRID))
        return _sigmoid(self._linear("labels", values))

    def switches(self, values):
        """The number of label changes in the window, from the {name: value} of feature_values: the median of a
        Poisson distribution with the rate the 'count' model (a Poisson regression) predicts."""
        return poisson_median(np.exp(float(self._linear("count", values))))

    def _linear(self, model, values):
        # the linear score of each regression of `model` ('labels' or 'count') on its standardised features, missing
        # ones filled with their training medians
        w = {
            name.removeprefix(model + "_"): value
            for name, value in self.weights.items()
            if name.startswith(model + "_")
        }
        x = np.array([values.get(name, np.nan) for name in w["features"]], dtype=float)
        x = np.where(np.isnan(x), w["fill"], x)
        return w["coef"] @ ((x - w["mean"]) / w["sd"]) + w["intercept"]

    def _fallback(self, tracking):
        cur = 1
        try:
            a = parse_tracking(tracking)
            lab = np.asarray(a["lab"], float)
            lab = lab[~np.isnan(lab)]
            if len(lab):
                cur = int(lab[-1])
        except Exception:
            pass
        return assemble_sequence(cur, np.ones(len(GRID)), SWITCHES, self.blip_len)
