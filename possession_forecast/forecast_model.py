"""Possession forecast: Home (1) or Away (2) for each of the next 1,000 frames after the cutoff.

Acknowledgements: We used Claude Code to help fix the reading of the course kit's input (_is_kit_dict, _kit_arrays) and
to write its tests (tests/test_forecast_model.py), and I validated the results by trying to evaluate the results on public data.

    model = ForecastModel(submission_dir)
    labels = model.predict(tracking)          # int array, shape (1000,), frame order preserved

How it works
  1. Label per frame. Logistic models give P(the side in possession at the cutoff still has the ball k frames later) for
     k = 25, 50, ..., 250 (1 s to 10 s). A frame gets the current side while that probability is >= 0.5, the other side
     otherwise; after 10 s the label reached at 10 s is held. Beyond 10 s nothing tested beats holding.
  2. Number of switches. An ordinal logistic model gives the median number of label changes in the window. The sequence is
     brought to that count with single-frame flips placed late in the window, where the label is least certain, so the
     switch count is matched at a cost of one frame each.
The weights are read from forecast_weights.json in submission_dir (written by the training notebook, Part P). Without that
file, or when the input cannot be read, the model falls back to holding the last known label with two switches.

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
VEL_LAG = 5  # frames between the two snapshots used for velocities (0.2 s)
HIST_WINDOWS = (250, 1000, 3000)  # frames: 10 s, 40 s, 2 min
GRID = tuple(range(25, 251, 25))  # horizons (frames) with their own model; the label at 250 is held afterwards
MAX_SWITCHES = 9  # ordinal thresholds: P(switches > j) for j = 0 .. MAX_SWITCHES - 1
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


# ----------------------------------------------------------------------------------------------------------------------
# features for one cutoff (the training notebook calls the same function, so training and prediction cannot drift apart)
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
    lab: possession history up to and including the cutoff frame, 1 = home, 2 = away; ip: ball in play 0/1 (same length);
    bx, by: ball position history (same length); *_now / *_prev: (players, 2) positions at the cutoff and VEL_LAG frames
    earlier, NaN for players not on the pitch. Everything is seen from the side in possession at the cutoff ('own').
    Geometry features are NaN when positions are not given."""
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


# ----------------------------------------------------------------------------------------------------------------------
# from probabilities to a sequence of 1,000 labels
# ----------------------------------------------------------------------------------------------------------------------
def count_switches(seq):
    return int((seq[1:] != seq[:-1]).sum())


def assemble_sequence(cur, p_same, n_switches, blip_len=1):
    """cur: label at the cutoff (1 or 2); p_same: P(same side) at each horizon of GRID; n_switches: target number of
    adjacent-label changes inside the 1,000 frames. Returns the int array of labels."""
    other = 3 - cur
    seq = np.full(N_FUTURE, cur, dtype=int)
    for i, k in enumerate(GRID):  # frames (k-25, k] take the decision at horizon k
        if p_same[i] < 0.5:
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
    Player positions VEL_LAG frames before the cutoff are None when the history is shorter than that."""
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
    if (
        c_obj is not None and c_x is not None and c_frame is not None
    ):  # ---- long format: one row per object and frame ----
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
            if not np.isin(
                side[fr == t], ["home", "away"]
            ).all():  # team ids instead of home / away: decide from the data
                side = _sides_from_data(pl, fr, side, ball, frames, out["lab"], c_x, c_y)
            now, prev, s_now = pl[fr == t], pl[fr == t - VEL_LAG], side[fr == t]
            prev_xy = prev.set_index(c_obj)[[c_x, c_y]]
            prev_xy = prev_xy[~prev_xy.index.duplicated()].reindex(now[c_obj].to_numpy()).to_numpy(float)
            xy = now[[c_x, c_y]].to_numpy(float)
            for s in ("home", "away"):
                out[s + "_now"], out[s + "_prev"] = xy[s_now == s], prev_xy[s_now == s]
    else:  # ---- wide format: one row per frame ----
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
    # two team ids, no home / away column: the team whose player is nearest the ball when the label is 1 is the home team
    # (referees and other ids are left out: the two ids with most objects at the last frame are the teams)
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
    DEFAULT_SWITCHES = 2  # used only when no weights file is found

    def __init__(self, submission_dir=".", weights=None, blip_len=1, strict=False):
        # strict=True re-raises errors met while reading `tracking` (for tests); by default predict() never fails
        self.submission_dir = submission_dir
        self.blip_len = blip_len
        self.weights = weights
        self.strict = strict
        self.last_error = None
        path = os.path.join(str(submission_dir), "forecast_weights.json")
        if weights is None and os.path.exists(path):
            with open(path) as fh:
                self.weights = json.load(fh)
        if self.weights is not None:  # lists -> arrays once
            for block in ("full", "hist"):
                self.weights[block] = {k: np.asarray(v, float) for k, v in self.weights[block].items()}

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
        self, lab, ip=None, bx=None, by=None, home_now=None, home_prev=None, away_now=None, away_prev=None
    ):
        lab = np.asarray(lab, float)
        keep = ~np.isnan(lab)
        if not keep.any():
            return assemble_sequence(1, np.ones(len(GRID)), self.DEFAULT_SWITCHES, self.blip_len)
        lab = _ffill(lab).astype(int)
        x = compute_features(lab, ip, bx, by, home_now, home_prev, away_now, away_prev)
        return self.predict_from_features(int(lab[-1]), x)

    def predict_from_features(self, cur, x):
        if self.weights is None:
            return assemble_sequence(cur, np.ones(len(GRID)), self.DEFAULT_SWITCHES, self.blip_len)
        p_same, n_switches = self.probabilities(x)
        return assemble_sequence(cur, p_same, n_switches, self.blip_len)

    def probabilities(self, x):
        # P(same side) per GRID horizon and the median switch count; the 'hist' weights are used when positions are missing
        x = np.asarray(x, float)
        full = not np.isnan(x[len(HIST_FEATURES) :]).all()
        w = self.weights["full"] if full else self.weights["hist"]
        nf = len(w["fill"])
        z = x[:nf].copy()
        bad = np.isnan(z)
        z[bad] = w["fill"][bad]
        z = (z - w["mean"]) / w["sd"]
        # without positions the history alone does not beat holding the last label, so only the switch count is modelled
        p_same = _sigmoid(w["same_coef"] @ z + w["same_intercept"]) if full else np.ones(len(GRID))
        p_more = np.minimum.accumulate(_sigmoid(w["count_coef"] @ z + w["count_intercept"]))
        return p_same, int((p_more > 0.5).sum())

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
        return assemble_sequence(cur, np.ones(len(GRID)), self.DEFAULT_SWITCHES, self.blip_len)
