import copy
import warnings

from floodlight import XY, Teamsheet, Pitch, Events
import numpy as np

OWN_MOTION_FRAMES = 3 # frames on each side of a jump used to estimate the player's own velocity there
MAX_RAMP_PASSES = 3 # ramping again removes a rest left by a rough own-motion estimate; at strict speed limits it never settles
TRUST_SHARE = 0.5 # events are used only if their median distance to the players is at most this share of event_tolerance_m


def _islands(track: np.ndarray, max_step: float, max_gap: int | None = None) -> list[np.ndarray]:
    """Valid frames of one player (T, 2), split at impossible jumps (judged against the elapsed time,
    so also across NaN gaps) and, if given, at gaps longer than `max_gap` frames."""
    idx = np.flatnonzero(~np.isnan(track[:, 0]))
    if len(idx) == 0:
        return []
    elapsed = np.diff(idx)
    cut = np.hypot(*np.diff(track[idx], axis=0).T) > max_step * elapsed
    if max_gap is not None:
        cut |= elapsed > max_gap + 1 # a gap of max_gap missing frames spans max_gap + 1 frames
    return np.split(idx, np.flatnonzero(cut) + 1)


def _bridge(track: np.ndarray, max_gap: int, max_step: float) -> None:
    """Linearly fill gaps of at most `max_gap` frames whose ends the player can reach in time."""
    idx = np.flatnonzero(~np.isnan(track[:, 0]))
    for k in np.flatnonzero(np.diff(idx) > 1):
        a, b = idx[k], idx[k + 1] # the valid frames around the gap
        if b - a - 1 <= max_gap and np.hypot(*(track[b] - track[a])) <= max_step * (b - a):
            weights = np.linspace(0, 1, b - a + 1)[1:-1, None] # (missing frames, 1), between 0 and 1
            track[a + 1:b] = track[a] + weights * (track[b] - track[a])


def _jumps(track: np.ndarray, max_step: float) -> tuple[np.ndarray, np.ndarray]:
    """Valid frames and the positions k in them where the step idx[k] -> idx[k + 1] is impossible."""
    idx = np.flatnonzero(~np.isnan(track[:, 0]))
    return idx, np.flatnonzero(np.hypot(*np.diff(track[idx], axis=0).T) > max_step * np.diff(idx))


def _ramp(track: np.ndarray, max_step: float, max_offset: float, extra_step: float) -> None:
    """Spread small jumps without inventing motion: the offset (the step minus the player's own motion) is
    removed and added back linearly over a window around the jump, which adds at most `extra_step` per frame.
    Repeated up to MAX_RAMP_PASSES times."""
    n, last = OWN_MOTION_FRAMES, len(track) - 1
    for _ in range(MAX_RAMP_PASSES):
        idx, bad = _jumps(track, max_step)
        shift = np.zeros_like(track) # (T, 2), applied after all jumps of this pass are handled
        for k in bad:
            a, b = idx[k], idx[k + 1] # the valid frames before and after the jump
            v_in = (track[a] - track[max(a - n, 0)]) / n # velocity before the jump, m per frame
            v_out = (track[min(b + n, last)] - track[b]) / n # velocity after the jump
            own = np.nan_to_num(v_in + v_out) / 2
            offset = track[b] - track[a] - own * (b - a)
            size = np.hypot(*offset)
            if size > max_offset:
                continue # large jumps are cut instead
            h = int(np.ceil(size / (2 * extra_step))) # frames per side; each side takes half the offset
            before, after = np.arange(max(a - h + 1, 0), a + 1), np.arange(b, min(b + h, len(track)))
            shift[before] += offset * ((before - (a - h)) / (2 * h))[:, None] # rises linearly to offset / 2 at the jump
            shift[after] -= offset * ((b + h - after) / (2 * h))[:, None] # falls linearly from offset / 2 after it
        if not shift.any():
            return
        track += shift


def _cut(track: np.ndarray, max_step: float) -> None:
    """Widen the gap around every remaining impossible step until the player could cover it, and leave it
    empty: no motion is invented, and a later interpolation of the gap stays physically possible.
    Repeated while impossible steps remain and a pass still removes frames (widening one jump can reach another)."""
    while True:
        idx, bad = _jumps(track, max_step)
        missing = np.isnan(track[:, 0]).sum()
        for k in bad:
            i, j = k, k + 1 # positions in idx of the frames around the jump
            while (np.hypot(*(track[idx[j]] - track[idx[i]])) > max_step * (idx[j] - idx[i])
                   and (i > 0 or j < len(idx) - 1)):
                i, j = max(i - 1, 0), min(j + 1, len(idx) - 1)
            track[idx[i] + 1:idx[j]] = np.nan
        if len(bad) == 0 or np.isnan(track[:, 0]).sum() == missing:
            return


def _event_points(events: Events, teamsheet: Teamsheet, shift) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """XY column, gameclock and location (tracking coordinates) of every located event of a tracked player."""
    ev = events.events.dropna(subset=["at_x", "at_y"])
    links = teamsheet.get_links("pID", "xID") # pID -> xID (player column in the XY)
    ev = ev[ev["pID"].isin(list(links))]
    return ev["pID"].map(links).to_numpy(int), ev["gameclock"].to_numpy(float), ev[["at_x", "at_y"]].to_numpy(float) - shift


def _event_distances(pos: np.ndarray, col, clock, point, offsets: np.ndarray, rate: float) -> np.ndarray:
    """(offsets, events) distance from each event to the acting player's track; inf if outside the data or untracked."""
    f = np.rint((clock + offsets[:, None]) * rate).astype(int) # (offsets, events) frame of each event
    inside = (f >= 0) & (f < len(pos))
    p = pos[np.clip(f, 0, len(pos) - 1), col] # (offsets, events, 2) position of the acting player
    d = np.hypot(p[..., 0] - point[:, 0], p[..., 1] - point[:, 1])
    return np.where(inside & np.isfinite(d), d, np.inf)


def restore_trajectories(
    positions: dict[str, dict[str, XY]],
    events: dict[str, dict[str, Events]],
    teamsheets: dict[str, Teamsheet],
    pitch: Pitch,
    buffer_meters: float = 5.0,
    max_speed_ms: float = 12.0,
    min_island_frames: int = 25,
    max_interp_seconds: float = 3.0,
    max_ramp_m: float = 5.0,
    ramp_speed_ms: float = 2.0,
    event_tolerance_m: float = 15.0,
    min_votes: int = 4,
    event_offset_s: float | dict[str, float] | None = None,
    max_offset_s: float = 10.0,
    verbose: bool = False,
) -> dict[str, dict[str, XY]]:
    """Clean raw DFL tracking with the help of the events. Input: outputs of `read_position_data_xml`
    (positions, its teamsheets, pitch) and `read_event_data_xml` (events). The input is not modified.

    1. Positions more than `buffer_meters` outside the lines are removed.
    2. Events are moved to the tracking coordinates (DFL events start bottom-left) and clock (offset per half,
       estimated unless `event_offset_s` is given). If they disagree overall (median distance above
       TRUST_SHARE * `event_tolerance_m`), they are ignored.
    3. Event vote: a stretch between impossible jumps or gaps > `max_interp_seconds` is removed if it holds
       at least `min_votes` of the player's events and more than half of them are > `event_tolerance_m` away.
    4. Stretches shorter than `min_island_frames` that are cut off by impossible jumps are removed, unless
       that is all the player has.
    5. Impossible steps. A jump whose offset (step minus the player's own motion) is up to `max_ramp_m` is ramped:
       the offset is spread over a window that adds at most `ramp_speed_ms`, so the player's real motion is kept.
       Gaps up to `max_interp_seconds` are then interpolated if the player can cover them. Larger jumps are cut:
       the gap is widened until the player could cover it and left empty, so no run is invented, and a later
       interpolation of it cannot produce an impossible speed.
    """
    for team, ts in teamsheets.items():
        if "xID" not in ts.teamsheet.columns:
            raise ValueError(f"teamsheets['{team}'] has no 'xID' column: pass the teamsheets of read_position_data_xml")
    restored = copy.deepcopy(positions)
    lo = np.array([pitch.xlim[0], pitch.ylim[0]]) - buffer_meters
    hi = np.array([pitch.xlim[1], pitch.ylim[1]]) + buffer_meters

    for half, teams in restored.items():
        rate = teams[next(iter(teamsheets))].framerate
        max_step, max_gap = max_speed_ms / rate, int(max_interp_seconds * rate) # m per frame, frames
        pos = {t: teams[t].xy.reshape(len(teams[t].xy), -1, 2).copy() for t in teamsheets} # team -> (T, players, 2)

        # 1. Off-pitch positions
        for p in pos.values():
            p[((p < lo) | (p > hi)).any(axis=2)] = np.nan

        # 2. Events on the tracking's coordinates and clock
        bottom_left = all(events[half][t].events[["at_x", "at_y"]].min().min() >= 0 for t in teamsheets)
        shift = np.array([np.ptp(pitch.xlim), np.ptp(pitch.ylim)]) / 2 if bottom_left else 0.0 # bottom-left corner -> centre spot
        ev = {t: _event_points(events[half][t], teamsheets[t], shift) for t in teamsheets} # team -> (column, gameclock, location)
        if event_offset_s is None:
            steps = round(max_offset_s * rate)
            offsets = np.arange(-steps, steps + 1) / rate # every frame within ±max_offset_s
        else:
            offsets = np.atleast_1d(event_offset_s[half] if isinstance(event_offset_s, dict) else event_offset_s)
        d = np.hstack([_event_distances(pos[t], *ev[t], offsets, rate) for t in teamsheets]) # (offsets, events of all teams)
        error = np.median(d, axis=1) if d.size else np.full(len(offsets), np.inf)
        k = int(np.argmin(error))
        offset, trusted = offsets[k], error[k] <= TRUST_SHARE * event_tolerance_m
        if d.size and event_offset_s is None and abs(offset) >= max_offset_s - 1 / rate: # within one frame of the limit
            warnings.warn(f"{half}: the event clock offset hit the search limit ({offset:+.2f} s); raise max_offset_s")
        if d.size and not trusted:
            warnings.warn(f"{half}: events disagree with the tracking (median {error[k]:.1f} m), so they are ignored")

        for t, p in pos.items():
            col, clock, point = ev[t]
            frame = np.clip(np.rint((clock + offset) * rate).astype(int), 0, len(p) - 1)
            err = _event_distances(p, col, clock, point, np.array([offset]), rate)[0] if trusted else np.full(len(col), np.inf)
            voted = 0
            for c in range(p.shape[1]):
                # 3. Event vote
                for isl in _islands(p[:, c], max_step, max_gap):
                    mine = (col == c) & (frame >= isl[0]) & (frame <= isl[-1]) & np.isfinite(err) # player's events in the stretch
                    v = err[mine]
                    if len(v) >= min_votes and (v > event_tolerance_m).sum() > len(v) / 2:
                        p[isl, c] = np.nan
                        voted += 1

                # 4. Short islands (one pass: removing an island can only merge its neighbours, never shorten them)
                isl = _islands(p[:, c], max_step)
                short = [i for i in isl if len(i) < min_island_frames]
                if len(isl) > 1 and short:
                    p[np.concatenate(short), c] = np.nan

                # 5. Impossible steps: ramp small jumps, interpolate short gaps, cut large jumps
                _ramp(p[:, c], max_step, max_ramp_m, ramp_speed_ms / rate)
                _bridge(p[:, c], max_gap, max_step)
                _cut(p[:, c], max_step)
            out = XY(p.reshape(len(p), -1), framerate=rate, direction=teams[t].direction)
            if verbose:
                kept = ~np.isnan(positions[half][t].xy[:, 0::2])
                print(f"{half} {t}: offset {offset:+.2f} s, median event distance {error[k]:.2f} m, {voted} stretches "
                      f"voted out, {100 * (kept & np.isnan(out.xy[:, 0::2])).sum() / max(kept.sum(), 1):.2f}% removed")
            teams[t] = out
    return restored