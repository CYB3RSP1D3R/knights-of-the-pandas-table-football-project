"""Roles of the players, from the DFL playing position codes of the match information (floodlight's teamsheets)."""
import pandas as pd
from floodlight import Teamsheet

ROLE_ORDER = ["Goalkeeper", "Defender", "Midfielder", "Forward"]

# DFL PlayingPosition -> role. DLM/DRM and HL/HR play as deep as the other midfielders (47-55 m from their own
# goal on average over the six matches; defenders 37-46 m, forwards 61-65 m), as in kloppy's Sportec mapping.
ROLES = {
    "TW": "Goalkeeper",
    **dict.fromkeys(["IVL", "IVR", "IVZ", "LV", "RV"], "Defender"),
    **dict.fromkeys(
        ["DML", "DMR", "DMZ", "DLM", "DRM", "ZM", "LM", "RM", "HL", "HR", "OLM", "ORM", "ZO", "LA", "RA"],
        "Midfielder",
    ),
    **dict.fromkeys(["STL", "STR", "STZ", "HST"], "Forward"),
}
BASELINE_ROLES = {**ROLES, "DLM": "Defender", "DRM": "Defender"}  # the baseline's, as published
UNKNOWN_ROLE = "Other/Unknown"


def players(teamsheets: dict[str, Teamsheet], roles: dict[str, str] | None = None) -> pd.DataFrame:
    """One row per player: side ("Home" / "Away"), xID (the player's XY columns), pID, player
    (short name), jID, position (DFL code), role (from `roles`, ROLES by default) and team name."""
    roles = ROLES if roles is None else roles
    rows = []
    for side, ts in teamsheets.items():
        if "xID" not in ts.teamsheet.columns:
            raise ValueError(f"teamsheets['{side}'] has no 'xID' column: pass the teamsheets of read_position_data_xml")
        columns = ["xID", "pID", "player", "jID", "position", "team"]
        rows.append(ts.teamsheet[columns].assign(side=side))
    table = pd.concat(rows, ignore_index=True)
    table["role"] = table["position"].map(roles).fillna(UNKNOWN_ROLE)
    return table[["side", "xID", "pID", "player", "jID", "position", "role", "team"]]
