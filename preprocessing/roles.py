"""Roles of the players from the DFL playing position codes of the match information (floodlight's teamsheets)."""
import pandas as pd
from floodlight import Teamsheet

ROLE_ORDER = ["Goalkeeper", "Defender", "Midfielder", "Forward"]
ROLES = { # DFL PlayingPosition -> role; DLM/DRM and HL/HR play as deep as the other midfielders (median 47-55 m from
    # their own goal over the six matches, defenders 37-46 m, forwards 61-65 m), as in kloppy's Sportec mapping
    "TW": "Goalkeeper",
    **dict.fromkeys(["IVL", "IVR", "IVZ", "LV", "RV"], "Defender"),
    **dict.fromkeys(["DML", "DMR", "DMZ", "DLM", "DRM", "ZM", "LM", "RM", "HL", "HR", "OLM", "ORM", "ZO", "LA", "RA"],
                    "Midfielder"),
    **dict.fromkeys(["STL", "STR", "STZ", "HST"], "Forward"),
}
UNKNOWN_ROLE = "Unknown"


def players(teamsheets: dict[str, Teamsheet]) -> pd.DataFrame:
    """One row per player: side ("Home" / "Away"), xID (the player's XY columns), pID, player (short name), jID,
    position (DFL code), role and team name."""
    rows = []
    for side, ts in teamsheets.items():
        if "xID" not in ts.teamsheet.columns:
            raise ValueError(f"teamsheets['{side}'] has no 'xID' column: pass the teamsheets of read_position_data_xml")
        rows.append(ts.teamsheet[["xID", "pID", "player", "jID", "position", "team"]].assign(side=side))
    table = pd.concat(rows, ignore_index=True)
    table["role"] = table["position"].map(ROLES).fillna(UNKNOWN_ROLE)
    return table[["side", "xID", "pID", "player", "jID", "position", "role", "team"]]
