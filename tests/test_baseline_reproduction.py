"""The baseline still reproduces its published tables (outputs/baseline_published), as the original model notebook
checked before comparing with it.

The player-windows need the matches' XML files (skipped without them); the first run computes the baseline's tables,
a few minutes, then they are cached.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.regression import leave_one_group_out
from analysis.windows import BASELINE_STOPPAGE, player_windows
from data_loading.util import match_ids
from pipelines.match_tables import BASELINE, load_tables

PUBLISHED = Path(__file__).parents[1] / "outputs" / "baseline_published"
HELD_OUT = {  # the published leave-one-match-out models: name -> (numeric, categorical) terms
    "A: Position only": ([], ["position_group"]),
    "B: Position + Load": (["load_per_min"], ["position_group"]),
    "C: Position + Load + Window": (["load_per_min"], ["position_group", "window"]),
}


@pytest.fixture(scope="module")
def published() -> dict[str, pd.DataFrame]:
    names = ("player_window_baseline", "player_analysis_15min", "heldout_model_results")
    if not all((PUBLISHED / f"{name}.csv").exists() for name in names):
        pytest.skip(f"the published baseline tables are not in {PUBLISHED}")
    return {name: pd.read_csv(PUBLISHED / f"{name}.csv") for name in names}


def test_held_out_errors_match_the_published_ones(published):
    a, held_out = published["player_analysis_15min"], published["heldout_model_results"]
    for name, (numeric, categorical) in HELD_OUT.items():
        ours = leave_one_group_out(a, "mean_pitch_share_pct", numeric, categorical, group="match_id")
        theirs = held_out[held_out["Model"] == name].sort_values("Test match")
        assert np.allclose(ours["mae"], theirs["MAE"]) and np.allclose(ours["rmse"], theirs["RMSE"]), name


def test_player_windows_match_the_published_table(published, data_folder, cache):
    found = match_ids(data_folder)
    if not found:
        pytest.skip(f"no matches in {data_folder}")
    tables = load_tables(found, BASELINE, data_folder, cache)
    ours = player_windows(tables["per_minute"], 30, BASELINE_STOPPAGE, areas=("voronoi",))
    ours = ours[(ours["frames"] > 0) & (ours["snapshots_voronoi"] > 0)]
    theirs = published["player_window_baseline"]
    both = theirs[theirs["match_id"].isin(found)].merge(
        ours,
        left_on=["match_id", "team_side", "xID", "window"],
        right_on=["match", "side", "xID", "window"],
        how="outer",
        indicator=True,
        suffixes=("_published", ""),
    )
    assert (both["_merge"] == "both").all()
    assert np.allclose(both["load"], both["total_load"], rtol=1e-9)
    assert np.allclose(both["minutes_on_pitch"], both["duration_min"])
    assert (both["frames"] == both["valid_kinematic_frames"]).all()
    assert (both["snapshots_voronoi"] == both["pitch_snapshots"]).all()
    assert np.allclose(both["share_pct_voronoi"], both["mean_pitch_share_pct"], atol=0.01)  # Voronoi ties only
    assert (both["role"] == both["position_group"]).all()
