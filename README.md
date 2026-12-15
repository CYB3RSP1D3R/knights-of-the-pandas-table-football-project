# knights-of-the-pandas-table-football-project

The Knights of the Pandas Table team project for the MITxT 2.980x Sports Analytics course.

## AI acknowledgement

We used Claude (Claude Code) and ChatGPT while working on the code and brainstorming ideas. We wrote the course's AI
policy into `AGENTS.md`, the instructions AI assistants follow in this repository, to help us avoid violating it: an
assistant explains the code it writes, offers options and leaves the choices to us, reports only numbers from code
that was actually run, leaves report and presentation wording to us, and reminds us to acknowledge its help. Every
module written with AI help has its own Acknowledgements note at the top, saying what the AI helped with and how we
validated the results.

## Setup

Create a virtual environment and install the requirements:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Then download the matches' XML files from the team's Drive folder into `data_matches/`:

```bash
python3 main.py download
```

## Running

Run everything from the repository root. Each pipeline writes its tables (CSV) and figures (PNG) to
`outputs/<pipeline>/`:

```bash
python3 main.py baseline
python3 main.py model
python3 main.py comparison
python3 main.py evaluation
python3 main.py forecast
```

`python3 main.py all` downloads any missing files, then runs the five pipelines in this order. `--help` lists a
pipeline's options (e.g. `python3 main.py model --help`), `--matches` restricts it to some of the matches (full IDs,
e.g. `DFL-MAT-J03WPY`), and every pipeline also runs as a module (`python3 -m pipelines.model`).

Turning a match's XML files into tables is the slow step. It runs once per match and configuration and is cached in
`outputs/cache/` (`--overwrite` recomputes it). `python3 main.py tables` builds every table in advance and prints a
sanity check per match. The first run takes about an hour on one core, mostly for the evaluation, and the forecast's
first run about 8 more minutes for the control at every frame; after that, each pipeline takes a few minutes (the
forecast about 8).

## The pipelines

### Baseline → `outputs/baseline/`

The team's first analysis, kept as published. Tracks are cleaned by blanking steps faster than 12 m/s. Load comes from
positions smoothed once (Savitzky-Golay, 13 frames, order 3; `--sg-window`, `--sg-order`) and differentiated. Pitch
share is Euclidean Voronoi on 2 m cells every 10 s over all frames, with the goalkeepers, in snapshots where both teams
have at least 8 tracked players. Windows are 0–30, 30–60 and 60–90 minutes on the match clock: first-half stoppage time
is left out, the second half's is a 90+ window that is not analysed, and a player-window needs 15 minutes on the pitch.
`DLM`/`DRM` count as defenders, as published. Its tables keep the published column names:

- `player_window_baseline.csv`: every player-window with load, minutes, pitch share and area;
  `player_analysis_15min.csv`: the analysed ones.
- `position_correlations.csv`: share against load within each role.
- `pooled_model_comparison.csv`, `clustered_se_comparison.csv`, `outfield_sensitivity.csv`: share ~ load over all
  players, with and without controls, with errors clustered by player-in-match, and without the goalkeepers.
- `heldout_model_results.csv`, `heldout_model_summary.csv`: leave-one-match-out errors of the role, role + load and
  role + load + window models.
- `team_window_baseline.csv`, `team_relative_exertion.csv`, `team_relationship.csv`: team-windows, and the home team's
  relative load against its pitch advantage.
- `forward_defender_comparison.csv`, `forward_defender_model.csv`: forwards' load minus the opposing defenders'
  against the team's pitch advantage.
- `figure1_individual_relationship.png` to `figure4_forward_defender.png`: the baseline's four figures.

The tests check that it still reproduces the published tables in `outputs/baseline_published/`.

### Model → `outputs/model/`

Pitch control follows Higgins, Galla, Prestidge & Wyatt (2023),
[Measuring the pitch control of professional football players using spatiotemporal tracking data](https://doi.org/10.1088/2632-072X/acb67d).
Tracks are cleaned with the help of the events (`restore_trajectories`), and velocities are smoothed twice
(Savitzky-Golay, 25 and 25 frames, order 3; `--position-window`, `--velocity-window`, `--order`). Only frames with the
ball in play count, on 1 m cells, once a second. A player's area is their Voronoi cell or the cells they reach first
(arrival times, Appendix A.1: 0.3 s reaction, then 7.5 m/s); the team's control is split by arrival times
(Appendix A.2, t0 = 0.5 s).

The goalkeepers are in pitch control, as in the baseline: without them, the space in front of goal goes to whoever is
nearest, often an opposing striker. `--goalkeepers out` leaves them out, as the paper and the team's original model
notebook do. Goalkeepers are never rows of the regressions. `DLM`/`DRM` and `HL`/`HR` count as midfielders: they play
47–55 m from their own goal on average, like the other midfielders (defenders 37–46 m).

Player-windows are 30 minutes long (`--window`) and need 2 minutes on the pitch. By default, first-half stoppage time
joins the half's last window and the second half's is a window of its own (`--first-half-stoppage`,
`--second-half-stoppage`). The final model is area ~ load + depth + role + match on the outfield player-windows, where
depth is the mean distance from the team's own goal line. It produces:

- `player_windows.csv`: every player-window with load and distance per minute, depth, score state, both areas, the
  player's share of the team's area, and the team's shares of the pitch.
- `simple_baseline.csv`, `team_share_by_window.csv`, `role_window_baseline.csv`: the simple baseline of the course
  brief: team shares per window, role means, the role mean's error and how persistent a player's area is.
- `area_vs_load.png`, `team_share_vs_load.png`, `area_vs_distance.png`, `r2_by_role.csv`: area against load and
  distance within each role.
- `model_comparison.csv`, `intensity_vs_volume.csv`, `final_model.csv`: whether load keeps its coefficient once depth
  and role are in, load against distance, and the final model's coefficients.
- `load_by_state.csv`/`.png`, `state_model.csv`, `state_slopes.csv`: load and its slope by score state.
- `team_windows_5min.csv`, `team_pairs_5min.csv`, `team_models.csv`, `team_state_means.csv`, `team_state_models.csv`,
  `team_level.png`: team share against the home − away depth and load in 5-minute windows, also by score state.
- `lomo_area.csv`, `lomo_share_in_team.csv`: leave-one-match-out errors against the role mean.
- `audit.csv`, `residuals_by_load_quintile.csv`, `largest_residuals.csv`, `residual_audit.png`: clustered errors and
  residual checks of the final model.
- `sensitivity_table.csv`: the final model's load coefficient under other window lengths, subsets of player-windows,
  without matches with a red card, and with the other goalkeeper setting.

### Comparison → `outputs/comparison/`

The baseline's and the model's definitions of share on the same player-windows: the baseline's windows and 15-minute
rule, outfield players in the baseline's roles (`--roles model` takes the model's), and the model with the goalkeepers
in and out. It produces:

- `player_window_both_pipelines.csv`: the player-windows of both pipelines, joined.
- `pipeline_agreement.csv`/`.png`: how closely the two pipelines' loads and shares agree.
- `comparison_master_table.csv`: share ~ load + role + match + window on seven definitions of share (the baseline's,
  and the model's Voronoi, arrival-time and share-of-team areas with the goalkeepers in and out): the load
  coefficient, t, R², the leave-one-match-out gain from load and the slopes within roles.
- `within_role_slopes.csv`/`.png`: the load slope within each role for every definition of share as % of the pitch.
- `team_window_with_depth.csv`, `team_depth_models.csv`, `team_depth.png`: the baseline's team result with territory
  (the home − away depth) added.

### Evaluation → `outputs/evaluation/`

Five pitch-control models against the baseline: Voronoi, Fernández & Bornn (2018), the kernel-density movement model
of Brefeld et al. (2019), Fujimura & Sugihara (2005) with Spearman's (2018) uncertainty, and arrival times. Each runs
with the goalkeepers in and out, on the model's data. The three probabilistic models give expected areas and take a
snapshot every 5 s. It produces:

- `final_report.md`, `final_report.csv`: one row per model and goalkeeper setting, after the baseline. Each row has
  the agreement with the baseline's share, the load coefficient, the defenders' slope, the team level, the pass test
  and the time per frame. The Markdown file also explains how to read them, and holds the ladder and the pass test.
- `ladder.csv`/`.png`: the load coefficient from the baseline to the model one choice at a time, and back. The
  choices are ball in play, any number of players, 1 m cells, a snapshot a second, restored trajectories, double
  smoothing, arrival times and goalkeepers out.
- `models.csv`: every model and goalkeeper setting on the comparison's player-windows and at team level.
- `passes.csv`, `pass_test.csv`, `calibration.csv`/`.png`: the pass test. A pass ends where the ball first reaches its
  recipient, or the first opponent to play it. A model's control of that point, in the frame the pass was played, is
  scored against whether the pass was completed (AUC, Brier score, log-loss, calibration). The scores cover all
  passes, passes into either box and crosses, next to the completion rate and pass length alone.
- `frame_models.png`: one frame under every model, with the cells whose owner differs from the baseline's
  (`--no-figure` skips it and the timings).

### Forecast → `outputs/forecast/`

The graph stack of `pitch_control_forecast/` (`graph_stack.py`, the control model we submit), scored as
`forecast_specifications.md` scores it: the mean absolute error, in percentage points, of the home and away Voronoi
control in four bands of the 40 s after a cutoff (0–10, 10–20, 20–30 and 30–40 s). It reads the spec's input fields up
to the cutoff and returns the control at all 1000 frames after it; "hold" (the control at the cutoff, kept) is the
reference. For the first 10 s it mixes four base models with weights of their own at every second, fitted on
forecasts of matches the base models were not fitted on: a slow LQR (`lqr.py`, players steered towards their usual
positions), a ridge regression (`ridge.py`) on the control so far, possession and the tactical features
(`tactical_features.py`: the teams' last lines, lengths and widths, who is near and goal-side of the ball, how close
the players mark, and the ownership of the pitch by the nearest players), graph positions (a graph network that
corrects every player's change of position from the LQR, then the Voronoi control) and graph control (a graph network
that forecasts the change of the control). Then a second-stage ridge (`second_stage.py`) on the history extended by
that forecast and the possession model's (`possession_forecast/`), with the ball at the cutoff, a linear forecast of
the ball 10 s later and the teams' positions 10 s later from the LQR (`positions.py`, turned towards the goal the home
team attacks), with graph control blended in at 11–40 s with a weight per second. The graphs of the players and the
ball come from `graph_features.py`, the networks' forecasts from `graph_network.py` (numpy only). Its `fit` takes the
halves two per match, in order, and trains the networks with torch (`graph_training.py`), once without each match and
once on all of them, a minute or two each; the graphs of every half and the trained networks are cached in
`outputs/cache/graph_stack/`, keyed by the halves' contents, so refitting on the same matches reuses them. The
possession model is not refitted, so if its weights were fitted on all six matches, its forecasts are in-sample for
the held-out match. The models the graph stack replaced (the trees and "stack, then second-stage ridge with
positions") are in `archived_experiments/pitch_control_forecast/models/`, with their weights; five earlier ways of
joining the LQR, best over the first 10 s, and the ridge, best after them, are kept with their scores in
`archived_experiments/pitch_control_forecast/lqr_then_ridge.ipynb`.

The cutoffs:

- "in play": leave one match out, every 5 s from 60 s into each half with the ball in play at the cutoff;
- "uninterrupted": leave one match out, every 5 s with the ball in play for the 40 s before and the 40 s after the
  cutoff, as in the public windows;
- the public windows (task 2 of the public data, J03WMX), with the models trained on the five other matches.
  `--public-data` points to that folder (default `../public_data`); without it this part is skipped.

The control at every frame of a half is computed once and cached in `outputs/cache/`. It produces:

- `band_errors.csv`, `band_errors_by_match.csv`: the band errors of hold and the graph stack for every set of
  cutoffs, pooled and per held-out match.
- `matches_won.csv`: in how many held-out matches the graph stack beats hold, per band.
- `public_windows.csv`: the band errors on the public windows, over both halves and per half.

Then the graph stack is fitted on all the matches and its weights written to
`pitch_control_forecast/weights/graph_stack.npz` (`--weights` names another folder): every part in one file (the
networks' weights by layer, the ridges, the stack's and the blend's weights; no pickle). `--skip-scoring` only fits
and saves it. `ControlModel()` is unfitted, and `ControlModel(folder)` loads the weights from `folder` itself: the
grader passes the submission folder, where the packer puts them at the top level; in the repository,
`ControlModel("pitch_control_forecast/weights")`.

## Submission → `submission/`, `submission.zip`

```bash
python3 main.py submission --forecast logistic --control graph_stack --event logistic
```

The packer builds the folder the course's grader loads (see the starting kit, `../starting_kit`). Each entry file
(`forecast_model.py`, `control_model.py`, `event_model.py`) is the source of the chosen model under the entry's name,
with the helper files listed for that model in `MODELS` (`pipelines/submission.py`), at their paths in the
repository, and its weight files at the top level of the folder, as in the starting kit's example (two weight files
with the same name stop the packer). The grader puts the submission folder first on Python's path, so imports such as
`from pitch_control_forecast.fields import ...` work unchanged; each entry file must define the class the grader
calls (`ForecastModel`, `ControlModel` or `EventModel`, built from the submission folder's path) and use absolute
imports only. A `requirements.txt` lists the packages the copied files import, with their installed versions.

The folder is then checked: only `.py`, `.json`, `.pkl`, `.npz` and `.txt` files, no `__pycache__`, no absolute
paths, then the starting kit's own ingestion and scoring on the public match (`--public-data`, default
`../public_data`), run from a copy in a temporary folder so that nothing else can be imported. The packer prints the
scores of the packed models and zips the folder (with the kit's `student.py package`) only if every check passes and
all three entry files have a model; until then, the kit's examples stand in for the missing ones, for the check
only. The public match is one of our six, so its scores are in-sample for models fitted on it (the graph stack is
fitted on all six). To add a model, add a line to `MODELS`:
`"name": (source, [helper files], [weight files])`, paths relative to the repository root; the model must read its
weights directly in the folder it is given.

## Tests

```bash
python3 -m pytest tests
```

The tests check the pitch-control models, the control forecasts and the submission packer on synthetic data, and that
the baseline still reproduces its published tables. The baseline test needs the matches; `--data-folder` and
`--cache` point to them if they are not in the default folders. Its first run builds the baseline's tables.

## Pitch-control videos

To render one MP4 per model for a stretch of a match, with the model's preprocessing, run:

```bash
python3 -m pitch_control.pitch_control_example --match J03WPY --time 6:00
```

`--duration`, `--models`, `--goalkeepers` and `--out` set the rest (`--help` lists them). It needs ffmpeg.

## Codebase structure

| Path | Contents |
| --- | --- |
| `main.py` | the entry point: download, per-match tables, the five pipelines and the possession forecast's training |
| `data_loading/` | download from the team's Drive folder; `read_match` (floodlight's DFL readers) |
| `preprocessing/` | `restore_trajectories` (event-aided cleaning), `remove_speed_jumps` (the baseline's cleaning), roles of the DFL position codes, match clock, playing directions, goals and red cards, passes and where they ended |
| `kinematics/` | velocity, acceleration, load ∫\|a\|² dt and distance, with single or double Savitzky-Golay smoothing |
| `pitch_control/` | the pitch-control models, per-player areas, control at given points, and the video tool |
| `pitch_control_forecast/` | the graph stack (`graph_stack.py`), the control model we submit: it forecasts the home and away Voronoi control at every frame of the 40 s after a cutoff from the spec's input fields. Its parts: `fields.py` (what they share), `lqr.py` and `ridge.py` (the LQR and the ridge regression), `tactical_features.py` and `positions.py` (features of where the players and the ball are), `graph_features.py` and `graph_network.py` (the graph networks' input and forecast, numpy only; trained with torch by `graph_training.py`) and `second_stage.py` (the stack's weights and the second stage's inputs, with the possession forecast of `possession_forecast/`); `weights/graph_stack.npz` holds its weights, fitted on all matches |
| `possession_forecast/` | the possession forecast (task 1): `forecast_model.py`, a `ForecastModel` with numpy only (positions, possession history and recent events), and its weights `forecast_weights.npz`, written by `pipelines/possession.py`; the control model's second stage also uses its forecast |
| `shot_prediction/` | the shot model (task 3): `event_model.py`, an `EventModel` that recomputes the notebook's features from the spec's input and applies its logistic regression with numpy only; `shot_model_numpy.npz` (its weights) and `shot_model_manifest.json`, written by `archived_experiments/shots_prediction/Team_Tech2_Shots_Final_Handoff.ipynb` |
| `analysis/` | time windows, regression (OLS, clustered errors, leave-one-match-out) and figures |
| `pipelines/` | the per-match tables (`match_tables.py`), then the baseline, the model, the comparison, the evaluation and the forecast; `possession.py` trains, scores and saves the possession forecast, on our matches in the kit's input format (`possession_data.py`, from the raw files); `submission.py` packs, checks and zips the submission |
| `tests/` | checks of the pitch-control models, of the control forecasts, of the shot model's features, of the possession forecast's input, of the submission packer, and of the baseline against its published tables |
| `submission/`, `submission.zip` | the packed submission (`python3 main.py submission`; git-ignored) |
| `outputs/` | one folder per pipeline, `cache/` (git-ignored) and `baseline_published/` (the baseline's published tables) |
| `archived_experiments/` | finished exploration notebooks, kept with their outputs; `pitch_control_forecast/` holds the control-forecasting ones (each moves to the repository root in its first code cell), the control models the graph stack replaced (`models/`: `stack_then_ridge.py` and `trees.py`, with their weights and the LQR's and the ridge's in `models/weights/`) and the scripts of the control experiments, by experiment (`ball_lqr/`, `graph_models/`, `lqr_c/`, `second_stage_candidates/`, `second_stage_v2/`, `stack_then_ridge/`, `graph_stack_pipeline/`), whose data and outputs stay in `experiments/`; `shots_prediction/` holds the shot-model experiments: `shot_events_roles.ipynb` (recent events and carrier roles, not shipped), `find_rules.py` (shot and foul rules tested out of match) and the scripts they use (`build_inputs.py`, `build_events.py`, `compare.py`, `try_events_and_roles.py`), whose data and outputs stay in `experiments/`; `possession_forecast/` holds the possession-forecast experiments: `possession_experiments.ipynb` (tries variants of the label models), `compare_variants.py` (the training cutoffs, features, flip thresholds, regularisation and boosted trees compared, with the kinematics features of `candidate_features.py`), whose outputs stay in `experiments/`, and `Team_Tech_Final_Possession_forecast_08122026.ipynb` (the team's Colab notebook that trained the original model) |
| `Model outputs/` | outputs of the team's original model notebook, for reference (not used by the code) |
