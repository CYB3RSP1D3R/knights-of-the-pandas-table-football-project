"""Checks of the control models (pitch_control_forecast) and their scoring (pipelines.forecast), on synthetic halves."""

import argparse
import hashlib
import subprocess
import sys

import numpy as np
import pytest
from floodlight import XY
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from kinematics.kinematics import kinematics
from pipelines import forecast as forecast_pipeline
from pipelines.forecast import band_errors, uninterrupted_cutoffs
from pitch_control_forecast import graph_features, graph_network, graph_stack, graph_training, lqr, positions, ridge
from pitch_control_forecast.fields import (
    control_features,
    training_rows,
    END_WEIGHTS,
    FORECAST_FRAMES,
    FRAMERATE,
    every_frame,
    history,
    home_control,
    kinematics_at,
)

PITCH_BOUNDS = np.array([-52.5, 52.5, -34.0, 34.0])
WAVE_S = 80  # period of the synthetic control


def synthetic_half(seconds: int) -> dict:
    """A half in the spec's format: one home player at x = -20 m and one away player at x = 20 m standing still, the
    ball at the centre spot and always in play and the home team in possession, and a home control that swings around 0.5 every WAVE_S.
    """
    frames = seconds * FRAMERATE
    home, away = np.zeros((frames, 1, 2)), np.zeros((frames, 1, 2))
    home[..., 0], away[..., 0] = -20.0, 20.0
    ball = np.zeros((frames, 2))
    control = 0.5 + 0.2 * np.sin(2 * np.pi * np.arange(frames) / (WAVE_S * FRAMERATE))
    return {
        "home": home,
        "away": away,
        "ball": ball,
        "possession": np.ones(frames, dtype=np.int8),
        "active": np.ones(frames, dtype=bool),
        "control": np.column_stack([control, 1 - control]),
        "framerate": FRAMERATE,
        "pitch_bounds": PITCH_BOUNDS,
    }


@pytest.fixture(scope="module")
def fitted_ridge() -> ridge.ControlModel:
    return ridge.ControlModel().fit([synthetic_half(600) for _ in range(3)])


def test_every_frame_draws_straight_lines_through_the_knots():
    forecast = every_frame(0.5, np.array([1, 2]), np.array([0.6, 1.4]))
    assert forecast.shape == (FORECAST_FRAMES, 2)
    assert forecast[FRAMERATE - 1, 0] == pytest.approx(0.6)  # row 24 is 1 s after the cutoff
    assert forecast[FRAMERATE // 2 - 1, 0] == pytest.approx(0.5 + 0.1 * 12 / FRAMERATE)
    assert forecast[-1, 0] == 1.0  # beyond the last knot the last value is kept, within [0, 1]
    assert np.allclose(forecast.sum(axis=1), 1)


def test_kinematics_at_the_cutoff_equals_kinematics_of_the_history_up_to_it():
    positions = np.cumsum(np.random.default_rng(0).normal(0, 0.05, (300, 3, 2)), axis=0)
    cutoff = 200
    velocity, acceleration = kinematics(XY(positions[: cutoff + 1].reshape(cutoff + 1, -1), framerate=FRAMERATE))
    assert np.allclose(kinematics_at(positions, [cutoff], END_WEIGHTS["velocity"])[0], velocity[-1])
    assert np.allclose(kinematics_at(positions, [cutoff], END_WEIGHTS["acceleration"])[0], acceleration[-1])
    assert np.isnan(kinematics_at(positions, [10], END_WEIGHTS["velocity"])).all()  # too little history


def test_home_control_splits_the_pitch_at_the_halfway_line_between_two_players():
    home, away = np.array([[[-20.0, 0.0]]]), np.array([[[20.0, 0.0]]])
    assert home_control(home, away, PITCH_BOUNDS)[0] == pytest.approx(0.5, abs=0.01)


def test_lqr_brings_a_player_back_to_the_usual_position():
    state = np.array([[[10.0, 0.0], [0.0, 0.0]]])  # 10 m from the usual position along x, standing still
    path = lqr.steer(np.zeros((1, 2)), state, 1e-2)[:, 0, 0]
    assert np.all(np.diff(path[:10]) < 0)  # straight back in the first 10 s
    assert path.min() > -0.5 and abs(path[-1]) < 0.01  # a small overshoot, settled by 40 s


def test_lqr_keeps_the_control_of_players_standing_on_their_usual_positions():
    fields = synthetic_half(400)
    now = home_control(fields["home"][-1:], fields["away"][-1:], PITCH_BOUNDS)[0]
    fields["control"][:] = [now, 1 - now]
    forecast = lqr.ControlModel().predict(fields)
    assert forecast.shape == (FORECAST_FRAMES, 2)
    assert np.allclose(forecast[:, 0], now)


def test_ridge_forecasts_the_swing_better_than_holding_the_control(fitted_ridge):
    fields = synthetic_half(600)
    ridge_errors, hold_errors = [], []
    for cutoff in np.arange(100, 500, 7) * FRAMERATE:
        actual = fields["control"][cutoff + 1 : cutoff + 1 + FORECAST_FRAMES]
        forecast = fitted_ridge.predict(history(fields, cutoff))
        assert np.allclose(forecast.sum(axis=1), 1) and ((0 <= forecast) & (forecast <= 1)).all()
        ridge_errors.append(np.abs(forecast - actual).mean())
        hold_errors.append(np.abs(fields["control"][cutoff] - actual).mean())
    assert np.mean(ridge_errors) < np.mean(hold_errors)


def test_ridge_equals_scikit_learns_imputer_scaler_and_ridge():
    halves = [synthetic_half(600) for _ in range(3)]
    halves[0]["possession"][: 300 * FRAMERATE] = 2  # so that no feature is constant
    model = ridge.ControlModel().fit(halves)
    features, targets = training_rows(halves, ridge.KNOTS_S, ridge.TRAIN_EVERY_S, control_features)
    reference = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=ridge.PENALTY)).fit(features, targets)
    assert np.allclose(model.design(features) @ model.coefficients, reference.predict(features))


def test_band_errors_average_home_and_away_in_percentage_points():
    actual = np.full((FORECAST_FRAMES, 2), 0.5)
    forecast = actual + np.column_stack([np.full(FORECAST_FRAMES, 0.1), np.full(FORECAST_FRAMES, -0.1)])
    forecast[750:] = 0.5
    assert band_errors(forecast, actual) == pytest.approx({"0-10 s": 10, "10-20 s": 10, "20-30 s": 10, "30-40 s": 0})


def test_uninterrupted_cutoffs_have_40_s_of_play_before_and_after():
    fields = synthetic_half(300)
    fields["active"][100 * FRAMERATE : 110 * FRAMERATE] = False  # a 10 s stoppage
    cutoffs = uninterrupted_cutoffs(fields, 5)
    assert len(cutoffs) and (cutoffs % (5 * FRAMERATE) == 0).all()
    for cutoff in cutoffs:
        assert fields["active"][cutoff - FORECAST_FRAMES + 1 : cutoff + FORECAST_FRAMES + 1].all()
    assert not np.any((cutoffs >= 60 * FRAMERATE) & (cutoffs < 150 * FRAMERATE))


def test_saved_models_predict_as_before(fitted_ridge, tmp_path):
    fields = history(synthetic_half(400), 300 * FRAMERATE)
    fitted_lqr = lqr.ControlModel()
    fitted_lqr.weight = 1e-3
    for model in (fitted_lqr, fitted_ridge):
        model.save(tmp_path)
        assert np.array_equal(type(model)(tmp_path).predict(fields), model.predict(fields))
    assert lqr.ControlModel(tmp_path).weight == 1e-3


def test_models_rebuilt_from_their_state_predict_as_before(fitted_ridge):
    fields = history(synthetic_half(400), 300 * FRAMERATE)
    fitted_lqr = lqr.ControlModel()
    fitted_lqr.weight = 1e-3
    for model in (fitted_lqr, fitted_ridge):
        rebuilt = type(model).from_state(model.state())
        assert type(rebuilt) is type(model)
        assert np.array_equal(rebuilt.predict(fields), model.predict(fields))


def test_positions_point_towards_the_goal_the_home_team_attacks():
    fields = synthetic_half(120)
    fields["ball"][:, 0] = 10.0  # in the away team's half: the home team stands at x = -20
    assert positions.home_direction(fields) == 1
    assert positions.ball_features(fields, 1)[0] == 10 and positions.ball_features(fields, 1)[5] == -20
    turned = {**fields, "home": -fields["home"], "away": -fields["away"], "ball": -fields["ball"]}
    assert positions.home_direction(turned) == -1
    assert np.allclose(positions.ball_features(turned, -1), positions.ball_features(fields, 1))


def synthetic_teams_half(seconds: int) -> dict:
    """synthetic_half with three players per team, so that the tactical features (two per team at least) are known: the
    teams in lines across the pitch, and the ball moving along it."""
    fields = synthetic_half(seconds)
    frames = len(fields["control"])
    across = np.array([-20.0, 0.0, 20.0])
    for side, x in (("home", -20.0), ("away", 20.0)):
        fields[side] = np.zeros((frames, 3, 2))
        fields[side][..., 0] = x + np.array([-10.0, 0.0, 5.0])
        fields[side][..., 1] = across
    fields["ball"][:, 0] = 15 * np.sin(2 * np.pi * np.arange(frames) / (WAVE_S * FRAMERATE))
    return fields


def random_graphs(seed: int, graphs: int = 5, nodes: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random nodes (each home, away or ball), mask and graph features."""
    generator = np.random.default_rng(seed)
    values = generator.normal(size=(graphs, nodes, len(graph_features.NODE_FEATURES)))
    values[..., graph_features.HOME_COLUMN : graph_features.HOME_COLUMN + 3] = np.eye(3)[
        generator.integers(0, 3, (graphs, nodes))
    ]
    return values, generator.random((graphs, nodes)) < 0.8, generator.normal(size=(graphs, 7))


def torch_outputs(network, nodes: np.ndarray, mask: np.ndarray, graph: np.ndarray) -> dict[str, np.ndarray]:
    torch = pytest.importorskip("torch")
    with torch.no_grad():
        inputs = (
            torch.from_numpy(nodes.astype(np.float32)),
            torch.from_numpy(mask),
            torch.from_numpy(graph.astype(np.float32)),
        )
        return {name: value.numpy() for name, value in network(*inputs).items()}


def network_weights(network) -> dict[str, np.ndarray]:
    return {name: value.numpy() for name, value in network.state_dict().items()}


DESIGNS = {
    "submitted": {},
    "attention": {"attention": True},
    "attention, 4 rounds": {"attention": True, "rounds": 4},
}


@pytest.mark.parametrize("design", DESIGNS.values(), ids=DESIGNS.keys())
def test_numpy_graph_network_forecasts_as_the_torch_one(design):
    torch = pytest.importorskip("torch")
    nodes, mask, graph = random_graphs(0)
    torch.manual_seed(0)
    network = graph_training.GraphNet(
        nodes.shape[2], graph.shape[1], node_outputs=20, graph_outputs=40, design=graph_training.Design(**design)
    )
    expected = torch_outputs(network, nodes, mask, graph)
    outputs = graph_network.GraphNetwork(network_weights(network)).outputs(nodes, mask, graph)
    assert np.allclose(outputs["graph"], expected["graph"], atol=1e-5)
    assert np.allclose(outputs["nodes"][mask], expected["nodes"][mask], atol=1e-5)


@pytest.mark.parametrize("attention", [False, True])
def test_numpy_grouped_graph_network_forecasts_as_the_torch_one(attention):
    torch = pytest.importorskip("torch")
    nodes, mask, graph = random_graphs(1)
    torch.manual_seed(0)
    design = graph_training.Design(attention=attention, grouped=True, rounds=3)
    network = graph_training.GraphNet(nodes.shape[2], graph.shape[1], graph_outputs=40, design=design)
    numpy_network = graph_network.GraphNetwork(network_weights(network))
    assert numpy_network.grouped and numpy_network.attention == attention and numpy_network.rounds == 3
    forecast = numpy_network.forecast(nodes, mask, graph)
    assert np.allclose(forecast["graph"], torch_outputs(network, nodes, mask, graph)["graph"], atol=1e-5)


def test_grouped_views_turn_with_the_pitch():
    """Turning the pitch only reorders a grouped network's views: view v of the turned graph is view v ^ g of the
    graph (TacticAI's group convolution), so its forecast turns exactly."""
    torch = pytest.importorskip("torch")
    nodes, mask, graph = random_graphs(2)
    torch.manual_seed(0)
    design = graph_training.Design(attention=True, grouped=True)
    network = graph_network.GraphNetwork(
        network_weights(graph_training.GraphNet(nodes.shape[2], graph.shape[1], graph_outputs=40, design=design))
    )

    def every_view(nodes, graph):
        seen = [graph_network.transformed(nodes, graph, mirror, swap) for mirror, swap in graph_network.VIEWS]
        stacked = np.stack([part[0] for part in seen], 1), mask[:, None], np.stack([part[1] for part in seen], 1)
        return network.outputs(*stacked)["graph"]

    views = every_view(nodes, graph)
    forecast = network.forecast(nodes, mask, graph)["graph"]
    for turn, (mirror, swap) in enumerate(graph_network.VIEWS):
        turned = graph_network.transformed(nodes, graph, mirror, swap)
        assert np.allclose(every_view(*turned), views[:, graph_network.PARTNERS[turn]])
        assert np.allclose(network.forecast(turned[0], mask, turned[1])["graph"], -forecast if swap else forecast)


def test_attention_ignores_untracked_nodes_and_a_lone_node_receives_nothing():
    torch = pytest.importorskip("torch")
    nodes, mask, graph = random_graphs(3)
    torch.manual_seed(0)
    design = graph_training.Design(attention=True)
    network = graph_network.GraphNetwork(
        network_weights(graph_training.GraphNet(nodes.shape[2], graph.shape[1], graph_outputs=40, design=design))
    )
    padded = np.concatenate([nodes, np.random.default_rng(4).normal(size=(5, 3, nodes.shape[2]))], axis=1)
    padded_mask = np.concatenate([mask, np.zeros((5, 3), dtype=bool)], axis=1)
    assert np.allclose(
        network.forecast(padded, padded_mask, graph)["graph"], network.forecast(nodes, mask, graph)["graph"]
    )
    alone = np.zeros_like(mask)
    alone[:, 0] = True
    assert np.isfinite(network.forecast(nodes, alone, graph)["graph"]).all()


def test_a_training_carried_on_from_its_checkpoint_ends_as_one_that_never_stopped(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(graph_training, "CACHE", tmp_path / "graph_cache")
    monkeypatch.setattr(graph_training, "DEVICE", "cpu")
    data = graph_training.joined_halves([graph_training.half_rows(synthetic_teams_half(200)) for _ in range(2)])
    training, validation = np.flatnonzero(data["half"] == 0), np.flatnonzero(data["half"] == 1)
    design = graph_training.Design(attention=True, grouped=True)
    monkeypatch.setattr(graph_training, "MAX_EPOCHS", 2)
    uninterrupted, _ = graph_training.train("graph_control", data, training, validation, 0, design)
    checkpoint = tmp_path / "training.pt"
    monkeypatch.setattr(graph_training, "MAX_EPOCHS", 1)  # stopped after the first epoch
    graph_training.train("graph_control", data, training, validation, 0, design, checkpoint)
    monkeypatch.setattr(graph_training, "MAX_EPOCHS", 2)
    carried_on, _ = graph_training.train("graph_control", data, training, validation, 0, design, checkpoint)
    assert all(np.array_equal(carried_on[name], uninterrupted[name]) for name in uninterrupted)


def test_the_budget_schedule_trains_its_steps_in_whole_epochs(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(graph_training, "CACHE", tmp_path / "graph_cache")
    monkeypatch.setattr(graph_training, "DEVICE", "cpu")
    data = graph_training.joined_halves([graph_training.half_rows(synthetic_teams_half(200)) for _ in range(2)])
    training, validation = np.flatnonzero(data["half"] == 0), np.flatnonzero(data["half"] == 1)
    steps_per_epoch = -(-len(training) // graph_training.BATCH)
    monkeypatch.setattr(graph_training, "STEP_BUDGET", 3 * steps_per_epoch)
    monkeypatch.setattr(graph_training, "PATIENCE", 1)  # not used by the budget
    checkpoint = tmp_path / "training.pt"
    design = graph_training.Design(schedule="budget")
    graph_training.train("graph_control", data, training, validation, 0, design, checkpoint)
    assert torch.load(checkpoint, weights_only=True)["epoch"] == 3


def test_networks_cached_before_there_were_designs_are_still_found(tmp_path, monkeypatch):
    """The submitted design's cache key is the one used before designs existed."""
    pytest.importorskip("torch")
    monkeypatch.setattr(graph_training, "CACHE", tmp_path)
    monkeypatch.setattr(graph_training, "CONTROL_DESIGN", graph_training.Design())
    halves = [synthetic_teams_half(200) for _ in range(2)]
    settings = ["graph_control", 0, graph_training.VERSION, graph_training.HIDDEN, graph_training.ROUNDS]
    settings += [graph_training.BATCH, graph_training.LEARNING_RATE, graph_training.WEIGHT_DECAY]
    settings += [graph_training.MAX_EPOCHS, graph_training.PATIENCE, graph_training.HUBER_M]
    keys = [str(setting) for setting in settings] + [graph_training.fingerprint(fields) for fields in halves]
    name = hashlib.sha1("|".join(keys).encode()).hexdigest()[:16]
    np.savez(tmp_path / f"network_graph_control_{name}.npz", cached=np.ones(1))
    assert list(graph_training.trained_network("graph_control", halves)) == ["cached"]


def test_a_graph_control_experiment_needs_out_and_weights_of_its_own(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(graph_training, "CONTROL_DESIGN", graph_training.Design())
    monkeypatch.setattr(graph_training, "DEVICE", graph_training.DEVICE)
    parser = argparse.ArgumentParser()
    forecast_pipeline.add_arguments(parser)
    with pytest.raises(SystemExit, match="experiment"):
        forecast_pipeline.run(parser.parse_args(["--graph-control-attention", "--weights", "experiments/weights"]))
    assert graph_training.CONTROL_DESIGN == graph_training.Design(attention=True)


def test_graph_network_forecast_turns_with_the_pitch():
    torch = pytest.importorskip("torch")
    torch.manual_seed(1)
    network = graph_training.GraphNet(len(graph_features.NODE_FEATURES), 7, node_outputs=20, graph_outputs=40)
    weights = {name: value.numpy() for name, value in network.state_dict().items()}
    graph = graph_features.cutoff_graph(history(synthetic_teams_half(400), 300 * FRAMERATE))
    batch = graph_features.batched([graph_features.tracked_only(graph)])
    forecast = graph_network.GraphNetwork(weights).forecast(batch["nodes"], batch["mask"], batch["graph"])
    swapped = graph_network.transformed(batch["nodes"], batch["graph"], mirror=False, swap=True)
    turned = graph_network.GraphNetwork(weights).forecast(swapped[0], batch["mask"], swapped[1])
    assert np.allclose(turned["graph"], -forecast["graph"])  # the home control's change is the away control's
    assert np.allclose(turned["nodes"], -forecast["nodes"])


def test_graph_features_do_not_depend_on_which_way_the_home_team_attacks():
    fields = synthetic_teams_half(400)
    turned = {**fields, "home": -fields["home"], "away": -fields["away"], "ball": -fields["ball"]}
    first, second = (graph_features.cutoff_graph(history(half, 300 * FRAMERATE)) for half in (fields, turned))
    assert first["direction"] == -second["direction"]
    assert np.allclose(first["nodes"], second["nodes"]) and np.allclose(first["lqr_change"], second["lqr_change"])


@pytest.fixture(scope="module")
def fitted_graph_stack(tmp_path_factory) -> graph_stack.ControlModel:
    pytest.importorskip("torch")
    cache, epochs = graph_training.CACHE, graph_training.MAX_EPOCHS
    graph_training.CACHE, graph_training.MAX_EPOCHS = tmp_path_factory.mktemp("graph_cache"), 1
    try:
        return graph_stack.ControlModel().fit([synthetic_teams_half(400) for _ in range(4)])
    finally:
        graph_training.CACHE, graph_training.MAX_EPOCHS = cache, epochs


def test_graph_stack_forecasts_and_saves(fitted_graph_stack, tmp_path):
    fields = history(synthetic_teams_half(400), 300 * FRAMERATE)
    forecast = fitted_graph_stack.predict(fields)
    assert forecast.shape == (FORECAST_FRAMES, 2) and np.isfinite(forecast).all()
    assert np.allclose(forecast.sum(axis=1), 1) and (forecast >= 0).all() and (forecast <= 1).all()
    weights = fitted_graph_stack.stack_weights
    assert weights.shape == (graph_stack.FIRST_KNOTS, len(graph_stack.BASE_MODELS))
    assert (weights >= 0).all() and np.allclose(weights.sum(axis=1), 1)
    assert ((fitted_graph_stack.blend_weights >= 0) & (fitted_graph_stack.blend_weights <= 1)).all()
    fitted_graph_stack.save(tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == [graph_stack.WEIGHTS_FILE]
    assert np.array_equal(graph_stack.ControlModel(tmp_path).predict(fields), forecast)


def test_a_graph_stack_with_tacticai_style_graph_control_saves_and_loads(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(graph_training, "CACHE", tmp_path / "graph_cache")
    monkeypatch.setattr(graph_training, "MAX_EPOCHS", 1)
    monkeypatch.setattr(graph_training, "CONTROL_DESIGN", graph_training.Design(attention=True, grouped=True, rounds=3))
    model = graph_stack.ControlModel().fit([synthetic_teams_half(400) for _ in range(4)])
    assert model.parts["graph control"].grouped and model.parts["graph control"].rounds == 3
    assert not model.parts["graph positions"].grouped and model.parts["graph positions"].rounds == graph_training.ROUNDS
    fields = history(synthetic_teams_half(400), 300 * FRAMERATE)
    model.save(tmp_path / "weights")
    assert np.array_equal(graph_stack.ControlModel(tmp_path / "weights").predict(fields), model.predict(fields))


def test_the_graph_stack_holds_out_only_the_cross_fitted_matches_and_records_its_matches(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(graph_training, "CACHE", tmp_path / "graph_cache")
    monkeypatch.setattr(graph_training, "MAX_EPOCHS", 1)

    class Steps(list):
        def step(self, label):
            self.append(label)

    steps = Steps()
    halves = [synthetic_teams_half(400) for _ in range(6)]
    model = graph_stack.ControlModel().fit(halves, steps, cross_fitted=[False, True, True])
    assert steps == [f"match {index} forecast by the base models fitted without it" for index in (2, 3)]
    model.save(tmp_path, trained_on=["PFF-1", "DFL-MAT-B", "DFL-MAT-A"])
    with np.load(tmp_path / graph_stack.WEIGHTS_FILE) as saved:
        assert saved["trained_on"].tolist() == ["DFL-MAT-A", "DFL-MAT-B", "PFF-1"]


def test_the_graph_stack_forecasts_without_torch_or_scikit_learn():
    imports = "import sys, pitch_control_forecast.graph_stack; print(*sys.modules)"
    loaded = {
        name.split(".")[0] for name in subprocess.check_output([sys.executable, "-c", imports], text=True).split()
    }
    assert loaded.isdisjoint({"torch", "sklearn", "pipelines", "data_loading", "preprocessing", "analysis"})


def test_networks_trained_in_parallel_are_those_the_fits_ask_for():
    matches = ["PFF-1", "PFF-2", "J1", "J2", "J3"]  # the PFF games first, as pipelines.forecast.run orders them
    halves = {(match, half): {"name": f"{match} {half}"} for match in matches for half in ("first", "second")}

    def names(chosen):
        return tuple(fields["name"] for fields in chosen)

    final_fit = {names(chosen) for chosen in forecast_pipeline.network_training_sets(halves, scoring=False)}
    without = [
        names(fields for (match, _), fields in halves.items() if match not in held_out)
        for held_out in ({"J1"}, {"J2"}, {"J3"})
    ]
    assert final_fit == {names(halves.values()), *without}  # the PFF games are never held out
    scored = {names(chosen) for chosen in forecast_pipeline.network_training_sets(halves, scoring=True)}
    pairs = [{"J1", "J2"}, {"J1", "J3"}, {"J2", "J3"}]
    assert scored == final_fit | {names(f for (m, _), f in halves.items() if m not in pair) for pair in pairs}
