"""Checks of the submission packer (pipelines.submission) on small folders."""

import numpy as np
import pytest

from pipelines import submission
from pipelines.submission import build, content_problems, third_party_imports, training_record


def test_third_party_imports_leave_out_the_standard_library_and_the_submission_itself(tmp_path):
    (tmp_path / "helpers").mkdir()
    (tmp_path / "helpers" / "tools.py").write_text("import json\nfrom scipy.linalg import expm\nfrom . import other\n")
    (tmp_path / "control_model.py").write_text("import numpy as np\nfrom helpers.tools import expm\n")
    assert third_party_imports(tmp_path) == {"numpy", "scipy"}


def test_content_problems_flag_data_compiled_files_and_absolute_paths(tmp_path):
    (tmp_path / "control_model.py").write_text('WEIGHTS = "weights.npz"\n')
    (tmp_path / "weights.npz").write_bytes(b"")
    (tmp_path / "tracking.csv").write_text("x,y\n")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "paths.py").write_text('DATA = "/Users/someone/data"\n')
    assert content_problems(tmp_path) == [
        "__pycache__: compiled files",
        "paths.py: an absolute path",
        "tracking.csv: not one of ['.json', '.npz', '.pkl', '.py', '.txt']",
    ]


def test_build_leaves_a_folder_that_is_not_a_submission_as_it_is(tmp_path):
    (tmp_path / "notes.py").write_text("")
    with pytest.raises(SystemExit):
        build(tmp_path, {"control_model.py": "graph_stack"})
    assert (tmp_path / "notes.py").exists()


def test_build_puts_helpers_at_their_paths_and_weights_at_the_top_level(tmp_path):
    build(tmp_path / "submission", {"control_model.py": "graph_stack"})
    assert (tmp_path / "submission" / "control_model.py").is_file()
    assert (tmp_path / "submission" / "pitch_control_forecast" / "fields.py").is_file()
    assert (tmp_path / "submission" / "graph_stack.npz").is_file()
    assert not (tmp_path / "submission" / "pitch_control_forecast" / "weights").exists()


def test_build_accepts_one_weight_file_listed_by_two_models(tmp_path, monkeypatch):
    shared = "possession_forecast/forecast_weights.npz"
    monkeypatch.setitem(submission.MODELS, "event_model.py", {"twin": ("shot_prediction/event_model.py", [], [shared])})
    build(tmp_path / "submission", {"forecast_model.py": "logistic", "event_model.py": "twin"})
    assert (tmp_path / "submission" / "forecast_weights.npz").is_file()


def test_build_refuses_two_weight_files_with_the_same_name(tmp_path, monkeypatch):
    clashing = {"forecast_model.py": {"twin": ("possession_forecast/forecast_model.py", [], ["other/graph_stack.npz"])}}
    monkeypatch.setitem(submission.MODELS, "forecast_model.py", clashing["forecast_model.py"])
    with pytest.raises(SystemExit, match="graph_stack.npz"):
        build(tmp_path / "submission", {"forecast_model.py": "twin", "control_model.py": "graph_stack"})
    assert not (tmp_path / "submission").exists()


def test_training_record_lists_the_matches_of_each_packed_model(tmp_path, monkeypatch):
    weights = tmp_path / "forecast_weights.npz"
    np.savez(weights, trained_on=np.array(["J03WMX", "PFF-10502"]))
    monkeypatch.setitem(submission.TRAINED_ON, "forecast_model.py", {"logistic": (str(weights), "trained_on")})
    record = training_record({"forecast_model.py": "logistic", "control_model.py": None, "event_model.py": "logistic"})
    assert "forecast_model.py (task 1, logistic): 2 matches\nDFL-MAT-J03WMX\nPFF-10502\n" in record
    assert "event_model.py (task 3, logistic): 6 matches\nDFL-MAT-J03WMX\n" in record
    assert "PFF-...: " in record and "control_model.py" not in record


def test_training_record_refuses_weights_that_do_not_record_their_matches(tmp_path, monkeypatch):
    weights = tmp_path / "forecast_weights.npz"
    np.savez(weights, coef=np.zeros(3))
    monkeypatch.setitem(submission.TRAINED_ON, "forecast_model.py", {"logistic": (str(weights), "trained_on")})
    with pytest.raises(SystemExit, match="does not record"):
        training_record({"forecast_model.py": "logistic"})
