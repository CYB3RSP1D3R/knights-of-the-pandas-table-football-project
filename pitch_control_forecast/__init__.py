"""Control models that forecast the home and away Voronoi control at every frame of the 40 s after a cutoff, from the
spec's input fields (pitch_control_forecast_specifications.md): `fields.py` holds what the models share; every other
module is one model, a `ControlModel` with `fit(halves)`, `save(submission_dir)` and `predict(tracking)`, which
`ControlModel(submission_dir)` loads as the grader does. pipelines.forecast trains them."""
