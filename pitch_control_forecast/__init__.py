"""The graph stack (graph_stack.py), the control model we submit: it forecasts the home and away Voronoi control at
every frame of the 40 s after a cutoff from the spec's input fields (forecast_specifications.md), and
`ControlModel(submission_dir)` loads it as the grader does. pipelines.forecast trains and scores it. The other modules
are its parts:

- fields.py: what the parts share (the Voronoi control, kinematics at the cutoff, forecasts at every frame);
- lqr.py, ridge.py: the LQR and the ridge regression the stack is built from;
- positions.py, tactical_features.py: features of where the players and the ball are;
- graph_features.py, graph_network.py: the graph of a cutoff and the graph networks' forecast in numpy;
- graph_training.py: the graph networks' training with torch (not part of the submission);
- second_stage.py: the stack's weights and the second-stage ridge's inputs.

Acknowledgements: We used Claude Code to help write this package and this overview of it, and we validated the results
by running the code and checking numerical results."""
