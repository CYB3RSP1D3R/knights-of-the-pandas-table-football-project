"""The stacking notebook's definitions (control_stacking.ipynb), loaded without its long evaluation loops, so the graph
models are scored exactly as the chosen model was: the same cutoffs, out-of-fold base forecasts (cached in
experiments/stacking), stack, second stage and band errors."""

import ast
import json
from pathlib import Path

ROOT = next(folder for folder in (Path.cwd(), *Path(__file__).resolve().parents) if (folder / "main.py").exists())
NOTEBOOK = ROOT / "archived_experiments" / "pitch_control_forecast" / "control_stacking.ipynb"

ALL = "all"
KEEP = {  # cell index: ALL (every statement) or the names whose assignments run (defs, classes, imports always run)
    1: ALL,
    2: ALL,
    3: ALL,
    5: ALL,
    7: ["halves", "cutoffs", "targets", "<for>"],
    9: ALL,
    10: ALL,
    12: ALL,
    14: [],
    16: [],
    26: [],
    28: ["MAX_TREES", "REGULARISED", "NO_HALF_MEAN"],
    33: ["PRUNED", "FAST_WEIGHTS"],
    37: ["FIRST_STAGE_FRAMES", "FADE_SHARE", "possession_ahead"],
    41: ["FIRST_KNOTS", "BASELINE"],
    50: ALL,
    51: ["cutoff_positions", "lqr_shapes", "ball_ahead"],
    59: ALL,
    60: ALL,
    61: ["fitted_balls"],
    67: ["PER_HORIZON"],
    71: ["CONTEXT_FEATURES", "cutoff_context", "BALL_MODELS", "forecasts"],
    74: ["CHOSEN", "ABSOLUTE_STACK", "VARIANTS"],
}


def assigned_names(node: ast.stmt) -> set[str]:
    """The names an assignment binds, a subscript's container included (BALL_MODELS[...] = ...)."""
    names = set()
    for target in getattr(node, "targets", [getattr(node, "target", None)]):
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            names.add(target.value.id)
        elif isinstance(target, ast.Tuple):
            names |= {element.id for element in target.elts if isinstance(element, ast.Name)}
    return names


def kept(node: ast.stmt, keep) -> bool:
    """Whether statement `node` of a cell runs: every one in an ALL cell; otherwise imports, definitions, assignments
    of kept names, and loops if "<for>" is kept."""
    if keep == ALL:
        return not (isinstance(node, ast.Expr) and not isinstance(node.value, ast.Call))  # a bare value only displays
    if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
        return True
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        return bool(assigned_names(node) & set(keep))
    return isinstance(node, ast.For) and "<for>" in keep


def load() -> dict:
    """The notebook's namespace after running the kept statements of the KEEP cells."""
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    namespace = {"display": print, "__name__": "stacking_notebook"}
    for index, keep in KEEP.items():
        tree = ast.parse("".join(cells[index]["source"]))
        tree.body = [node for node in tree.body if kept(node, keep)]
        exec(compile(tree, f"{NOTEBOOK.name}[{index}]", "exec"), namespace)
    return namespace
