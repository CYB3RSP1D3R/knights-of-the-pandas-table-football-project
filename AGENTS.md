# AGENTS.md

Instructions for AI assistants (GitHub Copilot, Cursor, Codex, Claude, ChatGPT, Gemini and others) working on this repository. Follow them in every task.

## About this project

- A course project by a team of four students, in Python with Jupyter notebooks.
- The course allows AI help, but every student must be able to explain everything the team submits, without notes. Your job is to help us understand and decide, not to decide for us.

## How to help

- Use the libraries already in the package list (see "Where files go") unless we ask for something new.
- After writing or changing code, explain to us in plain words what each part does and why. Follow "Code style" for the code itself.
- When there is a choice to make (a model, a metric, a threshold, a parameter, a feature), offer two or three options with their trade-offs and a way to compare them on our data, such as cross-validation scores. Don't present one option as the final answer; the team decides.
- Suggest how to check that code and results are correct: a quick test on a small sample, a sanity check of the output, a comparison with a simple baseline.
- Never invent results. Report numbers only from code that was actually run, and say so when you haven't run something.
- For report and presentation text, give feedback and suggestions instead of writing final text for us to submit. The submitted wording must be our own.
- If a request would break these rules (for example, "just write the whole analysis"), say so and suggest a way of working that keeps us able to explain the result.

## Code style

### Readability

- Write self-explanatory code: clear names for variables, functions and files, small functions that each do one thing, and simple steps a teammate can follow.
- Use a non-obvious construction (for example, a dense one-liner or a low-level optimization) only when it significantly improves performance. When you do, add a comment that says what it does and why it's needed.
- Keep comments to a minimum. Add them only to explain a non-obvious construction (see above) or to separate the steps of a very long piece of code. Never repeat what the code already says.
- Keep docstrings short yet complete: one line on what the function does, then its parameters and what it returns.

### Formatting

We format all Python code, notebooks included, with a Black-style formatter. Its details are left open for you to fill in from the repository's configuration (`pyproject.toml`, `ruff.toml`, `setup.cfg` or `.pre-commit-config.yaml`). Describe only what is actually configured; if nothing is configured yet, leave the lines as they are and ask us.

- Formatter: Black 24.1.0 with its Jupyter extra (`black[jupyter]` in `requirements.txt`), configured in `pyproject.toml`.
- Settings (for example, line length): line length 120; everything else is Black's default. A line that doesn't fit is split at its brackets, with their contents together on one indented line, or one item per line if that is still too long. A bracket whose last item is followed by a comma stays split one item per line, so add that comma where you want a split kept.
- Command to format the files you changed: `black <files>`, for example `black pipelines/model.py`.
- Command to check formatting without changing files: `black --check <files>`.
- Not formatted yet: `pitch_control/pitch_control_models.py`, `pitch_control/pitch_control_video.py`, `preprocessing/trajectory_restoring.py`, `data_loading/load_full_dataset.py` and `data_loading/load_one_match.py`. Formatting one of them changes many lines, so do it in a commit of its own.

Rules:

- Before you finish a task, format the files you changed, then run the check command to confirm.
- Don't reformat files you didn't otherwise change; it makes pull requests hard to review.
- If the formatter isn't installed, say so instead of formatting by hand.

## Disclosure

- The course requires a short Acknowledgements note at the top of every deliverable for any help received, including help from AI.
- When you contribute code or ideas to a deliverable, remind us to add or update that note, and suggest a draft sentence in this form: "I used [tool] to help with [section or code block], and I validated the results by [how we checked it]."
- Leave the "validated by" part for us to fill in. Never state that something was checked unless we checked it.

## Data and privacy

- Course datasets are fine to work with.
- Don't read, print or copy anything proprietary, anything that personally identifies real athletes, or any data shared with us under restriction. If you aren't sure whether a file is allowed, stop and ask.
- Never put passwords or API keys in code, notebooks or commits.
- `data_matches/pff/` holds PFF FC's World Cup 2022 games, shared with us under PFF's terms: train on them, but don't copy them anywhere else, don't print their player names, and keep the Drive link PFF sent out of code, notebooks and commits.

## Where files go

The paths in this section are left open for you to fill in from the folders that actually exist in the repository. If a folder doesn't exist yet, ask us before creating it.

- Finished code, as `.py` files: `data_loading/`, `preprocessing/`, `kinematics/`, `pitch_control/`, `analysis/` and `pipelines/`, run through `main.py`; tests in `tests/`. Each functionality has its own folder; put the code in the folder it belongs to, not in notebooks.
- Notebooks, for exploration only. Notebooks are temporary and will be removed at the end of the project, so keep as few as possible on `main`.
- Shared results (CSVs, charts), committed together with the code that produced them: `outputs/<pipeline>/`, written by `python3 main.py <pipeline>`. `outputs/baseline_published/` holds the published baseline tables that the tests compare with.
- Test runs and experiments, not committed: `experiments/` (git-ignored). The pipelines write there with `--out`, for example `python3 main.py model --window 15 --out experiments/model_window15`.
- Downloaded match data and the cached per-match tables, both git-ignored: `data_matches/` and `outputs/cache/`.
- Python package list (if you add a package, add it here): `requirements.txt`
- Use paths relative to the repository root, never absolute paths such as `C:\Users\...`.

## Codebase structure

This section describes what each part of the code does, so anyone, human or AI, can find their way around without reading every file. It is left open for you to fill in from the actual repository and to keep up to date.

- Describe only files and folders that exist. Read a file before you describe it; don't guess.
- Give one line per important folder or module: its path, then what it does in a few words.
- When you add, move or remove a module, update this section in the same pull request.

- Entry point (what to run first): `main.py` (`python3 main.py download`, then `python3 main.py <pipeline>`; see "Running" in `README.md`).
- Folders and modules: the "Codebase structure" table in `README.md`, one line per folder. Keep that table up to date instead of listing them here.

## Git

- Never commit or push to `main`. Work on a branch named after the task; changes reach `main` only through a reviewed pull request.
- You may run Git commands that only read, such as `git status`, `git log`, `git diff`, `git show`, or `git branch` to list branches.
- Ask before running any Git command that changes something, such as `git add`, `git commit`, `git push`, `git pull`, `git merge`, `git switch`, `git stash`, `git restore`, `git reset`, or creating or deleting branches. Say what the command will change and wait for our answer. If it discards work or rewrites history (for example `git push --force` or `git reset --hard`), also say what would be lost.
- Keep commits small, with short messages such as "Add ..." or "Fix ...".
- Don't commit `.venv/`, the experiments folder, data files larger than a few MB, or notebook outputs unless we ask.
