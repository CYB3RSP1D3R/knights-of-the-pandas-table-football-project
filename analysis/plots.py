"""Figures of the pipelines. Every function saves a PNG at `path`, closes it and returns `path`."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import to_rgb
from scipy.stats import norm

from analysis.regression import line
from preprocessing.roles import ROLE_ORDER

DPI = 200
ROLE_COLOUR = {"Goalkeeper": "gold", "Defender": "tab:blue", "Midfielder": "tab:green", "Forward": "tab:red"}


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _text_colour(background: str) -> str:
    """Near-black on a light `background` colour, white on a dark one."""
    red, green, blue = to_rgb(background)
    return "#1a1817" if 0.299 * red + 0.587 * green + 0.114 * blue > 0.6 else "white"


def _headline(fig: plt.Figure, title: str, subtitle: str = "") -> float:
    """Bold title and grey subtitle at the top left; returns the top of the area left for the
    axes. Plain texts, not a suptitle, which tight_layout would make room for a second time."""
    inch = 1 / fig.get_figheight()
    fig.text(0.01, 1 - 0.1 * inch, title, fontsize=13, fontweight="bold", va="top")
    if subtitle:
        fig.text(0.01, 1 - 0.42 * inch, subtitle, fontsize=10, color="grey", va="top")
    return 1 - (0.75 if subtitle else 0.5) * inch


# The baseline's figures


def role_facets(df: pd.DataFrame, x: str, y: str, xlabel: str, ylabel: str, title: str, path: Path) -> Path:
    """Figure 1: y against x with a regression line, one panel per role."""
    sns.set_theme(style="whitegrid")
    grid = sns.lmplot(
        data=df,
        x=x,
        y=y,
        col="role",
        col_wrap=2,
        hue="role",
        height=4,
        aspect=1.2,
        ci=None,
        scatter_kws={"alpha": 0.5, "s": 35},
        line_kws={"linewidth": 2},
        legend=False,
        facet_kws={"sharex": False, "sharey": False},
        col_order=[role for role in ROLE_ORDER if role in set(df["role"])],
    )
    grid.set_axis_labels(xlabel, ylabel)
    grid.set_titles("{col_name}")
    grid.figure.suptitle(title, y=1.03)
    sns.reset_orig()
    return _save(grid.figure, path)


def regression_scatter(df: pd.DataFrame, x: str, y: str, xlabel: str, ylabel: str, title: str, path: Path) -> Path:
    """Figures 2 and 4: y against x with a regression line and the zero lines."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.regplot(data=df, x=x, y=y, ci=None, scatter_kws={"s": 65, "alpha": 0.75}, line_kws={"color": "red"}, ax=ax)
    ax.axhline(0, color="gray", linestyle="--", alpha=0.6)
    ax.axvline(0, color="gray", linestyle="--", alpha=0.6)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    sns.reset_orig()
    return _save(fig, path)


def lomo_bars(summary: pd.DataFrame, path: Path, title: str = "Baseline comparison: leave-one-match-out") -> Path:
    """Figure 3: the mean held-out MAE of every model (columns model, mae)."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=summary, x="mae", y="model", ax=ax)
    for i, value in enumerate(summary["mae"]):
        ax.text(value + 0.005, i, f"{value:.3f}", va="center")
    ax.set(
        title=title, xlabel="Mean absolute error (percentage points)", ylabel="", xlim=(0, summary["mae"].max() * 1.18)
    )
    sns.reset_orig()
    return _save(fig, path)


# The model's and the comparison's figures


def role_panels(
    df: pd.DataFrame, x: str, y: str, xlabel: str, ylabel: str, title: str, subtitle: str, path: Path
) -> Path:
    """y against x, one panel per outfield role, coloured by match, with the regression line and its slope, R² and n."""
    roles = [role for role in ROLE_ORDER[1:] if role in set(df["role"])]
    matches = sorted(df["match"].unique())
    colours = dict(zip(matches, plt.cm.tab10(np.arange(len(matches)))))
    fig, axes = plt.subplots(1, len(roles), figsize=(6 * len(roles), 5.5), sharey=True, squeeze=False)
    for ax, role in zip(axes[0], roles):
        data = df[df["role"] == role].dropna(subset=[x, y])
        for match, rows in data.groupby("match"):
            ax.scatter(rows[x], rows[y], color=colours[match], s=25, alpha=0.7, label=match[-6:])
        fit = line(data[x], data[y])
        xs = np.linspace(data[x].min(), data[x].max(), 2)
        ax.plot(xs, fit["slope"] * xs + fit["intercept"], color="black")
        panel = f"{role}  (slope {fit['slope']:.2f}, R² {fit['r2']:.2f}, n {fit['n']})"
        ax.set(title=panel, xlabel=xlabel)
    axes[0, 0].set_ylabel(ylabel)
    axes[0, 0].legend(title="match", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, _headline(fig, title, subtitle)))
    return _save(fig, path)


def scatter_panels(
    panels: list[tuple[pd.Series, pd.Series, str, str]],
    title: str,
    path: Path,
    subtitle: str = "",
    diagonal: bool = False,
) -> Path:
    """One scatter with its regression line (slope, R², n) per (x, y, xlabel, ylabel); `diagonal`
    adds the line y = x."""
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 5.5), squeeze=False)
    for ax, (x, y, xlabel, ylabel) in zip(axes[0], panels):
        known = x.notna() & y.notna()
        fit = line(x[known], y[known])
        ax.scatter(x[known], y[known], s=25, alpha=0.7)
        xs = np.linspace(x[known].min(), x[known].max(), 2)
        ax.plot(xs, fit["slope"] * xs + fit["intercept"], color="black")
        if diagonal:
            ax.plot(ax.get_xlim(), ax.get_xlim(), color="grey", ls="--", lw=1)
        panel = f"slope {fit['slope']:.4f}, R² {fit['r2']:.2f}, n {fit['n']}"
        ax.set(xlabel=xlabel, ylabel=ylabel, title=panel)
    fig.tight_layout(rect=(0, 0, 1, _headline(fig, title, subtitle)))
    return _save(fig, path)


def grouped_bars(table: pd.DataFrame, ylabel: str, title: str, path: Path) -> Path:
    """Bars of a (groups × series) table, e.g. load per minute by role and score state."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colours = ["tab:red", "grey", "tab:green"][: table.shape[1]]
    table.plot(kind="bar", ax=ax, color=colours, width=0.75)
    ax.set(ylabel=ylabel, xlabel="")
    ax.tick_params(axis="x", rotation=0)
    ax.set_title(title, loc="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def forest(slopes: pd.DataFrame, xlabel: str, title: str, path: Path, subtitle: str = "") -> Path:
    """Slopes with 95 % intervals (columns variant, role, slope, se): a row per variant, a colour per role."""
    variants = list(dict.fromkeys(slopes["variant"]))
    roles = [role for role in ROLE_ORDER if role in set(slopes["role"])]
    fig, ax = plt.subplots(figsize=(10, 1.2 + 1.3 * len(variants)))
    for i, variant in enumerate(variants):
        for j, role in enumerate(roles):
            row = slopes[(slopes["variant"] == variant) & (slopes["role"] == role)]
            if not len(row):
                continue
            ax.errorbar(
                row["slope"].iloc[0],
                i + (j - (len(roles) - 1) / 2) * 0.22,  # the roles side by side around the row
                xerr=1.96 * row["se"].iloc[0],
                fmt="o",
                color=ROLE_COLOUR[role],
                capsize=3,
                label=role if i == 0 else None,
            )
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(range(len(variants)), variants)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.legend(title="role")
    fig.tight_layout(rect=(0, 0, 1, _headline(fig, title, subtitle)))
    return _save(fig, path)


def residual_audit(df: pd.DataFrame, title: str, path: Path) -> Path:
    """Residuals (columns fitted, resid, role, match) against the fitted values, by match, by role,
    and on a normal Q-Q plot."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0, 0]
    for role in ROLE_ORDER[1:]:
        data = df[df["role"] == role]
        colour = ROLE_COLOUR[role]
        ax.scatter(data["fitted"], data["resid"], s=15, alpha=0.6, color=colour, label=role)
    ax.axhline(0, color="black", lw=1)
    ax.set(xlabel="fitted", ylabel="residual", title="residuals vs fitted")
    ax.legend()

    matches = sorted(df["match"].unique())
    roles = [role for role in ROLE_ORDER if role in set(df["role"])]
    for ax, by, groups, labels in (
        (axes[0, 1], "match", matches, [match[-6:] for match in matches]),
        (axes[1, 0], "role", roles, roles),
    ):
        ax.boxplot([df.loc[df[by] == group, "resid"] for group in groups])
        ax.set_xticks(range(1, len(groups) + 1), labels)
        ax.set_title(f"residuals by {by}")

    ax = axes[1, 1]
    residuals = np.sort(df["resid"].to_numpy())
    quantiles = norm.ppf((np.arange(len(residuals)) + 0.5) / len(residuals))
    spread = residuals.std()
    ax.scatter(quantiles, residuals, s=10)
    ax.plot([quantiles.min(), quantiles.max()], [quantiles.min() * spread, quantiles.max() * spread], color="black")
    ax.set(title="normal Q-Q", xlabel="normal quantile", ylabel="residual")

    fig.tight_layout(rect=(0, 0, 1, _headline(fig, title)))
    return _save(fig, path)


# The evaluation's figures


def ladder(table: pd.DataFrame, xlabel: str, title: str, path: Path, subtitle: str = "") -> Path:
    """One panel per direction (columns direction, step, value, se): every step's value with its
    95 % interval, and the first step's value as a dotted line."""
    directions = list(dict.fromkeys(table["direction"]))
    most_steps = table.groupby("direction").size().max()
    fig, axes = plt.subplots(
        1, len(directions), figsize=(7.5 * len(directions), 1.2 + 0.42 * most_steps), sharex=True, squeeze=False
    )
    for ax, direction in zip(axes[0], directions):
        steps = table[table["direction"] == direction].reset_index(drop=True)
        y = np.arange(len(steps))
        ax.errorbar(steps["value"], y, xerr=1.96 * steps["se"], fmt="o", color="black", capsize=3)
        ax.axvline(steps["value"].iloc[0], color="grey", ls=":", lw=1)
        ax.axvline(0, color="black", lw=1)
        ax.set_yticks(y, steps["step"])
        ax.invert_yaxis()
        ax.set_title(direction, loc="left", fontsize=11)
        ax.set_xlabel(xlabel)
    fig.tight_layout(rect=(0, 0, 1, _headline(fig, title, subtitle)))
    return _save(fig, path)


def calibration(curves: pd.DataFrame, title: str, path: Path, subtitle: str = "") -> Path:
    """Observed rate against predicted probability per bin (columns model, goalkeepers, predicted, observed):
    a colour per model, goalkeepers in solid and out dashed. A calibrated model lies on the diagonal."""
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    colours = dict(zip(dict.fromkeys(curves["model"]), plt.cm.tab10.colors))
    for (model, gk), curve in curves.groupby(["model", "goalkeepers"], sort=False):
        ax.plot(
            curve["predicted"],
            curve["observed"],
            marker="o",
            ms=3,
            ls="-" if gk == "in" else "--",
            color=colours[model],
            label=f"{model}, goalkeepers {gk}",
        )
    ax.plot([0, 1], [0, 1], color="grey", lw=1)
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="passing team's control of the end point (binned)",
        ylabel="share of the passes completed",
    )
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(rect=(0, 0, 1, _headline(fig, title, subtitle)))
    return _save(fig, path)


def _pitch_lines(ax: plt.Axes, pitch) -> None:
    """Outline, halfway line, centre circle and penalty boxes; the pitch fills the axes."""
    (x0, x1), (y0, y1) = pitch.xlim, pitch.ylim
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    style = dict(color="black", lw=0.7)
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], **style)
    ax.plot([cx, cx], [y0, y1], **style)
    ax.add_patch(plt.Circle((cx, cy), 9.15, fill=False, **style))
    box_y = [cy - 20.16, cy - 20.16, cy + 20.16, cy + 20.16]
    for x, sign in ((x0, 1), (x1, -1)):
        ax.plot([x, x + sign * 16.5, x + sign * 16.5, x], box_y, **style)
    ax.set(xlim=(x0 - 1.5, x1 + 1.5), ylim=(y0 - 1.5, y1 + 1.5), aspect="equal")
    ax.axis("off")


def frame_models(
    maps: dict[str, np.ndarray],
    baseline: str,
    pitch,
    home: np.ndarray,
    away: np.ndarray,
    home_v: np.ndarray,
    away_v: np.ndarray,
    ball: np.ndarray,
    pass_line: np.ndarray,
    title: str,
    path: Path,
    subtitle: str = "",
) -> Path:
    """One frame under every model. On top, the home control of each map (label -> (rows,
    columns) array, row 0 on pitch.ylim[0]; red = home, blue = away); below, the cells whose owner
    (control above or below 0.5) differs from `baseline`'s map. Players with their velocities
    (arrows to where they would be in 1 s), the ball and the pass (x0, y0, x1, y1)."""
    labels = list(maps)
    fig, axes = plt.subplots(2, len(labels), figsize=(4.3 * len(labels), 7.4), squeeze=False)
    extent = (*pitch.xlim, *pitch.ylim)
    base = maps[baseline]
    for i, label in enumerate(labels):
        top, bottom = axes[0, i], axes[1, i]
        top.imshow(maps[label], extent=extent, origin="lower", cmap="RdBu_r", vmin=0, vmax=1, alpha=0.75)

        # The title says how much differs (below, equal-aspect axes leave no room for a title)
        note = "the baseline's definition"
        if label != baseline:
            differs = ((maps[label] > 0.5) != (base > 0.5)) & (maps[label] != 0.5) & (base != 0.5)
            bottom.imshow(differs, extent=extent, origin="lower", cmap="Greys", vmin=0, vmax=1.6)
            note = f"owner differs below: {100 * differs.mean():.1f} % of the pitch"
        top.set_title(f"{label}\n{note}", fontsize=10)

        for ax in (top, bottom):
            _pitch_lines(ax, pitch)
            for xy, colour in ((home, "red"), (away, "royalblue")):
                ax.scatter(*xy.T, color=colour, edgecolor="black", s=20, lw=0.5, zorder=3)
            ax.scatter(*ball, color="yellow", edgecolor="black", s=16, lw=0.6, zorder=4)
        for xy, v in ((home, home_v), (away, away_v)):
            top.quiver(*xy.T, *v.T, angles="xy", scale_units="xy", scale=1, width=0.004, color="black", zorder=4)
        top.annotate(
            "",
            xy=pass_line[2:],
            xytext=pass_line[:2],
            zorder=5,
            arrowprops=dict(arrowstyle="->", color="black", lw=1.4, ls="--"),
        )
    fig.tight_layout(rect=(0, 0, 1, _headline(fig, title, subtitle)))
    return _save(fig, path)


# The control forecast's figures (report style: no title, the caption goes in the report)


def band_comparison(errors: pd.DataFrame, colours: list[str], path: Path) -> Path:
    """Grouped bars of the forecast error, one group per band and one bar per model, each labelled with its value.

    errors: (models, bands) mean absolute error in percentage points, models as the index.
    colours: one colour per model, in the order of the index.
    Returns `path`."""
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    width = 0.8 / len(errors)
    groups = np.arange(errors.shape[1])
    for index, (model, row) in enumerate(errors.iterrows()):
        offset = (index - (len(errors) - 1) / 2) * width
        bars = ax.bar(groups + offset, row.to_numpy(), width * 0.94, label=model, color=colours[index])
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    ax.set_xticks(groups, errors.columns)
    ax.set(xlabel="Forecast horizon after the cutoff", ylabel="Mean absolute error (pp)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(errors))  # above the axes
    fig.tight_layout()
    return _save(fig, path)


def forecast_timeline(stages: list[tuple[str, float, float, str]], path: Path) -> Path:
    """One horizontal bar showing which stage forecasts each span of time after the cutoff.

    stages: (label, start s, end s, colour) of every stage, in time order.
    Returns `path`."""
    fig, ax = plt.subplots(figsize=(6.4, 1.3))
    for label, start, end, colour in stages:
        ax.barh(0, end - start, left=start, height=0.6, color=colour, edgecolor="white", linewidth=2)
        ax.text((start + end) / 2, 0, label, ha="center", va="center", color=_text_colour(colour), fontsize=9)
    end = stages[-1][2]
    ax.set(xlim=(0, end), ylim=(-0.45, 0.45), yticks=[], xticks=np.arange(0, end + 1, 10))
    ax.set_xlabel("Time after the cutoff (s)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, path)
