"""Ordinary least squares with dummy variables, cluster-robust standard errors and leave-one-group-out validation.

The estimates, standard errors and p-values follow statsmodels' OLS: conventional p-values from Student's t with
n - rank degrees of freedom; cluster-robust covariance with the small-sample factor G/(G-1)·(n-1)/(n-rank) and normal
p-values. Categorical columns enter as dummies of all levels but the first in sorted order, as in a formula C(column).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class OLSResult:
    params: pd.Series
    bse: pd.Series
    tvalues: pd.Series
    pvalues: pd.Series
    rsquared: float
    rsquared_adj: float
    nobs: int
    fitted: np.ndarray
    resid: np.ndarray

    def table(self) -> pd.DataFrame:
        """Coefficient, standard error, t and p of every term."""
        return pd.DataFrame({"coef": self.params, "se": self.bse, "t": self.tvalues, "p": self.pvalues})


def design(df: pd.DataFrame, numeric: list[str] = (), categorical: list[str] = ()) -> pd.DataFrame:
    """Intercept, `numeric` columns and dummies of `categorical` columns (reference: the first sorted level)."""
    X = pd.DataFrame({"intercept": 1.0}, index=df.index)
    for column in numeric:
        X[column] = df[column].astype(float)
    for column in categorical:
        for level in sorted(df[column].dropna().unique())[1:]:
            X[f"{column}[{level}]"] = (df[column] == level).astype(float)
    return X


def ols(
    df: pd.DataFrame,
    y: str,
    numeric: list[str] = (),
    categorical: list[str] = (),
    cluster: str | pd.Series | None = None,
) -> OLSResult:
    """OLS of `y` on the design of `numeric` and `categorical`; with `cluster` (a column name or
    the cluster of every row) the standard errors are robust to correlation inside clusters."""
    X = design(df, numeric, categorical)
    Xn, yn = X.to_numpy(), df[y].to_numpy(float)
    pinv = np.linalg.pinv(Xn)
    beta = pinv @ yn
    fitted = Xn @ beta
    resid = yn - fitted
    n, rank = len(yn), np.linalg.matrix_rank(Xn)
    bread = pinv @ pinv.T  # (X'X)^-1

    if cluster is None:
        cov = bread * (resid @ resid) / (n - rank)
        p = 2 * stats.t.sf(np.abs(beta / np.sqrt(np.diag(cov))), n - rank)
    else:
        groups = pd.Series(df[cluster] if isinstance(cluster, str) else cluster, index=df.index)
        scores = pd.DataFrame(Xn * resid[:, None]).groupby(groups.to_numpy()).sum().to_numpy()
        g = len(scores)  # clusters
        cov = bread @ (scores.T @ scores) @ bread * g / (g - 1) * (n - 1) / (n - rank)
        p = 2 * stats.norm.sf(np.abs(beta / np.sqrt(np.diag(cov))))

    se = np.sqrt(np.diag(cov))
    r2 = 1 - (resid @ resid) / ((yn - yn.mean()) @ (yn - yn.mean()))
    return OLSResult(
        params=pd.Series(beta, X.columns),
        bse=pd.Series(se, X.columns),
        tvalues=pd.Series(beta / se, X.columns),
        pvalues=pd.Series(p, X.columns),
        rsquared=r2,
        rsquared_adj=1 - (1 - r2) * (n - 1) / (n - rank),
        nobs=n,
        fitted=fitted,
        resid=resid,
    )


def leave_one_group_out(
    df: pd.DataFrame,
    y: str,
    numeric: list[str] = (),
    categorical: list[str] = (),
    group: str = "match",
) -> pd.DataFrame:
    """Fit on all groups but one and predict the one left out, for every group: its size, mean
    absolute error and root mean squared error."""
    X, yn = design(df, numeric, categorical).to_numpy(), df[y].to_numpy(float)
    rows = []
    for held_out in sorted(df[group].unique()):
        test = (df[group] == held_out).to_numpy()
        beta = np.linalg.lstsq(X[~test], yn[~test], rcond=None)[0]
        error = yn[test] - X[test] @ beta
        rows.append(
            {group: held_out, "n": int(test.sum()), "mae": np.abs(error).mean(), "rmse": np.sqrt((error**2).mean())}
        )
    return pd.DataFrame(rows)


def line(x: pd.Series, y: pd.Series) -> dict[str, float]:
    """Simple regression of y on x: slope, intercept, Pearson r with its p-value, R² and n."""
    r, p = stats.pearsonr(x, y)
    slope, intercept = np.polyfit(x, y, 1)
    return {"slope": slope, "intercept": intercept, "r": r, "p": p, "r2": r**2, "n": len(x)}
