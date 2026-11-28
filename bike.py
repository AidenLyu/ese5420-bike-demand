"""Shared data/model utilities for the ESE5420 bike-demand project. Run directly for a self-check."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).parent / "data/raw/hour.csv"
TARGET = "cnt"
CATEGORICAL = ["hr", "weekday", "mnth", "weathersit"]
BINARY = ["yr", "workingday", "holiday"]
CONTINUOUS = ["temp", "hum", "windspeed"]
WEATHER = ["weathersit", "temp", "hum", "windspeed"]
K_GRID = [1, 2, 3, 5, 10, 15, 30, 60, 100]  # widened 2026-11-08 per instructor feedback (test was first scored with [5, 15, 30, 60])
RUSH_HOURS = [7, 8, 9, 16, 17, 18, 19]  # 07:00-09:59 and 16:00-19:59
TARGETS = ("raw", "log")  # model cnt directly, or log(1 + cnt) and back-transform with expm1 (added 2026-11-28, draft feedback)


def load():
    df = pd.read_csv(DATA, parse_dates=["dteday"])
    return df.assign(hr_wd=df.hr + 24 * df.workingday)  # hr x workingday cell, for the LR interaction extension


def split_by_day(df, frac=(0.6, 0.2)):
    """Chronological split on whole days -> (train, val, test)."""
    days = np.sort(df.dteday.unique())
    a, b = int(len(days) * frac[0]), int(len(days) * sum(frac))
    return (df[df.dteday.isin(days[:a])], df[df.dteday.isin(days[a:b])], df[df.dteday.isin(days[b:])])


def features(calendar_only=False, interact=False):
    """(one-hot, binary, standardized) columns; interact swaps hr for the hr x workingday cell."""
    drop = set(WEATHER) if calendar_only else set()
    cat = ["hr_wd" if c == "hr" and interact else c for c in CATEGORICAL if c not in drop]
    return cat, BINARY, [c for c in CONTINUOUS if c not in drop]


class TieSplitKNN(RegressorMixin, BaseEstimator):
    """Uniform kNN regression (Euclidean) with a deterministic, order-free tie rule.

    sklearn's KNeighborsRegressor keeps an arbitrary subset of the training rows tied at the k-th distance, and
    which subset depends on the library version and BLAS, so reruns can disagree (the draft rerun moved calendar-only
    kNN from 185.2 to 189.0). Here every training row strictly closer than the k-th distance gets weight 1 and all
    rows tied at the k-th distance share the remaining weight equally, so the weights always sum to k and the
    prediction does not depend on row order. Distances within `tol` of each other count as tied.
    Without ties this equals KNeighborsRegressor(k) exactly.
    """

    def __init__(self, n_neighbors=5, tol=1e-8, chunk=1024):
        self.n_neighbors, self.tol, self.chunk = n_neighbors, tol, chunk

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=np.float64)
        self.y_ = np.asarray(y, dtype=np.float64)
        self.sq_ = np.einsum("ij,ij->i", self.X_, self.X_)
        return self

    def _weights(self, Xq):
        """Yield (row slice, weight matrix of shape (rows, n_train), share of rows with a tie at the cutoff)."""
        Xq, k = np.asarray(Xq, dtype=np.float64), self.n_neighbors
        for a in range(0, len(Xq), self.chunk):
            q = Xq[a:a + self.chunk]
            d = np.maximum(np.einsum("ij,ij->i", q, q)[:, None] + self.sq_[None, :] - 2 * q @ self.X_.T, 0)
            dk = np.partition(d, k - 1, axis=1)[:, k - 1:k]
            tol = self.tol * (1 + dk)
            closer, tied = d < dk - tol, np.abs(d - dk) <= tol
            n_closer, n_tied = closer.sum(1, keepdims=True), tied.sum(1, keepdims=True)
            w = closer + tied * ((k - n_closer) / n_tied)
            yield slice(a, a + len(q)), w, n_tied[:, 0] > (k - n_closer[:, 0])

    def neighbor_mean(self, Xq, values):
        """Neighbor-weighted mean of `values` (one entry per training row, 1-D or 2-D) for each query row."""
        values = np.asarray(values, dtype=np.float64)
        out = np.empty((len(Xq),) + values.shape[1:])
        for rows, w, _ in self._weights(Xq):
            out[rows] = w @ values / self.n_neighbors
        return out

    def tie_share(self, Xq):
        """Share of query rows where more training rows tie at the k-th distance than there are slots left."""
        return np.concatenate([t for _, _, t in self._weights(Xq)]).mean()

    def predict(self, X):
        return self.neighbor_mean(X, self.y_)


def make_pipeline(model, calendar_only=False, interact=False, target="raw"):
    cat, binary, cont = features(calendar_only, interact)
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),  # dense -> exact lstsq for LR
        ("bin", "passthrough", binary),
        ("num", StandardScaler(), cont),
    ])
    if target == "log":  # fit on log(1 + cnt), predict expm1(.) (no retransformation/smearing correction)
        model = TransformedTargetRegressor(model, func=np.log1p, inverse_func=np.expm1, check_inverse=False)
    return Pipeline([("pre", pre), ("model", model)])


def fitted_model(pipe):
    """The fitted estimator inside a pipeline, unwrapping the log-target wrapper."""
    m = pipe[-1]
    return m.regressor_ if isinstance(m, TransformedTargetRegressor) else m


def baseline(train, df, target="raw"):
    """Train mean per (hr, workingday) of cnt, or of log(1 + cnt) back-transformed; falls back to the overall train mean."""
    y = train[TARGET] if target == "raw" else np.log1p(train[TARGET])
    means = y.groupby([train.hr, train.workingday]).mean().rename("pred")
    pred = df.join(means, on=["hr", "workingday"])["pred"].fillna(y.mean()).to_numpy()
    return pred if target == "raw" else np.expm1(pred)


def monthly_origins(df):
    """Rolling-origin segments: one per calendar month present in df -> list of (first day, last day)."""
    g = df.groupby(df.dteday.dt.to_period("M")).dteday
    return list(zip(g.min(), g.max()))


def rush_mask(df):
    return ((df.workingday == 1) & df.hr.isin(RUSH_HOURS)).to_numpy()


def evaluate(y, pred, df):
    """RMSE, MAE and bias (mean of pred - y), overall and on weekday rush hours, plus the split
    MSE = bias^2 + rest, where rest = variance of the errors around their mean (shape, not level)."""
    e, out = np.asarray(pred) - np.asarray(y), {}
    for prefix, m in [("", slice(None)), ("rush_", rush_mask(df))]:
        mse, bias = np.mean(e[m] ** 2), np.mean(e[m])
        out |= {prefix + "rmse": np.sqrt(mse), prefix + "mae": np.mean(np.abs(e[m])), prefix + "bias": bias,
                prefix + "bias2": bias ** 2, prefix + "rest": mse - bias ** 2, prefix + "bias2 %": 100 * bias ** 2 / mse}
    return out


if __name__ == "__main__":
    df = load()
    assert len(df) == 17379 and not df.isna().any().any() and not df.duplicated(["dteday", "hr"]).any()
    assert (df.casual + df.registered == df.cnt).all()
    d = df.dteday.dt  # calendar columns agree with the date; workingday = Mon-Fri and not a holiday
    assert ((d.dayofweek + 1) % 7 == df.weekday).all() and (d.year - 2011 == df.yr).all() and (d.month == df.mnth).all()
    assert (df.workingday == (df.weekday.between(1, 5) & (df.holiday == 0))).all()
    used = {c for flag in (False, True) for cols in features(interact=flag) for c in cols}
    assert not used & {"instant", "casual", "registered", TARGET}
    tr, va, te = split_by_day(df)
    assert tr.dteday.max() < va.dteday.min() and va.dteday.max() < te.dteday.min()
    assert len(tr) + len(va) + len(te) == len(df)
    n = [s.dteday.nunique() for s in (tr, va, te)]
    assert abs(n[0] / sum(n) - 0.6) < 0.01, n
    assert rush_mask(va).sum() > 0
    from sklearn.linear_model import LinearRegression  # scaler statistics come from the fitting data only
    assert np.allclose(make_pipeline(LinearRegression()).fit(tr, tr[TARGET])["pre"].named_transformers_["num"].mean_, tr[CONTINUOUS].mean())
    from sklearn.neighbors import KNeighborsRegressor  # tie rule: equals sklearn without ties, ignores row order
    Xs = np.random.default_rng(0).normal(size=(300, 4)); ys = Xs @ [1, 2, 3, 4]
    assert np.allclose(TieSplitKNN(5).fit(Xs[:200], ys[:200]).predict(Xs[200:]), KNeighborsRegressor(5).fit(Xs[:200], ys[:200]).predict(Xs[200:]))
    Xt, yt = np.round(Xs[:, :1]), ys  # heavy ties
    perm = np.random.default_rng(1).permutation(200)
    a, b = TieSplitKNN(7).fit(Xt[:200], yt[:200]), TieSplitKNN(7).fit(Xt[:200][perm], yt[:200][perm])
    assert np.allclose(a.predict(Xt[200:]), b.predict(Xt[200:])) and a.tie_share(Xt[200:]) > 0.5
    assert np.allclose(np.expm1(np.log1p(tr[TARGET])), tr[TARGET])
    print("days train/val/test:", n, "| ranges:", [f"{s.dteday.min():%Y-%m-%d}..{s.dteday.max():%Y-%m-%d}" for s in (tr, va, te)])
    print("baseline val:", {k: round(float(v), 1) for k, v in evaluate(va[TARGET], baseline(tr, va), va).items()})
