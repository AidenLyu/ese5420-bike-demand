"""Supplementary validation-only diagnostics for the paper (does not read test targets, changes no model choice).

1. Paired circular block bootstrap (7-day blocks, 2,000 resamples, seed 0; same procedure as run.py `boot`)
   for log-target minus raw-target validation RMSE, per main model (k for each target from training CV).
2. Number of validation rows whose calendar features exactly match at least one training row (calendar-only kNN).

Usage (from analysis/):  python supplementary/supp_val.py   -> results/supp_val.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import bike  # noqa: E402

Y = bike.TARGET


def boot(pa, pb, df, L=7, B=2000, seed=0):
    """Copy of run.py `boot`: RMSE(pa) - RMSE(pb), paired circular block bootstrap over days."""
    day, D, y = df.dteday.factorize(sort=True)[0], df.dteday.nunique(), df[Y].to_numpy()
    starts = np.random.default_rng(seed).integers(0, D, (B, -(-D // L)))
    idx = ((starts[:, :, None] + np.arange(L)) % D).reshape(B, -1)[:, :D]
    out = {}
    for sub, m in (("overall", slice(None)), ("rush", bike.rush_mask(df))):
        n = np.bincount(day[m], minlength=D)
        sse = [np.bincount(day[m], (p[m] - y[m]) ** 2, minlength=D) for p in (pa, pb)]
        diff = lambda i: np.sqrt(sse[0][i].sum(-1) / n[i].sum(-1)) - np.sqrt(sse[1][i].sum(-1) / n[i].sum(-1))
        lo, hi = np.percentile(diff(idx), [2.5, 97.5])
        out[sub] = f"{diff(np.arange(D)):+.1f} [{lo:+.1f}, {hi:+.1f}]"
    return out


def predict(model, target, k, fit, df):
    if model == "Baseline":
        return bike.baseline(fit, df, target)
    est = bike.TieSplitKNN(k) if model == "kNN" else LinearRegression()
    return bike.make_pipeline(est, False, model == "LR+hr×wd", target).fit(fit, fit[Y]).predict(df)


df = bike.load()
tr, va, _ = bike.split_by_day(df)  # test partition discarded
# k per target as selected by training CV in results/val.md (kNN full: raw k=3, log k=2)
cands = {"Baseline": (None, None), "LR": (None, None), "kNN": (3, 2), "LR+hr×wd": (None, None)}
rows = {}
for m, (k_raw, k_log) in cands.items():
    pr, pl = predict(m, "raw", k_raw, tr, va), predict(m, "log", k_log, tr, va)
    rows[m] = boot(pl, pr, va)
tab = pd.DataFrame(rows).T.rename_axis("log − raw, validation Δ RMSE [95% CI]")

cal = ["hr", "weekday", "mnth", "yr", "workingday", "holiday"]
seen = set(map(tuple, tr[cal].to_numpy()))
exact = sum(tuple(r) in seen for r in va[cal].to_numpy())

lines = ["# Supplementary validation diagnostics (validation only)", "",
         "| " + " | ".join([tab.index.name, "overall", "rush"]) + " |", "| --- | --- | --- |"]
lines += [f"| {i} | {r.overall} | {r.rush} |" for i, r in tab.iterrows()]
lines += ["", f"Validation rows with an exact calendar match in training: {exact} of {len(va)}."]
(ROOT / "results/supp_val.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
