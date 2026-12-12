"""All experiments behind the paper. Outputs go to results/ (validation) and results/final/ (the one test run).

    python run.py          validation stage: data checks, EDA, CV selection (k and target), validation tables,
                           bias decomposition, rolling-origin refits, block-length check, kNN diagnostics
    python run.py freeze   validation stage, then write protocol.json (selected setup + file hashes). Commit it.
    python run.py test     refuses unless protocol.json matches the code, data, package versions and CV selection
                           and no final run was ever started (results/final/RUN_STARTED, created exclusively before
                           the first test prediction); then refits on train+val, scores the test set once,
                           writes results/final/. If it fails after starting, it cannot be rerun: report the failure.
    python run.py test --allow-version-mismatch   same, but package-version differences are recorded, not fatal

Every choice (target transform, k) is made by time-ordered CV inside the training days. Nothing reads test
targets before the `test` branch at the bottom. All randomness is the bootstrap seed (0); kNN ties are split
deterministically (bike.TieSplitKNN), so reruns agree.
"""
import datetime
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.linear_model import LinearRegression

import bike

ARGS = sys.argv[1:]
STAGE = ARGS[0] if ARGS else "val"
ALLOW_VERSION_MISMATCH = "--allow-version-mismatch" in ARGS[1:]
if STAGE not in ("val", "freeze", "test") or [a for a in ARGS[1:] if a != "--allow-version-mismatch"]:
    raise SystemExit(__doc__)
ROOT = Path(__file__).parent
OUT, FINAL, PROTOCOL = ROOT / "results", ROOT / "results/final", ROOT / "protocol.json"
HASHED = ["bike.py", "run.py", "data/raw/hour.csv"]
Y = bike.TARGET
L_MAIN, B_BOOT, SEED, BLOCKS = 7, 2000, 0, (1, 3, 7, 14, 21)
INK, GRAY, MUTED, HAIR, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"  # white: figures sit on white PDF pages
COLOR = {"Baseline": MUTED, "LR": "#2a78d6", "kNN": "#eb6834", "LR+hr×wd": "#1baf7a"}  # one color per model, every figure
KEYS = [("Baseline", "—")] + [(m, fs) for fs in ("full", "calendar") for m in ("LR", "kNN", "LR+hr×wd")]
MAIN = [("Baseline", "—"), ("LR", "full"), ("kNN", "full"), ("LR+hr×wd", "full")]
COMPS = {  # paired Δ RMSE, first minus second; the first line is the paper's main answer (Equation 1)
    "kNN − LR (main answer)": (("kNN", "full"), ("LR", "full")),
    "kNN − LR+hr×wd": (("kNN", "full"), ("LR+hr×wd", "full")),
    "LR+hr×wd − LR (interaction)": (("LR+hr×wd", "full"), ("LR", "full")),
    "LR − Baseline": (("LR", "full"), ("Baseline", "—")),
    "kNN − Baseline": (("kNN", "full"), ("Baseline", "—")),
    "LR full − LR calendar (value of weather)": (("LR", "full"), ("LR", "calendar")),
    "kNN full − kNN calendar (value of weather)": (("kNN", "full"), ("kNN", "calendar")),
}
BLOCK_COMPS = list(COMPS)[:3]
ARCHIVED = pd.DataFrame(  # earlier, superseded test scorings (k picked on validation, sklearn tie handling); see results/2026-*/test.md
    {"k": [5, 1], "target": ["raw", "raw"], "block (days)": [1, 7],
     "kNN − LR, all hours": ["-14.7 [-21.7, -6.9]", "-7.6 [-17.5, +2.3]"],
     "kNN − LR, rush": ["+0.9 [-12.6, +15.0]", "+2.7 [-11.2, +17.3]"]},
    index=pd.Index(["2026-10-16 (results/2026-10-16/)", "2026-11-08 (results/2026-11-08/)"], name="run"))
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 9,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": HAIR, "grid.linewidth": 0.8,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelcolor": GRAY,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": MUTED, "ytick.labelcolor": MUTED,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "legend.frameon": False, "legend.labelcolor": GRAY, "pdf.fonttype": 42,
})


# ---------------- models ----------------
def make(key, cfg):
    """Unfitted pipeline for (model, features) with config {"target", "k"}; None for the cell-mean reference."""
    m, fs = key
    if m == "Baseline":
        return None
    est = bike.TieSplitKNN(cfg["k"]) if m == "kNN" else LinearRegression()
    return bike.make_pipeline(est, fs == "calendar", m == "LR+hr×wd", cfg["target"])


def fit_predict(key, cfg, fit, df):
    if key[0] == "Baseline":
        return bike.baseline(fit, df, cfg["target"])
    return make(key, cfg).fit(fit, fit[Y]).predict(df)


def predict_all(fit, df, sel):
    return {key: fit_predict(key, sel[key], fit, df) for key in KEYS}


def rolling(df_all, ev, sel, keys=KEYS):
    """Rolling origin: for each calendar month of `ev`, refit on every earlier day of df_all, predict that month."""
    preds = {key: np.empty(len(ev)) for key in keys}
    for a, b in bike.monthly_origins(ev):
        fit, m = df_all[df_all.dteday < a], ((ev.dteday >= a) & (ev.dteday <= b)).to_numpy()
        for key in keys:
            preds[key][m] = fit_predict(key, sel[key], fit, ev[m])
    return preds


def score(preds, df):
    return pd.DataFrame({key: bike.evaluate(df[Y], p, df) for key, p in preds.items()}).T


def name(key, sel):
    (m, fs), c = key, sel[key]
    s = f"kNN k={c['k']}" if m == "kNN" else m
    return s + ("" if fs == "—" else f" ({fs})") + (", log" if c["target"] == "log" else "")


PAPER = {"Baseline": "Cell mean", "LR": "OLS", "LR+hr×wd": "Interaction OLS", "kNN": "kNN"}  # model names used in the paper


def fig_name(key, sel):
    """Figure label in the paper's terms (tables keep the short code names)."""
    (m, fs), c = key, sel[key]
    s = PAPER[m] + (f" (k={c['k']})" if m == "kNN" else "")
    return s + (", calendar-only" if fs == "calendar" else "") + (", log target" if c["target"] == "log" else "")


def named(t, sel):
    return t.set_axis(pd.Index([name(key, sel) for key in t.index], name="model"))


def md(t, fmt="{:.1f}"):
    t = t.reset_index()
    rows = [[fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r] for r in t.itertuples(index=False)]
    return "\n".join("| " + " | ".join(r) + " |" for r in [list(map(str, t.columns)), ["---"] * t.shape[1], *rows])


METRICS = ["rmse", "mae", "bias", "rush_rmse", "rush_mae", "rush_bias"]
DECOMP = {"rush_rmse": "rush RMSE", "rush_bias": "rush bias", "rush_bias2": "bias²", "rush_rest": "rest (error variance)",
          "rush_bias2 %": "bias² share of rush MSE (%)", "rush_rest_rmse": "√rest"}


def decomp(t):
    """Rush MSE = squared bias (level) + rest (variance of the errors: shape, weather, noise)."""
    return t.assign(rush_rest_rmse=np.sqrt(t.rush_rest.astype(float)))[list(DECOMP)].rename(columns=DECOMP)


def boot(pa, pb, df, L=L_MAIN, B=B_BOOT, seed=SEED):
    """RMSE(pa) - RMSE(pb) as (estimate, 2.5%, 97.5%): paired circular block bootstrap over days in date order.
    Blocks of L whole days keep within-day and day-to-day correlation; L=7 (one weekly cycle) was fixed before
    looking, other L are the block-length check. L=1 is the plain day bootstrap used on 2026-10-16.
    Pass pb = observed values to get the interval of RMSE(pa) itself."""
    day, D, y = df.dteday.factorize(sort=True)[0], df.dteday.nunique(), df[Y].to_numpy()
    starts = np.random.default_rng(seed).integers(0, D, (B, -(-D // L)))
    idx = ((starts[:, :, None] + np.arange(L)) % D).reshape(B, -1)[:, :D]
    out = {}
    for sub, m in (("overall", slice(None)), ("rush", bike.rush_mask(df))):
        n = np.bincount(day[m], minlength=D)
        sse = [np.bincount(day[m], (p[m] - y[m]) ** 2, minlength=D) for p in (pa, pb)]
        diff = lambda i: np.sqrt(sse[0][i].sum(-1) / n[i].sum(-1)) - np.sqrt(sse[1][i].sum(-1) / n[i].sum(-1))
        lo, hi = np.percentile(diff(idx), [2.5, 97.5])
        out[sub] = (diff(np.arange(D)), lo, hi)
    return out


def ci_str(t):
    return f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"


def ci_table(pred, df, comps=COMPS):
    return pd.DataFrame({c: boot(pred[a], pred[b], df) for c, (a, b) in comps.items()}).T.map(ci_str)


def block_table(pred, df):
    return pd.DataFrame({(c, L): boot(pred[COMPS[c][0]], pred[COMPS[c][1]], df, L) for c in BLOCK_COMPS
                         for L in BLOCKS}).T.map(ci_str).rename_axis(["comparison", "block (days)"])


def knn_parts(fit, sel_fs, calendar_only=False):
    cfg = dict(sel_fs)
    pipe = bike.make_pipeline(bike.TieSplitKNN(cfg["k"]), calendar_only, False, cfg["target"]).fit(fit, fit[Y])
    return pipe, bike.fitted_model(pipe)


def neighbor_mix(fit, df, cfg, calendar_only=False):
    """What the k nearest training rows of each df row look like (% of all neighbor weight; ties split evenly)."""
    pipe, knn = knn_parts(fit, cfg, calendar_only)
    hr_onehot = (fit.hr.to_numpy()[:, None] == np.arange(24)).astype(float)
    share = knn.neighbor_mean(pipe[:-1].transform(df), np.column_stack([hr_onehot, fit.workingday, fit.yr]))
    same_hr = share[np.arange(len(df)), df.hr.to_numpy()]
    return {"same hour %": 100 * same_hr.mean(), "working day %": 100 * share[:, 24].mean(), "from 2012 %": 100 * share[:, 25].mean(),
            "rows with a tie at the k-th distance %": 100 * knn.tie_share(pipe[:-1].transform(df))}


def shade_rush(ax):
    for a, b in ((7, 9), (16, 19)):
        ax.axvspan(a - 0.5, b + 0.5, color=HAIR, alpha=0.6, lw=0, zorder=0)
        ax.text((a + b) / 2, 0.98, "rush", transform=ax.get_xaxis_transform(), ha="center", va="top", color=MUTED, fontsize=8)


def save(fig, file, out=OUT):
    fig.savefig(out / file)
    plt.close(fig)


def file_hash(rel):
    """sha256 with CRLF normalized to LF, so a Windows checkout hashes like the committed file."""
    return hashlib.sha256((ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def versions():
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__}


def jsonable(sel):
    return {f"{m} ({fs})": {"target": c["target"], "k": c["k"]} for (m, fs), c in sel.items()}


def preflight():
    """Read-only guards for `freeze` and `test`, run before anything in results/ is rewritten."""
    if STAGE == "freeze" and PROTOCOL.exists():
        raise SystemExit("protocol.json already exists: the protocol is frozen. Delete it only if you mean to unfreeze.")
    if STAGE != "test":
        return None, {}
    if not PROTOCOL.exists():
        raise SystemExit("Run `python run.py freeze` and commit protocol.json first.")
    if (FINAL / "RUN_STARTED").exists() or (FINAL / "test.md").exists():
        raise SystemExit("results/final/ already holds a started test run. Do not delete it to rerun; report that run (or its failure) instead.")
    proto = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    changed = [f for f in HASHED if proto["sha256 (LF-normalized)"][f] != file_hash(f)]
    if changed:
        raise SystemExit(f"Changed since the freeze: {changed}. The frozen protocol no longer describes this code.")
    diff = {p: (v, versions().get(p)) for p, v in proto["versions"].items() if versions().get(p) != v}
    if diff and not ALLOW_VERSION_MISMATCH:
        raise SystemExit(f"Package versions differ from the freeze (frozen, now): {diff}. Install requirements-lock.txt, "
                         "or rerun with --allow-version-mismatch to record the difference in the output.")
    return proto, diff


protocol, version_diff = preflight()  # before the validation stage overwrites results/
OUT.mkdir(exist_ok=True)
df = bike.load()
tr, va, te = bike.split_by_day(df)
pre_test = pd.concat([tr, va])
splits = {"train": tr, "val": va, "test": te}

# ---------------- validation stage: nothing below the `test` branch reads test targets ----------------
checks = pd.DataFrame({n: {
    "first day": f"{s.dteday.min():%Y-%m-%d}", "last day": f"{s.dteday.max():%Y-%m-%d}", "days": s.dteday.nunique(),
    "rows": len(s), "missing hours": 24 * s.dteday.nunique() - len(s), "holidays": s.groupby("dteday").holiday.first().sum(),
    "rush rows": bike.rush_mask(s).sum(), "rain/snow rows (weathersit≥3)": (s.weathersit >= 3).sum(),
    "days with missing hours": (s.groupby("dteday").size() < 24).sum(), "heavy rain/snow rows (weathersit=4)": (s.weathersit == 4).sum(),
    "hum = 0 rows": (s.hum == 0).sum(), "windspeed = 0 rows": (s.windspeed == 0).sum(),
} for n, s in splits.items()})  # row counts only: no test targets
per_day = df.groupby("dteday").size()
gaps = pd.MultiIndex.from_product([per_day.index, range(24)]).difference(pd.MultiIndex.from_frame(df[["dteday", "hr"]]))
gap_note = (f"Missing hours by hour of day (top 6): {pd.Series(gaps.get_level_values(1)).value_counts().head(6).to_dict()}. "
            f"Fewest recorded hours: {({f'{d:%Y-%m-%d}': n for d, n in per_day.nsmallest(4).items()})}. "
            f"hum = 0 on: {[f'{d:%Y-%m-%d}' for d in df.loc[df.hum == 0, 'dteday'].unique()]}. "
            "Nothing is dropped or imputed; metrics use the recorded hours.")
growth = tr[tr.dteday.dt.strftime("%m%d") <= "0313"].groupby("yr")[Y].mean()  # same calendar window, both years in train

prof = tr.groupby(["workingday", "hr"])[Y].describe()
fig, ax = plt.subplots(figsize=(7, 3))
for wd, color, label in ((1, INK, "Working days"), (0, MUTED, "Non-working days")):
    p = prof.loc[wd]
    ax.fill_between(p.index, p["25%"], p["75%"], color=color, alpha=0.1, lw=0)
    ax.plot(p.index, p["mean"], color=color, label=f"{label}: mean, IQR band")
shade_rush(ax)
ax.set(xticks=range(0, 24, 3), xlabel="Hour of day", ylabel="Rentals per hour", title="Training period: hourly rentals")
ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.2))
save(fig, "eda_hourly_profile.png")

# Selection: time-ordered 4-fold CV inside the training days (forward chaining: each fold fits on every earlier
# training day and scores the next 73). For every model the target (raw cnt or log(1 + cnt)) and, for kNN, k are
# chosen jointly by the lowest mean all-hour CV RMSE on the original scale. Validation and test are not read here.
days = np.sort(tr.dteday.unique())
H = 73
cv = []
for o in range(len(days) - 4 * H, len(days), H):
    f, s = tr[tr.dteday < days[o]], tr[tr.dteday.isin(days[o:o + H])]
    fold = f"{s.dteday.min():%Y-%m-%d} to {s.dteday.max():%Y-%m-%d}"
    for key in KEYS:
        for target in bike.TARGETS:
            for k in (bike.K_GRID if key[0] == "kNN" else [None]):
                p = fit_predict(key, {"target": target, "k": k}, f, s)
                cv.append({"fold": fold, "model": key[0], "features": key[1], "target": target, "k": k, **bike.evaluate(s[Y], p, s)})
cv = pd.DataFrame(cv)
cv["k"] = cv.k.astype("Int64")
cand = ["model", "features", "target", "k"]
cv_mean = cv.groupby(cand, sort=False, dropna=False)[["rmse", "rush_rmse"]].mean().reset_index()
sel = {}
for key in KEYS:  # first minimum in grid order (raw before log, small k before large k)
    g = cv_mean[(cv_mean.model == key[0]) & (cv_mean.features == key[1])]
    r = g.loc[g.rmse.idxmin()]
    sel[key] = {"target": r.target, "k": None if pd.isna(r.k) else int(r.k)}
best_per_target = {(key, t): {"target": t, "k": None if pd.isna(r.k) else int(r.k)}
                   for key in KEYS for t in bike.TARGETS
                   for g in [cv_mean[(cv_mean.model == key[0]) & (cv_mean.features == key[1]) & (cv_mean.target == t)]]
                   for r in [g.loc[g.rmse.idxmin()]]}
lab = cand[:3] + ["k "]
cv["k "] = ["—" if pd.isna(k) else str(int(k)) for k in cv.k]  # explicit: NaN labels would drop the non-kNN rows
cv_tab = cv.pivot_table(index=lab, columns="fold", values="rmse", sort=False)
cv_tab["mean"] = cv_tab.mean(axis=1)
cv_tab["mean rush RMSE"] = cv.pivot_table(index=lab, values="rush_rmse", sort=False).rush_rmse
cv_tab["selected"] = ["◀" if sel[(m, fs)] == {"target": t, "k": None if k == "—" else int(k)} else ""
                      for m, fs, t, k in cv_tab.index]

# Tie rule check: the kNN predictions do not depend on the order of the training rows.
perm = tr.sample(frac=1, random_state=0)
for key in (("kNN", "full"), ("kNN", "calendar")):
    a, b = fit_predict(key, sel[key], tr, va), fit_predict(key, sel[key], perm, va)
    if not np.allclose(a, b, rtol=0, atol=1e-9):
        raise RuntimeError(f"kNN predictions depend on training row order: {key}")

val_pred = predict_all(tr, va, sel)
val_tab = score(val_pred, va)
yv = va[Y].to_numpy()
rmse_ci = {key: boot(val_pred[key], yv, va) for key in MAIN}
val_ci = pd.concat([pd.DataFrame({f"RMSE, {name(key, sel)}": rmse_ci[key] for key in MAIN}).T.map(ci_str),
                    ci_table(val_pred, va)])
val_blocks = block_table(val_pred, va)

target_rows = {}  # diagnostic: every model under both targets (best k per target from CV); not used to choose
for key in KEYS:
    for t in bike.TARGETS:
        c = best_per_target[(key, t)]
        r = bike.evaluate(va[Y], fit_predict(key, c, tr, va), va)
        cvm = cv_mean[(cv_mean.model == key[0]) & (cv_mean.features == key[1]) & (cv_mean.target == t)
                      & ((cv_mean.k == c["k"]) if c["k"] else cv_mean.k.isna())].rmse.item()
        target_rows[(f"{key[0]} ({key[1]})", t, c["k"] or "—")] = {"mean CV RMSE": cvm, **{m: r[m] for m in METRICS},
                                                                   "rush bias² %": r["rush_bias2 %"],
                                                                   "selected": "◀" if sel[key] == c else ""}
target_tab = pd.DataFrame(target_rows).T.rename_axis(["model", "target", "k"])

# Rolling origin on the validation months: refit on all earlier days before each month (frozen target and k).
val_roll = rolling(df[df.dteday <= va.dteday.max()], va, sel)
roll_tab = score(val_roll, va)
roll_ci = ci_table(val_roll, va, {c: COMPS[c] for c in BLOCK_COMPS})
static_vs_roll = pd.DataFrame({
    "static fit (train only)": ci_table(val_pred, va, {c: COMPS[c] for c in BLOCK_COMPS}).rush,
    "rolling origin (monthly refit)": roll_ci.rush}).rename_axis("Δ validation rush RMSE [95% CI]")
rush_v = bike.rush_mask(va)


def by_month(preds, ev, keys=MAIN):
    rows = {}
    for a, b in bike.monthly_origins(ev):
        m = ((ev.dteday >= a) & (ev.dteday <= b)).to_numpy() & bike.rush_mask(ev)
        rows[f"{a:%Y-%m-%d} to {b:%m-%d}"] = {"rush rows": m.sum(), **{
            f"{name(key, sel)}: {lab}": f(preds[key][m] - ev[Y].to_numpy()[m]) for key in keys
            for lab, f in (("RMSE", lambda e: np.sqrt(np.mean(e ** 2))), ("bias", np.mean))}}
    return pd.DataFrame(rows).T.astype({"rush rows": int}).rename_axis("month (rush hours)")


roll_month = by_month(val_roll, va)
static_month = by_month(val_pred, va)


def rolling_figure(static, roll, ev, title, out):
    mo = [f"{a:%b}" for a, _ in bike.monthly_origins(ev)]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3), sharex=True)
    for ax, col, lab in zip(axes, ("RMSE", "bias"), ("Rush RMSE", "Rush bias (pred − observed)")):
        for key in MAIN[1:]:
            c = f"{name(key, sel)}: {col}"
            ax.plot(mo, static[c], "o--", color=COLOR[key[0]], alpha=0.45, lw=1.2, ms=4)
            ax.plot(mo, roll[c], "o-", color=COLOR[key[0]], lw=1.6, ms=4, label=fig_name(key, sel))
        ax.set(title=lab, ylabel="Rentals per hour")
        if col == "bias":
            ax.axhline(0, color=AXIS, lw=1)
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [matplotlib.lines.Line2D([], [], color=GRAY, lw=1.6, marker="o", ms=4),
                matplotlib.lines.Line2D([], [], color=GRAY, lw=1.2, ls="--", marker="o", ms=4, alpha=0.45)]
    labels += ["Monthly refits", "One fit before the period"]
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.08), fontsize=8)  # caption carries the rest
    fig.savefig(out / "rolling_origin.pdf", metadata={"CreationDate": None, "ModDate": None})  # vector copy for the paper
    save(fig, "rolling_origin.png", out)


rolling_figure(static_month, roll_month, va, "Validation months, 2012", OUT)

rows = []
for fs in ("full", "calendar"):
    for k in bike.K_GRID:
        c = {"target": sel[("kNN", fs)]["target"], "k": k}
        pipe = make(("kNN", fs), c).fit(tr, tr[Y])
        rows += [{"features": fs, "k": k, "split": n, **bike.evaluate(s[Y], pipe.predict(s), s)} for n, s in (("train", tr), ("val", va))]
sweep = pd.DataFrame(rows)
rush_va = va[rush_v]
diag = pd.DataFrame({k: neighbor_mix(tr, rush_va, {"target": sel[("kNN", "full")]["target"], "k": k}) for k in bike.K_GRID}).T.rename_axis("k")

cvk = cv_mean[(cv_mean.model == "kNN") & (cv_mean.features == "full")]
kf = sel[("kNN", "full")]
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), sharex=True, sharey=True)
for ax, col, title in zip(axes, ("rmse", "rush_rmse"), ("All hours", "Weekday rush hours")):
    for t, ls in (("raw", "-"), ("log", ":")):
        s = cvk[cvk.target == t]
        ax.plot(s.k.astype(int), s[col], "o" + ls, color=COLOR["kNN"], ms=4, mec=SURFACE, mew=1, label=f"kNN, training CV, {t} target")
    s = sweep[(sweep.features == "full") & (sweep.split == "val")]
    ax.plot(s.k, s[col], "s-", color=COLOR["kNN"], alpha=0.35, ms=4, label=f"kNN, validation ({kf['target']} target)")
    sk = cvk[(cvk.target == kf["target"]) & (cvk.k == kf["k"])]
    ax.plot(kf["k"], sk[col].item(), "o", ms=10, mfc="none", mec=INK, mew=1.2, label=f"Selected: k={kf['k']}, {kf['target']} target (lowest mean CV RMSE)")
    ax.axhline(val_tab.loc[("LR", "full"), col], color=COLOR["LR"], lw=1.2, label="OLS, validation")
    ax.axhline(val_tab.loc[("Baseline", "—"), col], color=COLOR["Baseline"], lw=1.2, label="Cell mean, validation")
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xticks(bike.K_GRID, [str(k) for k in bike.K_GRID])
    ax.set(title=title, xlabel="k (neighbors, log scale)")
axes[0].set_ylabel("RMSE (rentals per hour)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.2))
fig.savefig(OUT / "val_k_curve.pdf", metadata={"CreationDate": None, "ModDate": None})  # byte-identical reruns
save(fig, "val_k_curve.png")

LABEL = {("Baseline", "—"): "Hour × working-day\nmean (reference)", ("LR", "full"): "Linear regression\n(OLS, baseline)",
         ("kNN", "full"): f"kNN, k={kf['k']}\n(chosen by CV)", ("LR+hr×wd", "full"): "OLS + hour ×\nworking day"}
fig, ax = plt.subplots(figsize=(7.5, 3.6))
x, w = np.arange(len(MAIN)), 0.36
for j, (sub, alpha) in enumerate((("overall", 0.45), ("rush", 1))):
    est, lo, hi = np.array([rmse_ci[key][sub] for key in MAIN]).T
    xs = x + (j - 0.5) * (w + 0.03)
    ax.bar(xs, est, w, color=[COLOR[key[0]] for key in MAIN], alpha=alpha, zorder=2)
    ax.errorbar(xs, est, [est - lo, hi - est], fmt="none", ecolor=INK, elinewidth=1.1, capsize=3, zorder=3)
    for xi, e, h in zip(xs, est, hi):
        ax.annotate(f"{e:.0f}", (xi, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", color=GRAY, fontsize=8)
ax.legend(handles=[matplotlib.patches.Patch(color=MUTED, alpha=a, label=l) for a, l in ((0.45, "All hours"), (1, "Weekday rush hours"))],
          loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
ax.set_xticks(x, [LABEL[key] for key in MAIN])
ax.set(ylabel="Validation RMSE (rentals per hour)", title="Validation RMSE, 95% intervals", ylim=(0, 320))
ax.grid(axis="x", visible=False)
fig.text(0, -0.1, "Whiskers: paired circular block bootstrap over validation days (7-day blocks, 2,000 resamples). Fit on 2011-01-01 to 2012-03-13;\n"
         "validation 2012-03-14 to 2012-08-06; target and kNN k by time-ordered 4-fold CV inside train. Data: UCI Bike Sharing (Fanaee-T, 2013), CC BY 4.0.",
         color=MUTED, fontsize=7.5)
save(fig, "baseline.png")

wide = sweep.pivot_table(index=["features", "k"], columns="split", values=["rmse", "rush_rmse", "bias", "rush_bias"])
wide.columns = [f"{s} {m}" for m, s in wide.columns]
wide = wide[["train rmse", "val rmse", "train rush_rmse", "val rush_rmse", "val bias", "val rush_bias"]]
val_md = "\n\n".join([
    "# Validation stage (target and k chosen by time-ordered CV inside train; models fit on train, scored on val)",
    "## Data checks", md(checks), gap_note,
    f"Training data, Jan 1–Mar 13 window: mean cnt 2011 = {growth[0]:.1f}, 2012 = {growth[1]:.1f} ({growth[1] / growth[0] - 1:+.0%}).",
    "## Selection: time-ordered 4-fold CV inside the training days (each fold fits on all earlier training days, scores the next 73)",
    f"Candidates: target ∈ {list(bike.TARGETS)} (log = fit on log(1 + cnt), predict expm1, no smearing correction) for every model, "
    f"and k ∈ {bike.K_GRID} for kNN. Rule: lowest mean all-hour CV RMSE on the original scale. kNN ties at the k-th distance "
    "share the remaining weight equally (bike.TieSplitKNN), so predictions do not depend on row order or library version.",
    "### All-hour RMSE per fold", md(cv_tab),
    "### Selected", md(pd.DataFrame(jsonable(sel)).T.fillna("—").rename_axis("model (features)")),
    "## Validation comparison (fit on all training days)", md(named(val_tab[METRICS], sel)),
    "## Rush MSE split into squared bias and the rest (validation, fit on train)",
    "rush MSE = bias² + rest, rest = variance of the errors around their mean. bias² is the part a level shift would remove.",
    md(named(decomp(val_tab), sel)),
    "## Raw vs log target for every model (validation diagnostic; the choice above was made by CV only)", md(target_tab),
    "## Validation 95% intervals (paired circular block bootstrap over validation days, 7-day blocks, 2,000 resamples)",
    md(val_ci.rename_axis("validation RMSE or Δ RMSE (< 0: first is better)")),
    "## Block-length check, validation (same bootstrap, other block lengths; 1 = plain day bootstrap)", md(val_blocks),
    "## Rolling origin on the validation months (refit before each month on all earlier days; target and k fixed)",
    md(named(roll_tab[METRICS], sel)), md(named(decomp(roll_tab), sel)),
    "### Rush RMSE difference, one fit on train vs monthly refits", md(static_vs_roll),
    "### By month, rolling origin", md(roll_month), "### By month, one fit on train", md(static_month),
    "## kNN over the grid (selected target), fit on train, scored on train and val (for reference; not used to pick k)", md(wide),
    "## Neighbors of val rush-hour points, full-feature kNN (% of neighbor weight)", md(diag),
])
(OUT / "val.md").write_text(val_md + "\n", encoding="utf-8")
print(val_md)

summary = {"selected": jsonable(sel), "validation": {name(k, sel): {m: round(float(v), 2) for m, v in val_tab.loc[[k], METRICS].iloc[0].items()} for k in MAIN},
           "validation rush kNN − LR": val_ci.loc["kNN − LR (main answer)", "rush"]}

if STAGE == "val":
    print("\nValidation stage done. Next: `python run.py freeze`, commit protocol.json, then `python run.py test` (once).")
    sys.exit()

if STAGE == "freeze":
    if PROTOCOL.exists():
        raise SystemExit("protocol.json already exists: the protocol is frozen. Delete it only if you mean to unfreeze.")
    protocol = {
        "frozen": f"{datetime.date.today():%Y-%m-%d}",
        "estimand": "test rush RMSE(kNN, full) − RMSE(LR, full); rush = workingday == 1 and hr in 7–9, 16–19",
        "split": "chronological by whole day, 60/20/20 (438/146/147 days)",
        "selection": "time-ordered 4-fold CV inside train (expanding window, 73-day folds); per model the target in "
                     f"{list(bike.TARGETS)} and kNN k in {bike.K_GRID}, by lowest mean all-hour CV RMSE on the cnt scale",
        "knn": "uniform weights, Euclidean distance on one-hot + binary + standardized features; ties at the k-th distance share the remaining weight equally",
        "final fit": "train + validation (584 days), test scored once; plus rolling origin (refit before each test month on all earlier days)",
        "bootstrap": {"type": "paired circular block bootstrap over days", "block days": L_MAIN, "check blocks": list(BLOCKS),
                      "resamples": B_BOOT, "seed": SEED, "interval": "percentile 2.5–97.5"},
        "selected": jsonable(sel),
        "validation summary": summary,
        "sha256 (LF-normalized)": {f: file_hash(f) for f in HASHED},
        "versions": versions(),
    }
    PROTOCOL.write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {PROTOCOL.name}. Commit and push it (with the code) before running `python run.py test`.")
    sys.exit()

# ---------------- test stage: frozen setup, refit on train+val, test scored once ----------------
# Guards use explicit exceptions (assert is skipped under `python -O`); protocol, hashes, versions and an existing
# run were checked read-only in preflight() before the validation stage. All run before any test target is read.
if protocol["selected"] != jsonable(sel):
    raise SystemExit("CV selection differs from protocol.json.")
FINAL.mkdir(parents=True, exist_ok=True)
started = FINAL / "RUN_STARTED"
try:  # exclusive create: a second or concurrent run fails here, even if the first one crashed later
    with open(started, "x", encoding="utf-8") as fh:
        json.dump({"started": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", "protocol frozen": protocol["frozen"],
                   "versions": versions(), "version differences (frozen, now)": version_diff}, fh, indent=2)
except FileExistsError:
    raise SystemExit(f"{started.relative_to(ROOT)} exists: the final test run was already started. "
                     "Do not delete it to rerun; report the earlier run (or its failure) instead.") from None

pred = predict_all(pre_test, te, sel)
test_tab = score(pred, te)
rush = bike.rush_mask(te)
train_only = predict_all(tr, te, sel)
test_roll = rolling(df, te, sel)  # each test month: refit on every earlier day (train, val and earlier test months)
roll_test_tab = score(test_roll, te)

sens = pd.concat({"train-only fit": score(train_only, te), "train+val refit": test_tab, "rolling origin": roll_test_tab}, axis=1)
sens = sens.loc[MAIN, [(f, m) for m in ("rmse", "rush_rmse", "rush_bias") for f in ("train-only fit", "train+val refit", "rolling origin")]]
sens.columns = [f"{m}, {f}" for f, m in sens.columns]

ci = ci_table(pred, te).rename_axis("Δ test RMSE (< 0: first is better)")
yt = te[Y].to_numpy()
test_rmse_ci = pd.DataFrame({f"{name(key, sel)}, {f}": boot(p[key], yt, te)  # each model's own RMSE, like Table 2
                             for f, p in (("train+val refit", pred), ("rolling origin", test_roll)) for key in KEYS}
                            ).T.map(ci_str).rename_axis("test RMSE [95% CI]")
blocks = block_table(pred, te)
main_by_fit = pd.DataFrame({f: ci_table(p, te, {c: COMPS[c] for c in BLOCK_COMPS}).rush for f, p in
                            (("train-only fit", train_only), ("train+val refit (primary)", pred), ("rolling origin", test_roll))}
                           ).rename_axis("Δ test rush RMSE [95% CI]")
history = pd.concat([ARCHIVED, pd.DataFrame(
    {"k": [sel[("kNN", "full")]["k"]], "target": [f"kNN {sel[('kNN', 'full')]['target']}, LR {sel[('LR', 'full')]['target']}"],
     "block (days)": [L_MAIN], "kNN − LR, all hours": [ci.loc["kNN − LR (main answer)", "overall"]],
     "kNN − LR, rush": [ci.loc["kNN − LR (main answer)", "rush"]]},
    index=[f"final, frozen protocol ({protocol['frozen']})"])])

err = {key: pd.Series(p - te[Y].to_numpy(), index=te.index) for key, p in pred.items()}
by_hour = {key: err[key].pow(2).groupby([te.workingday, te.hr]).mean().pow(0.5) for key in MAIN}
month_bias = pd.DataFrame({name(key, sel): err[key].groupby(te.mnth).mean() for key in MAIN})
weather_keys = [("LR", "full"), ("LR", "calendar"), ("kNN", "full"), ("kNN", "calendar")]
weather = pd.DataFrame({name(key, sel): err[key].pow(2).groupby(te.weathersit).mean().pow(0.5) for key in weather_keys})
weather["rows"] = te.weathersit.value_counts()
test_roll_month, test_static_month = by_month(test_roll, te), by_month(pred, te)
rolling_figure(test_static_month, test_roll_month, te, "Test months, 2012 (dashed: one refit on train+val)", FINAL)

d = te.assign(lr=pred[("LR", "full")], knn=pred[("kNN", "full")], base=pred[("Baseline", "—")])
for c in ("lr", "knn", "base"):
    d[f"se_{c}"] = (d[c] - d[Y]) ** 2
g = d.groupby("dteday")
tdays = pd.DataFrame({
    "weekday": g.dteday.first().dt.day_name().str[:3], "workingday": g.workingday.first(), "holiday": g.holiday.first(),
    "worst weathersit": g.weathersit.max(), "hours": g.size(), "observed total": g[Y].sum(),
    "LR total": g.lr.sum().round().astype(int), "kNN total": g.knn.sum().round().astype(int),
    "LR RMSE": g.se_lr.mean() ** 0.5, "kNN RMSE": g.se_knn.mean() ** 0.5, "Baseline RMSE": g.se_base.mean() ** 0.5,
})
tdays.index = tdays.index.strftime("%Y-%m-%d")
top = {m: tdays.nlargest(6, f"{m} RMSE").rename_axis("date") for m in ("LR", "kNN")}
mix = pd.DataFrame({(stage, fs): neighbor_mix(f, s, sel[("kNN", fs)], fs == "calendar")
                    for stage, f, s in (("val, fit on train", tr, va), ("test, fit on train+val", pre_test, te))
                    for fs in ("full", "calendar")}).T.rename_axis(["scored on", "kNN features"])

daily = df.groupby("dteday")[Y].sum()
fig, ax = plt.subplots(figsize=(8.5, 2.8))
for n, s, alpha in (("train", tr, 0), ("validation", va, 0.35), ("test", te, 0.8)):
    a, b = s.dteday.min(), s.dteday.max() + pd.Timedelta(days=1)
    ax.axvspan(a, b, color=HAIR, alpha=alpha, lw=0, zorder=0)
    ax.text(a + (b - a) / 2, 0.98, n, transform=ax.get_xaxis_transform(), ha="center", va="top", color=GRAY)
ax.plot(daily.index, daily, color=MUTED, lw=0.8, label="Daily total")
ax.plot(daily.index, daily.rolling(28, center=True).mean(), color=INK, label="28-day centered mean")
ax.set(ylabel="Rentals per day", title="Daily rentals, 2011–2012, with the chronological split")
ax.legend(loc="upper left", bbox_to_anchor=(0, 0.9))
save(fig, "daily_series.png", FINAL)

start = te.dteday[te.dteday.dt.dayofweek == 0].min()  # first full Mon–Sun week of the test period (pre-specified)
wk = (te.dteday >= start) & (te.dteday < start + pd.Timedelta(days=7))
t = te.dteday[wk] + pd.to_timedelta(te.hr[wk], unit="h")
fig, ax = plt.subplots(figsize=(8.5, 3))
ax.plot(t, te[Y][wk], color=INK, label="Observed")
for key in MAIN[:3]:
    ax.plot(t, pred[key][wk.to_numpy()], color=COLOR[key[0]], lw=1.4, label=fig_name(key, sel))
ax.xaxis.set_major_locator(mdates.DayLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %b %d"))
ax.set(ylabel="Rentals per hour", title=f"First full test week ({start:%b %d}–{start + pd.Timedelta(days=6):%b %d, %Y}): observed vs predicted")
ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.1))
save(fig, "test_week.png", FINAL)

fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.2), sharex=True, sharey=True)
lim = (min(-50, min(p.min() for p in pred.values())), max(te[Y].max(), max(p.max() for p in pred.values())) + 20)
for ax, key in zip(axes, MAIN[:3]):
    ax.plot(lim, lim, color=AXIS, lw=1, zorder=1)
    ax.scatter(te[Y][~rush], pred[key][~rush], s=4, color=AXIS, alpha=0.35, lw=0, label="Other hours")
    ax.scatter(te[Y][rush], pred[key][rush], s=6, color=GRAY if key[0] == "Baseline" else COLOR[key[0]], alpha=0.5, lw=0,
               label="Weekday rush hours")
    r = test_tab.loc[key]
    ax.set(xlim=lim, ylim=lim, xlabel="Observed rentals per hour", title=f"{fig_name(key, sel)}\nRMSE {r.rmse:.0f} · rush RMSE {r.rush_rmse:.0f}")
    ax.legend(loc="upper left", markerscale=2, handletextpad=0.2)
axes[0].set_ylabel("Predicted rentals per hour")
save(fig, "test_obs_vs_pred.png", FINAL)

fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), sharey=True)
for ax, wd, title in zip(axes, (1, 0), ("Working days", "Non-working days")):
    for key in MAIN:
        s = by_hour[key].loc[wd]
        ax.plot(s.index, s.values, color=COLOR[key[0]], lw=1.6, label=fig_name(key, sel))
    if wd:
        shade_rush(ax)
    ax.set(title=f"Test RMSE by hour: {title.lower()}", xlabel="Hour of day", xticks=range(0, 24, 3))
axes[0].set_ylabel("RMSE (rentals per hour)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
save(fig, "test_rmse_by_hour.png", FINAL)

try:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or "unknown"
except OSError:
    commit = "unknown"
test_md = "\n\n".join([
    "# Final test stage (frozen protocol: protocol.json; refit on train+val; test scored once)",
    f"Run {datetime.datetime.now():%Y-%m-%d %H:%M}, git commit {commit}, protocol frozen {protocol['frozen']}. "
    f"Package versions: {'same as at the freeze' if not version_diff else f'differ from the freeze (frozen, now): {version_diff}'}. "
    "Earlier test scorings are archived in results/2026-10-16/ and results/2026-11-08/ (k picked on validation, "
    "sklearn tie handling, raw target only); this run is therefore not an untouched holdout.",
    f"Test mean cnt: all hours {te[Y].mean():.1f}, weekday rush {te[Y][rush].mean():.1f}. "
    f"LR (full) predicts < 0 for {(pred[('LR', 'full')] < 0).mean():.1%} of test hours. "
    f"Max prediction: LR {pred[('LR', 'full')].max():.0f}, kNN {pred[('kNN', 'full')].max():.0f}; max observed {te[Y].max()}.",
    "## Main answer beside the archived runs (kNN − LR, Δ test RMSE [95% CI])", md(history.rename_axis("run")),
    "## Test comparison (refit on train+val)", md(named(test_tab[METRICS], sel)),
    "## Rush MSE split into squared bias and the rest (refit on train+val)", md(named(decomp(test_tab), sel)),
    "## Test RMSE of each model with 95% intervals (same bootstrap; refit on train+val and rolling origin)", md(test_rmse_ci),
    "## Paired circular block bootstrap over test days (7-day blocks, 2,000 resamples), Δ RMSE [95% CI]", md(ci),
    "## Block-length check (same bootstrap, other block lengths; 1 = plain day bootstrap)", md(blocks),
    "## Rolling origin on the test months (refit before each month on all earlier days)",
    md(named(roll_test_tab[METRICS], sel)), md(named(decomp(roll_test_tab), sel)),
    "### Rush RMSE difference by fitting scheme", md(main_by_fit),
    "### By month, rolling origin", md(test_roll_month), "### By month, one refit on train+val", md(test_static_month),
    "## Sensitivity: test RMSE by fitting scheme", md(named(sens, sel)),
    "## Test RMSE by hour (table view of test_rmse_by_hour.png)", md(pd.DataFrame({name(key, sel): by_hour[key] for key in MAIN})),
    "## Test RMSE by weather category (1 clear, 2 mist, 3 light rain/snow)", md(weather),
    "## Mean signed error (pred − observed) by test month", md(month_bias),
    "## Test days with the largest LR error (daily RMSE)", md(top["LR"]),
    "## Test days with the largest kNN error (daily RMSE)", md(top["kNN"]),
    "## Post-hoc: neighbors of every scored hour, selected kNN (% of neighbor weight)", md(mix),
])
(FINAL / "test.md").write_text(test_md + "\n", encoding="utf-8")
print("\n" + test_md)
