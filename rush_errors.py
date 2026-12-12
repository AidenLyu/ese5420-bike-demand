"""Summarize signed and centered rush-hour errors under the archived model choices."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analysis"))
import bike


def block_metrics(errors, day, sampled_days, days):
    counts = np.bincount(day, minlength=days)[sampled_days].sum(axis=1)
    means = np.bincount(day, weights=errors, minlength=days)[sampled_days].sum(axis=1) / counts
    mse = np.bincount(day, weights=errors**2, minlength=days)[sampled_days].sum(axis=1) / counts
    return np.column_stack([means, np.sqrt(np.maximum(0, mse - means**2))])


def summarize():
    tr, va, te = bike.split_by_day(bike.load())
    rows, hourly = [], []
    for period, fit, frame in [("Validation", tr, va), ("Test", pd.concat([tr, va]), te)]:
        day, dates = pd.factorize(frame.dteday, sort=True)
        days = len(dates)
        mask = bike.rush_mask(frame)
        starts = np.random.default_rng(0).integers(days, size=(2000, (days + 6) // 7))
        draws = ((starts[:, :, None] + np.arange(7)) % days).reshape(2000, -1)[:, :days]
        samples = np.vstack([np.arange(days), draws])
        results = {}
        squared = {}
        for name, estimator, interaction in [("OLS", LinearRegression(), False),
                                             ("kNN", bike.TieSplitKNN(3), False),
                                             ("Interaction OLS", LinearRegression(), True)]:
            model = bike.make_pipeline(estimator, interact=interaction)
            residuals = model.fit(fit, fit.cnt).predict(frame) - frame.cnt.to_numpy()
            squared[name] = residuals ** 2
            results[name] = block_metrics(residuals[mask], day[mask], samples, days)
        if period == "Test":
            for (working, hour), indices in frame.groupby(["workingday", "hr"]).indices.items():
                ids = day[indices]
                counts = np.bincount(ids, minlength=days)[samples].sum(axis=1)
                rmse = {}
                for name in ["kNN", "OLS"]:
                    sse = np.bincount(ids, weights=squared[name][indices], minlength=days)
                    rmse[name] = np.sqrt(sse[samples].sum(axis=1) / counts)
                delta = rmse["kNN"] - rmse["OLS"]
                lo, hi = np.percentile(delta[1:], [2.5, 97.5])
                hourly.append((working, hour, len(indices), delta[0], lo, hi))
        results["kNN minus OLS"] = results["kNN"] - results["OLS"]
        for label, values in results.items():
            for index, metric in enumerate(["Mean signed error", "Centered RMSE"]):
                lo, hi = np.percentile(values[1:, index], [2.5, 97.5])
                rows.append((period, label, metric, values[0, index], lo, hi))
    return (pd.DataFrame(rows, columns=["period", "model", "metric", "estimate", "low", "high"]),
            pd.DataFrame(hourly, columns=["workingday", "hour", "n", "estimate", "low", "high"]))


def plot(table, dest):
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "font.family": "serif",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(5.55, 2.18), sharey=True)
    for ax, metric in zip(axes, ["Mean signed error", "Centered RMSE"]):
        for period, offset, color, marker in [("Validation", 0.12, "#1a587e", "o"),
                                             ("Test", -0.12, "#ad4b24", "s")]:
            which = (table.period == period) & (table.metric == metric)
            d = table.loc[which].set_index("model").loc[["Interaction OLS", "kNN", "OLS"]]
            ax.errorbar(d.estimate, np.arange(3) + offset,
                        xerr=[d.estimate-d.low, d.high-d.estimate], fmt=marker, color=color,
                        ms=4, lw=1.4, capsize=2, label=period)
        ax.set(title=metric, xlabel="Rentals per hour", ylim=(-.5, 2.55))
        ax.set_yticks(range(3), ["Interaction OLS", "kNN", "OLS"])
        ax.grid(axis="x", lw=.5, color=".86")
    axes[0].set_xlim(-255, 0)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2)
    fig.subplots_adjust(left=.205, right=.98, bottom=.23, top=.72, wspace=.27)
    fig.savefig(dest, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def plot_hours(table, dest):
    fig, axes = plt.subplots(1, 2, figsize=(5.55, 2.04), sharey=True)
    for ax, wd, title in zip(axes, [1, 0], ["Working days", "Non-working days"]):
        d = table[table.workingday == wd]
        if wd:
            for left, right in [(6.5, 9.5), (15.5, 19.5)]:
                ax.axvspan(left, right, color=".93", linewidth=0)
        ax.axhline(0, color=".35", linewidth=.75)
        ax.errorbar(d.hour, d.estimate, yerr=[d.estimate-d.low, d.high-d.estimate],
                    fmt="o", ms=2.6, lw=.85, capsize=1.5, color="#1a587e")
        ax.set(title=title, xlabel="Hour of day", xticks=range(0, 24, 3), xlim=(-1, 24))
    axes[0].set_ylabel("RMSE difference\n(rentals per hour)")
    fig.subplots_adjust(left=.17, right=.99, bottom=.24, top=.86, wspace=.15)
    fig.savefig(dest, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    dest = parser.parse_args().output
    dest.mkdir(parents=True, exist_ok=True)
    stats, hourly = summarize()
    stats.to_csv(dest / "rush_errors.csv", index=False, float_format="%.6f")
    plot(stats, dest / "rush_errors.pdf")
    hourly.to_csv(dest / "hourly_difference.csv", index=False, float_format="%.6f")
    plot_hours(hourly, dest / "hourly_difference.pdf")
