"""Fixed-design recovery check using synthetic responses and historical training/validation inputs."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analysis"))
import bike


def mean_rentals(frame, peak):
    hour = frame.hr.to_numpy()
    return (180 + 35 * np.cos(2 * np.pi * (hour - 16) / 24)
            + 30 * frame.workingday.to_numpy() + 45 * frame.yr.to_numpy()
            + 80 * (frame.temp.to_numpy() - 0.5) - 30 * (frame.hum.to_numpy() - 0.5)
            + peak * bike.rush_mask(frame))


def run():
    # Only predictor columns enter this experiment. The final real-data test period is unused.
    columns = ["dteday", *bike.CATEGORICAL, *bike.BINARY, *bike.CONTINUOUS]
    features = pd.read_csv(bike.DATA, usecols=columns, parse_dates=["dteday"])
    features["hr_wd"] = features.hr + 24 * features.workingday
    train, validation, _ = bike.split_by_day(features)
    rush = validation.loc[bike.rush_mask(validation)]
    noise = np.column_stack([np.random.default_rng(seed).normal(0, 45, len(train))
                             for seed in range(100)])
    rows = []
    for peak in (0, 100):
        outcomes = mean_rentals(train, peak)[:, None] + noise
        truth = mean_rentals(rush, peak)[:, None]
        errors = {}
        for name, interact in [("Additive OLS", False), ("Interaction OLS", True)]:
            model = bike.make_pipeline(LinearRegression(), interact=interact)
            pred = model.fit(train, outcomes).predict(rush)
            errors[name] = np.sqrt(np.mean((pred - truth) ** 2, axis=0))
        model = bike.make_pipeline(bike.TieSplitKNN(3)).fit(train, outcomes)
        errors["kNN"] = np.sqrt(np.mean((model.predict(rush) - truth) ** 2, axis=0))
        for label, scores in errors.items():
            paired = scores - errors["Additive OLS"]
            rows.extend((peak, label, seed, value, difference)
                        for seed, (value, difference) in enumerate(zip(scores, paired)))
    return pd.DataFrame(rows, columns=["peak", "model", "seed", "rmse", "difference_from_ols"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("known_truth.csv"))
    path = parser.parse_args().output
    data = run()
    data.to_csv(path, index=False, float_format="%.6f")
    for key, group in data.groupby(["peak", "model"]):
        print(key, [(col, round(group[col].median(), 2),
                    group[col].quantile([.025, .975]).round(2).tolist())
                    for col in ["rmse", "difference_from_ols"]])
