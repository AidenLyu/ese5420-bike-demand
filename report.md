# Linear Regression or Nearest Neighbors for Rush-Hour Bike-Sharing Demand?

Jinge Xu, Shuo Lyu, and Yujie Hu · ESE 5420 · Revised November 28, 2026

**Validation is complete. The primary test result is pending.** With one fit on the training days, kNN underestimated working-day rush demand by 215.4 rentals per hour on average, compared with 166.3 for ordinary least squares (OLS). Their rush RMSEs differed by +39.8 [95% CI +30.3, +49.3]. After subtracting each model’s average rush error, OLS and kNN had almost identical errors, 129.7 and 128.3. Monthly updating narrowed the RMSE difference. Interaction OLS had the smallest rush error under both schedules.

The [paper](paper.pdf) gives the full methods, related work, references, and AI-use statement. The [LaTeX source](paper.tex) is in the repo root.

## Data and evaluation

We estimate hourly Capital Bikeshare rentals in Washington, D.C., conditional on observed weather and calendar information. Rush hours are 07:00–09:59 and 16:00–19:59 on non-holiday working days. The primary test comparison is rush RMSE(kNN) minus rush RMSE(OLS), in rentals per hour. A negative difference favors kNN.

| Partition | Inclusive dates | Whole days | Observed hours | Rush hours |
|---|---|---:|---:|---:|
| Training | 2011-01-01 to 2012-03-13 | 438 | 10,389 | 2,085 |
| Validation | 2012-03-14 to 2012-08-06 | 146 | 3,502 | 707 |
| Test | 2012-08-07 to 2012-12-31 | 147 | 3,488 | 690 |

There were no null fields or duplicate date/hour rows. The 165 hours without a row were left unfilled. We retained 22 zero-humidity and 2,180 zero-wind-speed observations. Comparable January 1–March 13 windows in training had mean hourly counts of 66.8 (2011) and 147.9 (2012), a 121% increase.

![Mean hourly rentals on working and non-working days in training](analysis/results/eda_hourly_profile.png)

## Model selection

Additive OLS uses hour, weekday, month, weather category, year, working day, holiday, temperature, humidity, and wind speed. Interaction OLS replaces the hour indicator with the hour × working-day cell. The cell-mean reference averages the fitted target within each cell. Calendar-only models omit the four weather variables. The target components `casual` and `registered` and the row ID are excluded. Encoders and continuous-feature scalers are fitted in each training window.

Each of four expanding windows (146, 219, 292, and 365 days) scores the next 73 days. For each model and feature set, we choose between raw counts and log(1 + count) using mean **all-hour CV RMSE on the count scale**. Log predictions are back-transformed with `expm1`. kNN jointly selects k from {1, 2, 3, 5, 10, 15, 30, 60, 100}. Neighbors tied at the cutoff share the remaining weight equally. At k = 1, all nearest rows are averaged. An exact match was available for only 432 of 3,502 validation rows in the calendar-only model.

All seven configurations selected raw counts. Full-feature kNN selected k = 3 (mean CV RMSE 98.8), and calendar-only kNN selected k = 1 (96.0). The four fitting windows only contain 2011, which limits their ability to evaluate a year effect learned on both years. With full features, log-OLS improved validation rush RMSE from 210.9 to 198.7 (rush bias +18.9), while all-hour RMSE increased from 139.2 to 161.1. The log interaction model overestimated rush demand by 173.3 rentals per hour on average.

![Validation and training-CV RMSE by neighborhood size and target](analysis/results/val_k_curve.png)

At k = 3, 73.4% of full-feature neighbor weight for rush observations came from the same hour and 19.4% from 2012. At k = 100 the same-hour share was 28.7% and rush RMSE was 329.4.

## Static validation

| Model | All RMSE | All MAE | All bias | Rush RMSE | Rush MAE | Rush bias | Bias² / rush MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hour × working-day mean | 169.9 | 126.0 | -120.6 | 264.9 | 240.1 | -232.1 | 76.8% |
| OLS with weather | 139.2 | 106.2 | -18.2 | 210.9 | 178.0 | -166.3 | 62.2% |
| kNN with weather (k = 3) | 152.9 | 110.3 | -83.2 | 250.8 | 220.6 | -215.4 | 73.8% |
| Interaction OLS with weather | 114.1 | 88.4 | -17.8 | 173.4 | 144.2 | -128.2 | 54.6% |
| Calendar OLS | 145.6 | 112.8 | -13.4 | 214.4 | 180.6 | -163.2 | 57.9% |
| Calendar kNN (k = 1) | 134.6 | 96.4 | -86.7 | 211.4 | 186.3 | -173.6 | 67.5% |
| Calendar interaction OLS | 121.7 | 95.5 | -13.2 | 178.7 | 148.2 | -125.0 | 49.0% |

Bias is mean prediction minus observation. Rush MSE equals squared rush bias plus the mean squared error about that bias. The centered errors for the cell mean, OLS, kNN, and interaction OLS were 127.6, 129.7, 128.3, and 116.8 rentals per hour. Growth is a plausible contributor to underestimation. The centered component includes variation in the peak profile, weather, and noise.

![Static validation RMSE with 95% block-bootstrap intervals](analysis/results/baseline.png)

| Paired RMSE difference | All hours [95% CI] | Rush hours [95% CI] |
|---|---:|---:|
| kNN − OLS | +13.7 [+7.8, +19.9] | +39.8 [+30.3, +49.3] |
| kNN − interaction OLS | +38.8 [+32.9, +45.2] | +77.3 [+67.6, +87.0] |
| Interaction OLS − OLS | −25.1 [−26.7, −23.3] | −37.5 [−39.5, −35.1] |
| Full kNN − calendar kNN | +18.3 [+5.2, +31.8] | +39.4 [+19.9, +60.4] |
| Full OLS − calendar OLS | −6.4 [−9.3, −4.0] | −3.4 [−9.8, +2.7] |

Intervals use 2,000 paired circular block-bootstrap replicates over days, seven-day blocks, and seed 0. Each replicate recomputes both pooled hourly RMSEs on identical sampled days. The weather comparison evaluates two separately tuned feature sets during static validation. It does not identify a causal effect of weather on rentals. The paper appendix gives the complete 1-, 3-, 7-, 14-, and 21-day check.

## Rolling-origin validation

We fixed target and k at the training-CV choices. The first fit used all data through March 13. Each later fit used all days before the new month, then predicted through the end of that validation segment. The same 707 rush hours are scored in both schedules, including partial months in March and August.

| Rush comparison | Static difference [95% CI] | Monthly-refit difference [95% CI] |
|---|---:|---:|
| kNN − OLS | +39.8 [+30.3, +49.3] | +22.9 [+8.9, +36.1] |
| kNN − interaction OLS | +77.3 [+67.6, +87.0] | +61.6 [+47.9, +74.6] |
| Interaction OLS − OLS | −37.5 [−39.5, −35.1] | −38.7 [−41.5, −35.4] |

![Monthly rush RMSE and signed bias under static and rolling fits](analysis/results/rolling_origin.png)

OLS and kNN both underestimated rush demand less after updating. The full-minus-calendar kNN rush difference also fell from +39.4 to +7.2 (218.6 versus 211.4 under monthly refits). The improvement from fitting different hourly profiles for working and non-working days persisted. Interaction OLS achieved a monthly-refit rush RMSE of 156.9.

## Earlier test scorings and pending final comparison

Both earlier runs used the same test dates and refitted on training plus validation. They selected k using validation and used the previous tie rule. The October run used the original k grid and one-day bootstrap blocks. The November run used the widened grid and seven-day blocks. Their rush intervals span zero. In the November archive, adding validation to the fitting period reduced the rush gap from +18.8 to +2.7. That historical comparison and the new monthly validation experiment use different evaluation periods.

| Test RMSE (all / rush) | 2026-10-16 | 2026-11-08 |
|---|---|---|
| Reference | 144.9 / 234.4 | 144.9 / 234.4 |
| OLS | 135.5 / 203.6 | 135.5 / 203.6 |
| kNN | 120.9 / 204.5 (k = 5) | 128.0 / 206.3 (k = 1) |
| OLS + hour × working day | 106.9 / 168.1 | 106.9 / 168.1 |
| kNN − OLS, all hours | −14.7 [−21.7, −6.9] | −7.6 [−17.5, +2.3] |
| kNN − OLS, rush hours | +0.9 [−12.6, +15.0] | +2.7 [−11.2, +17.3] |
| kNN − (OLS + hr × wd), rush hours | +36.4 [+21.4, +52.1] | +38.2 [+19.2, +55.8] |

**Final row (pending).** After protocol freeze, the primary models will be fitted on all 584 training-plus-validation days. The first table in `analysis/results/final/test.md` will supply the final all-hour and rush differences and their intervals for Table 3. The same test period has already been evaluated twice.

## Reproduction and data credit

The [validation output](analysis/results/val.md) contains all 46 CV candidates, individual-model intervals, bias decompositions, and monthly results. The [README](README.md) and the paper appendix give the four commands and freeze sequence. The two historical reports are [October 16](analysis/results/2026-10-16/test.md) and [November 8](analysis/results/2026-11-08/test.md).

H. Fanaee-T (2013). *Bike Sharing* [dataset]. UCI Machine Learning Repository, CC BY 4.0. [Dataset DOI](https://doi.org/10.24432/C5W894).
