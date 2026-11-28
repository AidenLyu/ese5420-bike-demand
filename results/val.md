# Validation stage (target and k chosen by time-ordered CV inside train; models fit on train, scored on val)

## Data checks

| index | train | val | test |
| --- | --- | --- | --- |
| first day | 2011-01-01 | 2012-03-14 | 2012-08-07 |
| last day | 2012-03-13 | 2012-08-06 | 2012-12-31 |
| days | 438 | 146 | 147 |
| rows | 10389 | 3502 | 3488 |
| missing hours | 123 | 2 | 40 |
| holidays | 13 | 3 | 5 |
| rush rows | 2085 | 707 | 690 |
| rain/snow rows (weathersit≥3) | 934 | 250 | 238 |
| days with missing hours | 68 | 2 | 6 |
| heavy rain/snow rows (weathersit=4) | 3 | 0 | 0 |
| hum = 0 rows | 22 | 0 | 0 |
| windspeed = 0 rows | 1263 | 375 | 542 |

Missing hours by hour of day (top 6): {3: 34, 4: 34, 2: 16, 5: 14, 1: 7, 6: 6}. Fewest recorded hours: {'2012-10-29': 1, '2011-01-27': 8, '2012-10-30': 11, '2011-01-18': 12}. hum = 0 on: ['2011-03-10']. Nothing is dropped or imputed; metrics use the recorded hours.

Training data, Jan 1–Mar 13 window: mean cnt 2011 = 66.8, 2012 = 147.9 (+121%).

## Selection: time-ordered 4-fold CV inside the training days (each fold fits on all earlier training days, scores the next 73)

Candidates: target ∈ ['raw', 'log'] (log = fit on log(1 + cnt), predict expm1, no smearing correction) for every model, and k ∈ [1, 2, 3, 5, 10, 15, 30, 60, 100] for kNN. Rule: lowest mean all-hour CV RMSE on the original scale. kNN ties at the k-th distance share the remaining weight equally (bike.TieSplitKNN), so predictions do not depend on row order or library version.

### All-hour RMSE per fold

| model | features | target | k  | 2011-05-27 to 2011-08-07 | 2011-08-08 to 2011-10-19 | 2011-10-20 to 2011-12-31 | 2012-01-01 to 2012-03-13 | mean | mean rush RMSE | selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | — | raw | — | 118.3 | 87.5 | 65.1 | 65.1 | 84.0 | 129.0 | ◀ |
| Baseline | — | log | — | 136.1 | 105.3 | 63.1 | 70.7 | 93.8 | 145.3 |  |
| LR | full | raw | — | 97.6 | 93.4 | 75.9 | 109.1 | 94.0 | 138.5 | ◀ |
| LR | full | log | — | 99.6 | 101.6 | 80.0 | 131.1 | 103.1 | 168.3 |  |
| LR | calendar | raw | — | 128.6 | 98.3 | 83.2 | 120.1 | 107.5 | 160.4 | ◀ |
| LR | calendar | log | — | 147.7 | 110.1 | 83.3 | 140.3 | 120.3 | 197.9 |  |
| kNN | full | raw | 1 | 127.8 | 89.3 | 87.0 | 118.6 | 105.7 | 149.9 |  |
| kNN | full | raw | 2 | 119.3 | 89.3 | 76.8 | 114.9 | 100.1 | 142.0 |  |
| kNN | full | raw | 3 | 118.0 | 89.0 | 73.9 | 114.1 | 98.8 | 140.8 | ◀ |
| kNN | full | raw | 5 | 120.5 | 91.6 | 73.1 | 113.3 | 99.7 | 143.8 |  |
| kNN | full | raw | 10 | 123.3 | 97.3 | 77.8 | 115.5 | 103.5 | 156.4 |  |
| kNN | full | raw | 15 | 123.0 | 101.5 | 81.7 | 116.3 | 105.6 | 163.7 |  |
| kNN | full | raw | 30 | 123.0 | 109.1 | 85.5 | 118.5 | 109.0 | 173.8 |  |
| kNN | full | raw | 60 | 125.0 | 115.4 | 90.6 | 120.0 | 112.7 | 183.6 |  |
| kNN | full | raw | 100 | 127.5 | 118.9 | 93.6 | 120.4 | 115.1 | 188.3 |  |
| kNN | full | log | 1 | 127.8 | 89.2 | 87.0 | 118.7 | 105.7 | 149.9 |  |
| kNN | full | log | 2 | 111.4 | 93.1 | 82.3 | 119.3 | 101.5 | 153.4 |  |
| kNN | full | log | 3 | 108.5 | 96.5 | 82.2 | 122.3 | 102.4 | 160.3 |  |
| kNN | full | log | 5 | 109.3 | 105.1 | 85.7 | 125.5 | 106.4 | 172.7 |  |
| kNN | full | log | 10 | 111.5 | 118.5 | 96.9 | 132.7 | 114.9 | 196.4 |  |
| kNN | full | log | 15 | 112.0 | 126.9 | 104.1 | 135.9 | 119.7 | 208.8 |  |
| kNN | full | log | 30 | 114.6 | 137.1 | 110.9 | 140.5 | 125.8 | 222.5 |  |
| kNN | full | log | 60 | 119.2 | 143.0 | 116.9 | 143.2 | 130.6 | 233.9 |  |
| kNN | full | log | 100 | 122.8 | 146.7 | 120.3 | 144.4 | 133.6 | 239.5 |  |
| kNN | calendar | raw | 1 | 116.7 | 82.0 | 65.5 | 119.7 | 96.0 | 148.8 | ◀ |
| kNN | calendar | raw | 2 | 116.7 | 83.3 | 65.5 | 119.7 | 96.3 | 150.9 |  |
| kNN | calendar | raw | 3 | 116.6 | 85.7 | 65.5 | 119.7 | 96.9 | 152.4 |  |
| kNN | calendar | raw | 5 | 116.8 | 88.4 | 65.8 | 118.3 | 97.3 | 154.3 |  |
| kNN | calendar | raw | 10 | 117.4 | 91.2 | 67.4 | 116.0 | 98.0 | 156.8 |  |
| kNN | calendar | raw | 15 | 117.9 | 92.3 | 68.3 | 115.6 | 98.5 | 157.8 |  |
| kNN | calendar | raw | 30 | 131.3 | 93.8 | 69.5 | 115.5 | 102.5 | 166.9 |  |
| kNN | calendar | raw | 60 | 147.5 | 110.3 | 73.0 | 115.3 | 111.5 | 182.6 |  |
| kNN | calendar | raw | 100 | 154.2 | 125.3 | 83.2 | 115.3 | 119.5 | 195.3 |  |
| kNN | calendar | log | 1 | 132.8 | 94.6 | 61.7 | 122.9 | 103.0 | 159.3 |  |
| kNN | calendar | log | 2 | 132.8 | 101.9 | 61.8 | 123.3 | 104.9 | 165.2 |  |
| kNN | calendar | log | 3 | 133.0 | 106.4 | 62.5 | 123.4 | 106.3 | 168.7 |  |
| kNN | calendar | log | 5 | 133.9 | 110.7 | 64.8 | 129.3 | 109.7 | 176.9 |  |
| kNN | calendar | log | 10 | 135.4 | 114.3 | 68.4 | 141.6 | 114.9 | 187.7 |  |
| kNN | calendar | log | 15 | 136.1 | 115.5 | 69.7 | 145.1 | 116.6 | 190.9 |  |
| kNN | calendar | log | 30 | 163.1 | 117.5 | 71.1 | 148.4 | 125.0 | 208.7 |  |
| kNN | calendar | log | 60 | 183.4 | 145.3 | 85.2 | 149.7 | 140.9 | 239.6 |  |
| kNN | calendar | log | 100 | 189.5 | 162.2 | 100.4 | 150.2 | 150.6 | 257.9 |  |
| LR+hr×wd | full | raw | — | 78.5 | 74.3 | 56.9 | 91.6 | 75.3 | 112.3 | ◀ |
| LR+hr×wd | full | log | — | 77.4 | 78.3 | 55.6 | 116.9 | 82.1 | 131.0 |  |
| LR+hr×wd | calendar | raw | — | 114.8 | 80.5 | 65.7 | 104.4 | 91.4 | 136.4 | ◀ |
| LR+hr×wd | calendar | log | — | 130.9 | 90.2 | 61.9 | 128.1 | 102.8 | 162.6 |  |

### Selected

| model (features) | target | k |
| --- | --- | --- |
| Baseline (—) | raw | — |
| LR (full) | raw | — |
| kNN (full) | raw | 3 |
| LR+hr×wd (full) | raw | — |
| LR (calendar) | raw | — |
| kNN (calendar) | raw | 1 |
| LR+hr×wd (calendar) | raw | — |

## Validation comparison (fit on all training days)

| model | rmse | mae | bias | rush_rmse | rush_mae | rush_bias |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 169.9 | 126.0 | -120.6 | 264.9 | 240.1 | -232.1 |
| LR (full) | 139.2 | 106.2 | -18.2 | 210.9 | 178.0 | -166.3 |
| kNN k=3 (full) | 152.9 | 110.3 | -83.2 | 250.8 | 220.6 | -215.4 |
| LR+hr×wd (full) | 114.1 | 88.4 | -17.8 | 173.4 | 144.2 | -128.2 |
| LR (calendar) | 145.6 | 112.8 | -13.4 | 214.4 | 180.6 | -163.2 |
| kNN k=1 (calendar) | 134.6 | 96.4 | -86.7 | 211.4 | 186.3 | -173.6 |
| LR+hr×wd (calendar) | 121.7 | 95.5 | -13.2 | 178.7 | 148.2 | -125.0 |

## Rush MSE split into squared bias and the rest (validation, fit on train)

rush MSE = bias² + rest, rest = variance of the errors around their mean. bias² is the part a level shift would remove.

| model | rush RMSE | rush bias | bias² | rest (error variance) | bias² share of rush MSE (%) | √rest |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 264.9 | -232.1 | 53882.9 | 16273.5 | 76.8 | 127.6 |
| LR (full) | 210.9 | -166.3 | 27669.6 | 16822.3 | 62.2 | 129.7 |
| kNN k=3 (full) | 250.8 | -215.4 | 46417.8 | 16460.1 | 73.8 | 128.3 |
| LR+hr×wd (full) | 173.4 | -128.2 | 16426.1 | 13652.5 | 54.6 | 116.8 |
| LR (calendar) | 214.4 | -163.2 | 26620.4 | 19338.2 | 57.9 | 139.1 |
| kNN k=1 (calendar) | 211.4 | -173.6 | 30150.9 | 14523.3 | 67.5 | 120.5 |
| LR+hr×wd (calendar) | 178.7 | -125.0 | 15634.5 | 16284.5 | 49.0 | 127.6 |

## Raw vs log target for every model (validation diagnostic; the choice above was made by CV only)

| model | target | k | mean CV RMSE | rmse | mae | bias | rush_rmse | rush_mae | rush_bias | rush bias² % | selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (—) | raw | — | 84.0 | 169.9 | 126.0 | -120.6 | 264.9 | 240.1 | -232.1 | 76.8 | ◀ |
| Baseline (—) | log | — | 93.8 | 188.9 | 141.7 | -138.0 | 292.4 | 266.4 | -260.6 | 79.4 |  |
| LR (full) | raw | — | 94.0 | 139.2 | 106.2 | -18.2 | 210.9 | 178.0 | -166.3 | 62.2 | ◀ |
| LR (full) | log | — | 103.1 | 161.1 | 108.5 | 48.7 | 198.7 | 155.9 | 18.9 | 0.9 |  |
| kNN (full) | raw | 3 | 98.8 | 152.9 | 110.3 | -83.2 | 250.8 | 220.6 | -215.4 | 73.8 | ◀ |
| kNN (full) | log | 2 | 101.5 | 155.7 | 108.4 | -92.6 | 257.9 | 220.6 | -215.4 | 69.8 |  |
| LR+hr×wd (full) | raw | — | 75.3 | 114.1 | 88.4 | -17.8 | 173.4 | 144.2 | -128.2 | 54.6 | ◀ |
| LR+hr×wd (full) | log | — | 82.1 | 162.4 | 99.1 | 73.9 | 276.6 | 209.3 | 173.3 | 39.3 |  |
| LR (calendar) | raw | — | 107.5 | 145.6 | 112.8 | -13.4 | 214.4 | 180.6 | -163.2 | 57.9 | ◀ |
| LR (calendar) | log | — | 120.3 | 165.3 | 115.6 | 52.7 | 203.2 | 163.4 | 24.8 | 1.5 |  |
| kNN (calendar) | raw | 1 | 96.0 | 134.6 | 96.4 | -86.7 | 211.4 | 186.3 | -173.6 | 67.5 | ◀ |
| kNN (calendar) | log | 1 | 103.0 | 140.6 | 100.1 | -91.2 | 219.9 | 192.4 | -180.7 | 67.5 |  |
| LR+hr×wd (calendar) | raw | — | 91.4 | 121.7 | 95.5 | -13.2 | 178.7 | 148.2 | -125.0 | 49.0 | ◀ |
| LR+hr×wd (calendar) | log | — | 102.8 | 169.6 | 112.6 | 79.5 | 290.6 | 237.8 | 186.0 | 41.0 |  |

## Validation 95% intervals (paired circular block bootstrap over validation days, 7-day blocks, 2,000 resamples)

| validation RMSE or Δ RMSE (< 0: first is better) | overall | rush |
| --- | --- | --- |
| RMSE, Baseline | +169.9 [+161.6, +178.1] | +264.9 [+248.1, +280.6] |
| RMSE, LR (full) | +139.2 [+134.1, +144.2] | +210.9 [+196.2, +225.5] |
| RMSE, kNN k=3 (full) | +152.9 [+145.0, +161.2] | +250.8 [+236.0, +266.6] |
| RMSE, LR+hr×wd (full) | +114.1 [+108.5, +119.6] | +173.4 [+159.2, +187.3] |
| kNN − LR (main answer) | +13.7 [+7.8, +19.9] | +39.8 [+30.3, +49.3] |
| kNN − LR+hr×wd | +38.8 [+32.9, +45.2] | +77.3 [+67.6, +87.0] |
| LR+hr×wd − LR (interaction) | -25.1 [-26.7, -23.3] | -37.5 [-39.5, -35.1] |
| LR − Baseline | -30.7 [-35.3, -25.7] | -53.9 [-62.0, -44.8] |
| kNN − Baseline | -17.0 [-25.9, -7.7] | -14.1 [-27.9, -0.4] |
| LR full − LR calendar (value of weather) | -6.4 [-9.3, -4.0] | -3.4 [-9.8, +2.7] |
| kNN full − kNN calendar (value of weather) | +18.3 [+5.2, +31.8] | +39.4 [+19.9, +60.4] |

## Block-length check, validation (same bootstrap, other block lengths; 1 = plain day bootstrap)

| comparison | block (days) | overall | rush |
| --- | --- | --- | --- |
| kNN − LR (main answer) | 1 | +13.7 [+8.7, +18.9] | +39.8 [+31.1, +49.0] |
| kNN − LR (main answer) | 3 | +13.7 [+8.3, +19.5] | +39.8 [+30.9, +49.0] |
| kNN − LR (main answer) | 7 | +13.7 [+7.8, +19.9] | +39.8 [+30.3, +49.3] |
| kNN − LR (main answer) | 14 | +13.7 [+7.6, +20.8] | +39.8 [+30.8, +47.6] |
| kNN − LR (main answer) | 21 | +13.7 [+7.4, +20.6] | +39.8 [+31.1, +46.6] |
| kNN − LR+hr×wd | 1 | +38.8 [+34.3, +43.4] | +77.3 [+68.5, +86.4] |
| kNN − LR+hr×wd | 3 | +38.8 [+33.6, +44.5] | +77.3 [+68.1, +86.5] |
| kNN − LR+hr×wd | 7 | +38.8 [+32.9, +45.2] | +77.3 [+67.6, +87.0] |
| kNN − LR+hr×wd | 14 | +38.8 [+32.7, +45.8] | +77.3 [+68.5, +85.6] |
| kNN − LR+hr×wd | 21 | +38.8 [+32.6, +45.4] | +77.3 [+68.3, +84.4] |
| LR+hr×wd − LR (interaction) | 1 | -25.1 [-27.3, -22.8] | -37.5 [-39.3, -35.3] |
| LR+hr×wd − LR (interaction) | 3 | -25.1 [-26.9, -23.1] | -37.5 [-39.3, -35.1] |
| LR+hr×wd − LR (interaction) | 7 | -25.1 [-26.7, -23.3] | -37.5 [-39.5, -35.1] |
| LR+hr×wd − LR (interaction) | 14 | -25.1 [-26.8, -23.3] | -37.5 [-39.5, -34.8] |
| LR+hr×wd − LR (interaction) | 21 | -25.1 [-26.6, -23.4] | -37.5 [-39.7, -34.4] |

## Rolling origin on the validation months (refit before each month on all earlier days; target and k fixed)

| model | rmse | mae | bias | rush_rmse | rush_mae | rush_bias |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 155.4 | 114.4 | -108.1 | 240.5 | 217.6 | -207.9 |
| LR (full) | 134.0 | 103.2 | -9.7 | 195.6 | 163.9 | -148.8 |
| kNN k=3 (full) | 134.1 | 93.3 | -69.1 | 218.6 | 183.8 | -176.9 |
| LR+hr×wd (full) | 106.4 | 83.0 | -9.3 | 156.9 | 129.2 | -108.3 |
| LR (calendar) | 140.8 | 110.8 | -1.2 | 197.3 | 164.0 | -141.6 |
| kNN k=1 (calendar) | 134.6 | 96.4 | -86.7 | 211.4 | 186.3 | -173.6 |
| LR+hr×wd (calendar) | 114.7 | 90.8 | -1.1 | 161.3 | 131.0 | -101.3 |

| model | rush RMSE | rush bias | bias² | rest (error variance) | bias² share of rush MSE (%) | √rest |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 240.5 | -207.9 | 43207.9 | 14617.1 | 74.7 | 120.9 |
| LR (full) | 195.6 | -148.8 | 22127.0 | 16145.9 | 57.8 | 127.1 |
| kNN k=3 (full) | 218.6 | -176.9 | 31295.1 | 16482.7 | 65.5 | 128.4 |
| LR+hr×wd (full) | 156.9 | -108.3 | 11723.9 | 12907.3 | 47.6 | 113.6 |
| LR (calendar) | 197.3 | -141.6 | 20051.5 | 18891.4 | 51.5 | 137.4 |
| kNN k=1 (calendar) | 211.4 | -173.6 | 30150.9 | 14523.3 | 67.5 | 120.5 |
| LR+hr×wd (calendar) | 161.3 | -101.3 | 10257.6 | 15766.5 | 39.4 | 125.6 |

### Rush RMSE difference, one fit on train vs monthly refits

| Δ validation rush RMSE [95% CI] | static fit (train only) | rolling origin (monthly refit) |
| --- | --- | --- |
| kNN − LR (main answer) | +39.8 [+30.3, +49.3] | +22.9 [+8.9, +36.1] |
| kNN − LR+hr×wd | +77.3 [+67.6, +87.0] | +61.6 [+47.9, +74.6] |
| LR+hr×wd − LR (interaction) | -37.5 [-39.5, -35.1] | -38.7 [-41.5, -35.4] |

### By month, rolling origin

| month (rush hours) | rush rows | Baseline: RMSE | Baseline: bias | LR (full): RMSE | LR (full): bias | kNN k=3 (full): RMSE | kNN k=3 (full): bias | LR+hr×wd (full): RMSE | LR+hr×wd (full): bias |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2012-03-14 to 03-31 | 91 | 242.7 | -209.2 | 231.2 | -196.7 | 278.7 | -240.9 | 191.7 | -158.4 |
| 2012-04-01 to 04-30 | 140 | 217.9 | -191.0 | 181.0 | -151.1 | 217.9 | -187.3 | 140.7 | -112.1 |
| 2012-05-01 to 05-31 | 154 | 234.4 | -189.4 | 167.8 | -107.2 | 195.2 | -142.9 | 136.4 | -67.1 |
| 2012-06-01 to 06-30 | 147 | 251.9 | -217.0 | 198.1 | -139.7 | 188.7 | -147.3 | 159.3 | -98.8 |
| 2012-07-01 to 07-31 | 147 | 249.8 | -226.6 | 205.5 | -162.6 | 228.3 | -193.1 | 162.9 | -120.1 |
| 2012-08-01 to 08-06 | 28 | 261.2 | -243.3 | 215.6 | -184.6 | 215.5 | -174.8 | 169.4 | -140.4 |

### By month, one fit on train

| month (rush hours) | rush rows | Baseline: RMSE | Baseline: bias | LR (full): RMSE | LR (full): bias | kNN k=3 (full): RMSE | kNN k=3 (full): bias | LR+hr×wd (full): RMSE | LR+hr×wd (full): bias |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2012-03-14 to 03-31 | 91 | 242.7 | -209.2 | 231.2 | -196.7 | 278.7 | -240.9 | 191.7 | -158.4 |
| 2012-04-01 to 04-30 | 140 | 226.5 | -199.8 | 191.8 | -162.3 | 229.9 | -203.6 | 152.2 | -124.1 |
| 2012-05-01 to 05-31 | 154 | 252.6 | -209.7 | 184.9 | -128.4 | 230.8 | -185.5 | 152.7 | -90.3 |
| 2012-06-01 to 06-30 | 147 | 282.2 | -249.1 | 213.9 | -159.8 | 239.7 | -202.4 | 176.5 | -121.8 |
| 2012-07-01 to 07-31 | 147 | 293.8 | -270.8 | 229.1 | -188.0 | 269.5 | -242.1 | 189.8 | -149.7 |
| 2012-08-01 to 08-06 | 28 | 318.8 | -299.6 | 248.8 | -217.0 | 308.6 | -285.0 | 208.5 | -178.6 |

## kNN over the grid (selected target), fit on train, scored on train and val (for reference; not used to pick k)

| features | k | train rmse | val rmse | train rush_rmse | val rush_rmse | val bias | val rush_bias |
| --- | --- | --- | --- | --- | --- | --- | --- |
| calendar | 1 | 43.9 | 134.6 | 66.0 | 211.4 | -86.7 | -173.6 |
| calendar | 2 | 44.8 | 136.0 | 66.5 | 214.3 | -88.2 | -177.4 |
| calendar | 3 | 46.0 | 139.5 | 68.1 | 220.6 | -92.0 | -185.8 |
| calendar | 5 | 51.0 | 145.2 | 77.3 | 228.3 | -97.8 | -194.3 |
| calendar | 10 | 70.3 | 154.8 | 108.5 | 237.3 | -105.8 | -202.6 |
| calendar | 15 | 78.1 | 159.9 | 119.2 | 245.7 | -106.6 | -210.8 |
| calendar | 30 | 87.8 | 179.2 | 132.3 | 291.8 | -101.7 | -256.5 |
| calendar | 60 | 93.0 | 191.7 | 139.7 | 317.1 | -99.7 | -280.4 |
| calendar | 100 | 95.4 | 197.9 | 143.6 | 330.0 | -101.7 | -292.9 |
| full | 1 | 0.3 | 149.5 | 0.8 | 236.4 | -84.7 | -190.1 |
| full | 2 | 44.2 | 149.5 | 67.3 | 241.4 | -82.8 | -202.5 |
| full | 3 | 54.4 | 152.9 | 84.3 | 250.8 | -83.2 | -215.4 |
| full | 5 | 65.0 | 158.3 | 103.0 | 267.5 | -82.2 | -232.8 |
| full | 10 | 74.1 | 164.1 | 119.4 | 281.6 | -81.3 | -247.7 |
| full | 15 | 77.5 | 167.3 | 124.3 | 289.4 | -81.3 | -256.2 |
| full | 30 | 81.9 | 173.5 | 130.5 | 302.5 | -80.5 | -269.2 |
| full | 60 | 88.0 | 180.9 | 140.5 | 318.1 | -80.5 | -283.3 |
| full | 100 | 93.4 | 186.3 | 149.1 | 329.4 | -80.2 | -293.4 |

## Neighbors of val rush-hour points, full-feature kNN (% of neighbor weight)

| k | same hour % | working day % | from 2012 % | rows with a tie at the k-th distance % |
| --- | --- | --- | --- | --- |
| 1 | 86.9 | 99.9 | 20.1 | 1.7 |
| 2 | 80.5 | 99.9 | 20.3 | 2.5 |
| 3 | 73.4 | 99.8 | 19.4 | 3.0 |
| 5 | 62.8 | 99.5 | 17.5 | 5.4 |
| 10 | 52.6 | 99.3 | 15.9 | 6.9 |
| 15 | 47.8 | 99.0 | 15.9 | 7.4 |
| 30 | 40.8 | 98.2 | 17.9 | 10.9 |
| 60 | 34.4 | 97.0 | 18.7 | 10.6 |
| 100 | 28.7 | 96.8 | 17.5 | 14.6 |
