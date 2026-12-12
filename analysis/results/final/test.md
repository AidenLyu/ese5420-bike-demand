# Final test stage (frozen protocol: protocol.json; refit on train+val; test scored once)

Run 2026-11-30 13:19, git commit unknown, protocol frozen 2026-11-30. Package versions: same as at the freeze. Earlier test scorings are archived in results/2026-10-16/ and results/2026-11-08/ (k picked on validation, sklearn tie handling, raw target only); this run is therefore not an untouched holdout.

Test mean cnt: all hours 248.6, weekday rush 511.7. LR (full) predicts < 0 for 0.2% of test hours. Max prediction: LR 574, kNN 825; max observed 977.

## Main answer beside the archived runs (kNN − LR, Δ test RMSE [95% CI])

| run | k | target | block (days) | kNN − LR, all hours | kNN − LR, rush |
| --- | --- | --- | --- | --- | --- |
| 2026-10-16 (results/2026-10-16/) | 5 | raw | 1 | -14.7 [-21.7, -6.9] | +0.9 [-12.6, +15.0] |
| 2026-11-08 (results/2026-11-08/) | 1 | raw | 7 | -7.6 [-17.5, +2.3] | +2.7 [-11.2, +17.3] |
| final, frozen protocol (2026-11-30) | 3 | kNN raw, LR raw | 7 | -16.7 [-25.9, -6.1] | -5.1 [-22.4, +14.3] |

## Test comparison (refit on train+val)

| model | rmse | mae | bias | rush_rmse | rush_mae | rush_bias |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 144.9 | 101.5 | -74.7 | 234.4 | 203.8 | -162.6 |
| LR (full) | 135.5 | 100.3 | -3.5 | 203.6 | 169.4 | -134.9 |
| kNN k=3 (full) | 118.9 | 80.5 | -55.6 | 198.5 | 165.2 | -146.4 |
| LR+hr×wd (full) | 106.9 | 79.5 | -3.2 | 168.1 | 136.9 | -90.3 |
| LR (calendar) | 142.4 | 106.0 | 2.5 | 210.6 | 174.2 | -129.1 |
| kNN k=1 (calendar) | 141.0 | 95.1 | -75.3 | 235.8 | 198.5 | -164.2 |
| LR+hr×wd (calendar) | 115.5 | 86.4 | 2.5 | 177.9 | 143.0 | -84.8 |

## Rush MSE split into squared bias and the rest (refit on train+val)

| model | rush RMSE | rush bias | bias² | rest (error variance) | bias² share of rush MSE (%) | √rest |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 234.4 | -162.6 | 26428.8 | 28499.4 | 48.1 | 168.8 |
| LR (full) | 203.6 | -134.9 | 18186.5 | 23271.8 | 43.9 | 152.6 |
| kNN k=3 (full) | 198.5 | -146.4 | 21418.9 | 17990.9 | 54.3 | 134.1 |
| LR+hr×wd (full) | 168.1 | -90.3 | 8151.9 | 20110.2 | 28.8 | 141.8 |
| LR (calendar) | 210.6 | -129.1 | 16655.3 | 27700.0 | 37.5 | 166.4 |
| kNN k=1 (calendar) | 235.8 | -164.2 | 26969.3 | 28636.3 | 48.5 | 169.2 |
| LR+hr×wd (calendar) | 177.9 | -84.8 | 7184.9 | 24454.8 | 22.7 | 156.4 |

## Test RMSE of each model with 95% intervals (same bootstrap; refit on train+val and rolling origin)

| test RMSE [95% CI] | overall | rush |
| --- | --- | --- |
| Baseline, train+val refit | +144.9 [+127.6, +160.0] | +234.4 [+206.3, +258.2] |
| LR (full), train+val refit | +135.5 [+125.8, +144.1] | +203.6 [+184.3, +220.6] |
| kNN k=3 (full), train+val refit | +118.9 [+112.1, +125.2] | +198.5 [+184.2, +212.8] |
| LR+hr×wd (full), train+val refit | +106.9 [+96.5, +116.0] | +168.1 [+150.4, +183.8] |
| LR (calendar), train+val refit | +142.4 [+131.7, +151.9] | +210.6 [+189.5, +229.1] |
| kNN k=1 (calendar), train+val refit | +141.0 [+122.6, +157.5] | +235.8 [+203.6, +264.0] |
| LR+hr×wd (calendar), train+val refit | +115.5 [+103.4, +126.8] | +177.9 [+156.0, +197.5] |
| Baseline, rolling origin | +140.4 [+123.3, +155.4] | +225.6 [+197.2, +250.5] |
| LR (full), rolling origin | +134.1 [+124.4, +142.4] | +197.4 [+178.2, +214.4] |
| kNN k=3 (full), rolling origin | +113.6 [+108.4, +118.6] | +186.9 [+175.9, +198.0] |
| LR+hr×wd (full), rolling origin | +104.6 [+93.7, +114.6] | +163.1 [+144.7, +180.4] |
| LR (calendar), rolling origin | +141.3 [+130.4, +150.6] | +205.5 [+184.2, +224.4] |
| kNN k=1 (calendar), rolling origin | +140.8 [+122.5, +157.3] | +235.8 [+203.6, +264.0] |
| LR+hr×wd (calendar), rolling origin | +113.7 [+100.8, +126.5] | +174.3 [+151.7, +196.5] |

## Paired circular block bootstrap over test days (7-day blocks, 2,000 resamples), Δ RMSE [95% CI]

| Δ test RMSE (< 0: first is better) | overall | rush |
| --- | --- | --- |
| kNN − LR (main answer) | -16.7 [-25.9, -6.1] | -5.1 [-22.4, +14.3] |
| kNN − LR+hr×wd | +11.9 [-0.3, +24.6] | +30.4 [+9.8, +51.2] |
| LR+hr×wd − LR (interaction) | -28.6 [-32.8, -23.3] | -35.5 [-43.1, -24.5] |
| LR − Baseline | -9.4 [-15.9, -1.3] | -30.8 [-39.7, -20.1] |
| kNN − Baseline | -26.0 [-40.7, -9.2] | -35.8 [-60.6, -7.0] |
| LR full − LR calendar (value of weather) | -6.9 [-10.7, -4.0] | -7.0 [-13.1, -1.4] |
| kNN full − kNN calendar (value of weather) | -22.1 [-35.9, -6.7] | -37.3 [-61.4, -11.3] |

## Block-length check (same bootstrap, other block lengths; 1 = plain day bootstrap)

| comparison | block (days) | overall | rush |
| --- | --- | --- | --- |
| kNN − LR (main answer) | 1 | -16.7 [-23.6, -9.2] | -5.1 [-18.8, +8.8] |
| kNN − LR (main answer) | 3 | -16.7 [-25.2, -7.5] | -5.1 [-20.4, +11.7] |
| kNN − LR (main answer) | 7 | -16.7 [-25.9, -6.1] | -5.1 [-22.4, +14.3] |
| kNN − LR (main answer) | 14 | -16.7 [-28.0, -4.5] | -5.1 [-26.1, +16.8] |
| kNN − LR (main answer) | 21 | -16.7 [-29.1, -2.4] | -5.1 [-29.9, +21.5] |
| kNN − LR+hr×wd | 1 | +11.9 [+4.7, +19.3] | +30.4 [+14.8, +46.2] |
| kNN − LR+hr×wd | 3 | +11.9 [+1.7, +22.5] | +30.4 [+12.3, +48.6] |
| kNN − LR+hr×wd | 7 | +11.9 [-0.3, +24.6] | +30.4 [+9.8, +51.2] |
| kNN − LR+hr×wd | 14 | +11.9 [-1.7, +25.9] | +30.4 [+7.4, +54.3] |
| kNN − LR+hr×wd | 21 | +11.9 [-2.1, +27.3] | +30.4 [+5.4, +56.8] |
| LR+hr×wd − LR (interaction) | 1 | -28.6 [-32.1, -24.8] | -35.5 [-41.2, -29.0] |
| LR+hr×wd − LR (interaction) | 3 | -28.6 [-32.9, -24.1] | -35.5 [-42.1, -27.1] |
| LR+hr×wd − LR (interaction) | 7 | -28.6 [-32.8, -23.3] | -35.5 [-43.1, -24.5] |
| LR+hr×wd − LR (interaction) | 14 | -28.6 [-33.0, -22.4] | -35.5 [-43.6, -22.8] |
| LR+hr×wd − LR (interaction) | 21 | -28.6 [-33.2, -22.7] | -35.5 [-43.9, -23.4] |

## Rolling origin on the test months (refit before each month on all earlier days)

| model | rmse | mae | bias | rush_rmse | rush_mae | rush_bias |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 140.4 | 96.9 | -65.2 | 225.6 | 191.5 | -143.0 |
| LR (full) | 134.1 | 99.1 | 0.1 | 197.4 | 162.2 | -123.8 |
| kNN k=3 (full) | 113.6 | 75.6 | -49.0 | 186.9 | 152.0 | -129.1 |
| LR+hr×wd (full) | 104.6 | 76.9 | 0.4 | 163.1 | 130.2 | -76.9 |
| LR (calendar) | 141.3 | 104.5 | 5.4 | 205.5 | 167.9 | -118.3 |
| kNN k=1 (calendar) | 140.8 | 95.0 | -75.2 | 235.8 | 198.5 | -164.2 |
| LR+hr×wd (calendar) | 113.7 | 83.7 | 5.5 | 174.3 | 137.9 | -71.7 |

| model | rush RMSE | rush bias | bias² | rest (error variance) | bias² share of rush MSE (%) | √rest |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 225.6 | -143.0 | 20458.2 | 30439.6 | 40.2 | 174.5 |
| LR (full) | 197.4 | -123.8 | 15331.5 | 23644.2 | 39.3 | 153.8 |
| kNN k=3 (full) | 186.9 | -129.1 | 16672.1 | 18274.7 | 47.7 | 135.2 |
| LR+hr×wd (full) | 163.1 | -76.9 | 5916.5 | 20672.3 | 22.3 | 143.8 |
| LR (calendar) | 205.5 | -118.3 | 14006.2 | 28243.3 | 33.2 | 168.1 |
| kNN k=1 (calendar) | 235.8 | -164.2 | 26969.3 | 28636.3 | 48.5 | 169.2 |
| LR+hr×wd (calendar) | 174.3 | -71.7 | 5136.5 | 25247.4 | 16.9 | 158.9 |

### Rush RMSE difference by fitting scheme

| Δ test rush RMSE [95% CI] | train-only fit | train+val refit (primary) | rolling origin |
| --- | --- | --- | --- |
| kNN − LR (main answer) | +29.9 [+19.7, +40.0] | -5.1 [-22.4, +14.3] | -10.5 [-28.3, +9.3] |
| kNN − LR+hr×wd | +63.6 [+50.3, +75.8] | +30.4 [+9.8, +51.2] | +23.9 [+2.8, +45.9] |
| LR+hr×wd − LR (interaction) | -33.8 [-38.6, -26.4] | -35.5 [-43.1, -24.5] | -34.4 [-43.6, -21.7] |

### By month, rolling origin

| month (rush hours) | rush rows | Baseline: RMSE | Baseline: bias | LR (full): RMSE | LR (full): bias | kNN k=3 (full): RMSE | kNN k=3 (full): bias | LR+hr×wd (full): RMSE | LR+hr×wd (full): bias |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2012-08-07 to 08-31 | 133 | 262.7 | -236.3 | 219.7 | -180.8 | 185.3 | -133.6 | 176.0 | -135.9 |
| 2012-09-01 to 09-30 | 133 | 283.3 | -254.0 | 239.4 | -196.0 | 180.4 | -145.2 | 191.5 | -151.0 |
| 2012-10-01 to 10-31 | 144 | 250.9 | -197.0 | 220.7 | -161.2 | 207.7 | -164.2 | 179.1 | -114.3 |
| 2012-11-01 to 11-30 | 140 | 116.5 | -54.9 | 130.3 | -64.4 | 187.9 | -130.2 | 101.3 | -15.7 |
| 2012-12-01 to 12-31 | 140 | 175.3 | 18.4 | 157.2 | -22.0 | 170.3 | -72.3 | 153.4 | 26.7 |

### By month, one refit on train+val

| month (rush hours) | rush rows | Baseline: RMSE | Baseline: bias | LR (full): RMSE | LR (full): bias | kNN k=3 (full): RMSE | kNN k=3 (full): bias | LR+hr×wd (full): RMSE | LR+hr×wd (full): bias |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2012-08-07 to 08-31 | 133 | 262.7 | -236.3 | 219.7 | -180.8 | 185.3 | -133.6 | 176.0 | -135.9 |
| 2012-09-01 to 09-30 | 133 | 293.8 | -264.8 | 245.6 | -202.3 | 199.5 | -167.1 | 198.9 | -158.4 |
| 2012-10-01 to 10-31 | 144 | 269.8 | -218.9 | 231.8 | -173.8 | 229.6 | -184.6 | 191.6 | -129.5 |
| 2012-11-01 to 11-30 | 140 | 133.8 | -85.6 | 141.2 | -83.6 | 192.6 | -143.6 | 107.6 | -38.6 |
| 2012-12-01 to 12-31 | 140 | 174.4 | -14.6 | 161.1 | -38.3 | 180.3 | -102.1 | 151.5 | 6.5 |

## Sensitivity: test RMSE by fitting scheme

| model | rmse, train-only fit | rmse, train+val refit | rmse, rolling origin | rush_rmse, train-only fit | rush_rmse, train+val refit | rush_rmse, rolling origin | rush_bias, train-only fit | rush_bias, train+val refit | rush_bias, rolling origin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 171.9 | 144.9 | 140.4 | 281.2 | 234.4 | 225.6 | -221.4 | -162.6 | -143.0 |
| LR (full) | 145.7 | 135.5 | 134.1 | 231.8 | 203.6 | 197.4 | -168.6 | -134.9 | -123.8 |
| kNN k=3 (full) | 153.8 | 118.9 | 113.6 | 261.7 | 198.5 | 186.9 | -211.1 | -146.4 | -129.1 |
| LR+hr×wd (full) | 122.0 | 106.9 | 104.6 | 198.1 | 168.1 | 163.1 | -130.4 | -90.3 | -76.9 |

## Test RMSE by hour (table view of test_rmse_by_hour.png)

| workingday | hr | Baseline | LR (full) | kNN k=3 (full) | LR+hr×wd (full) |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 60.2 | 36.3 | 44.2 | 55.5 |
| 0 | 1 | 48.1 | 39.0 | 39.8 | 57.2 |
| 0 | 2 | 34.6 | 37.7 | 41.1 | 63.2 |
| 0 | 3 | 18.5 | 55.3 | 53.1 | 73.5 |
| 0 | 4 | 6.7 | 70.6 | 31.3 | 79.3 |
| 0 | 5 | 9.2 | 82.9 | 54.2 | 74.9 |
| 0 | 6 | 14.2 | 120.9 | 52.8 | 75.2 |
| 0 | 7 | 44.5 | 209.0 | 67.8 | 72.3 |
| 0 | 8 | 101.8 | 262.6 | 94.2 | 84.4 |
| 0 | 9 | 122.5 | 81.0 | 93.5 | 71.5 |
| 0 | 10 | 164.9 | 143.6 | 97.7 | 100.0 |
| 0 | 11 | 204.2 | 201.6 | 124.0 | 134.3 |
| 0 | 12 | 242.2 | 246.8 | 181.1 | 175.3 |
| 0 | 13 | 238.7 | 246.3 | 206.2 | 173.2 |
| 0 | 14 | 226.2 | 237.3 | 176.1 | 163.2 |
| 0 | 15 | 221.3 | 227.2 | 181.3 | 164.3 |
| 0 | 16 | 223.2 | 187.1 | 173.8 | 165.1 |
| 0 | 17 | 222.2 | 180.3 | 165.1 | 167.6 |
| 0 | 18 | 182.5 | 174.3 | 133.5 | 132.3 |
| 0 | 19 | 137.1 | 131.1 | 95.2 | 103.9 |
| 0 | 20 | 92.2 | 99.4 | 67.3 | 76.5 |
| 0 | 21 | 76.2 | 84.3 | 59.5 | 71.4 |
| 0 | 22 | 64.0 | 73.1 | 42.5 | 69.6 |
| 0 | 23 | 59.0 | 62.2 | 55.5 | 68.0 |
| 1 | 0 | 34.6 | 83.9 | 53.5 | 68.7 |
| 1 | 1 | 13.3 | 90.6 | 58.1 | 75.3 |
| 1 | 2 | 8.6 | 92.3 | 44.6 | 78.4 |
| 1 | 3 | 3.5 | 84.8 | 43.2 | 76.1 |
| 1 | 4 | 3.9 | 77.6 | 44.9 | 73.8 |
| 1 | 5 | 18.3 | 62.5 | 60.8 | 66.4 |
| 1 | 6 | 62.0 | 26.5 | 60.3 | 37.3 |
| 1 | 7 | 186.3 | 167.4 | 154.3 | 122.2 |
| 1 | 8 | 281.0 | 292.4 | 261.5 | 211.1 |
| 1 | 9 | 125.1 | 73.0 | 102.0 | 63.7 |
| 1 | 10 | 75.0 | 61.1 | 56.8 | 33.8 |
| 1 | 11 | 94.2 | 61.8 | 68.6 | 36.6 |
| 1 | 12 | 126.1 | 59.1 | 83.3 | 57.4 |
| 1 | 13 | 120.7 | 62.2 | 90.0 | 53.0 |
| 1 | 14 | 116.6 | 65.6 | 86.7 | 52.4 |
| 1 | 15 | 138.5 | 62.7 | 99.3 | 69.2 |
| 1 | 16 | 186.9 | 91.7 | 145.6 | 107.2 |
| 1 | 17 | 310.0 | 272.1 | 254.1 | 233.9 |
| 1 | 18 | 288.5 | 255.9 | 239.9 | 220.2 |
| 1 | 19 | 201.4 | 152.9 | 172.7 | 139.1 |
| 1 | 20 | 142.7 | 88.6 | 104.2 | 83.8 |
| 1 | 21 | 98.7 | 56.8 | 75.0 | 58.3 |
| 1 | 22 | 78.0 | 49.8 | 56.3 | 51.1 |
| 1 | 23 | 59.3 | 53.7 | 50.0 | 51.4 |

## Test RMSE by weather category (1 clear, 2 mist, 3 light rain/snow)

| weathersit | LR (full) | LR (calendar) | kNN k=3 (full) | kNN k=1 (calendar) | rows |
| --- | --- | --- | --- | --- | --- |
| 1 | 141.9 | 146.9 | 109.3 | 150.1 | 2168 |
| 2 | 122.5 | 125.1 | 133.1 | 124.5 | 1082 |
| 3 | 132.5 | 171.9 | 132.8 | 123.9 | 238 |

## Mean signed error (pred − observed) by test month

| mnth | Baseline | LR (full) | kNN k=3 (full) | LR+hr×wd (full) |
| --- | --- | --- | --- | --- |
| 8 | -114.6 | -18.1 | -51.6 | -17.6 |
| 9 | -130.4 | -25.3 | -61.6 | -25.7 |
| 10 | -106.4 | -17.4 | -75.6 | -17.1 |
| 11 | -38.7 | 11.1 | -55.8 | 11.6 |
| 12 | 7.0 | 28.8 | -33.9 | 29.3 |

## Test days with the largest LR error (daily RMSE)

| date | weekday | workingday | holiday | worst weathersit | hours | observed total | LR total | kNN total | LR RMSE | kNN RMSE | Baseline RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2012-09-29 | Sat | 0 | 0 | 2 | 24 | 8555 | 6640 | 6717 | 211.0 | 149.4 | 238.9 |
| 2012-09-23 | Sun | 0 | 0 | 2 | 24 | 7907 | 6440 | 6316 | 205.2 | 123.6 | 217.5 |
| 2012-09-15 | Sat | 0 | 0 | 2 | 24 | 8714 | 6986 | 8034 | 203.1 | 131.6 | 242.4 |
| 2012-10-27 | Sat | 0 | 0 | 2 | 24 | 7852 | 6466 | 5924 | 200.6 | 138.4 | 209.3 |
| 2012-10-20 | Sat | 0 | 0 | 1 | 24 | 8090 | 6738 | 5763 | 199.9 | 141.1 | 222.7 |
| 2012-09-09 | Sun | 0 | 0 | 2 | 24 | 8227 | 6722 | 6266 | 197.1 | 118.6 | 225.9 |

## Test days with the largest kNN error (daily RMSE)

| date | weekday | workingday | holiday | worst weathersit | hours | observed total | LR total | kNN total | LR RMSE | kNN RMSE | Baseline RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2012-09-27 | Thu | 1 | 0 | 3 | 24 | 7393 | 6692 | 4530 | 166.2 | 213.6 | 191.0 |
| 2012-12-01 | Sat | 0 | 0 | 2 | 24 | 5191 | 4661 | 1720 | 126.2 | 208.1 | 69.8 |
| 2012-11-01 | Thu | 1 | 0 | 3 | 24 | 5986 | 5280 | 2635 | 109.9 | 199.5 | 101.1 |
| 2012-10-02 | Tue | 1 | 0 | 3 | 24 | 4639 | 5735 | 2872 | 136.1 | 193.2 | 109.8 |
| 2012-10-10 | Wed | 1 | 0 | 2 | 24 | 7691 | 6534 | 5045 | 163.4 | 193.1 | 196.9 |
| 2012-11-30 | Fri | 1 | 0 | 2 | 24 | 5668 | 5343 | 2901 | 91.4 | 178.6 | 88.0 |

## Post-hoc: neighbors of every scored hour, selected kNN (% of neighbor weight)

| scored on | kNN features | same hour % | working day % | from 2012 % | rows with a tie at the k-th distance % |
| --- | --- | --- | --- | --- | --- |
| val, fit on train | full | 74.1 | 70.1 | 16.3 | 3.5 |
| val, fit on train | calendar | 100.0 | 69.7 | 13.0 | 97.2 |
| test, fit on train+val | full | 85.7 | 69.0 | 47.9 | 3.6 |
| test, fit on train+val | calendar | 100.0 | 68.2 | 15.1 | 83.5 |
