# How Accurate Is Hourly Bike Sharing Demand Estimation?
Linear regression vs kNN for hourly bike-sharing demand.

ESE 5420 final project, group ESE_5420_112 (Jinge, Shuo, Yujie).

Given observed weather and calendar information, how accurately do linear regression and kNN estimate hourly bike rentals, and which one does better during weekday rush hours?

**Status:** the protocol was frozen on 2026-11-30 and the test set was scored once (`analysis/results/final/test.md`). Primary estimand, test rush RMSE(kNN) − RMSE(LR): **−5.1 [95% CI −22.4, +14.3]** rentals per hour. Interaction OLS (LR+hr×wd) had the lowest rush RMSE (168.1). The manuscript is [`paper.pdf`](paper.pdf) (source: `paper.tex`).

## Reproduce (replay of the archived results)
Use CPython **3.12.3** and the pinned packages. From the repo root:
```sh
python -m venv .venv
.venv/bin/python -m pip install -r analysis/requirements-lock.txt   # Windows: .\.venv\Scripts\python.exe
.venv/bin/python reproduce.py            # optional: --output NEW_DIRECTORY
```
`reproduce.py` copies the frozen protocol, data and experiment code into a new `bike-replay-*` directory and runs the data checks, CV selection, refits, rolling origin, bootstrap, the test stage and the supplementary diagnostics there. It compares `val.md`, `final/test.md` and `supp_val.md` with the archived reports (ignoring only the run time and git revision). It then reruns `known_truth.py` and `rush_errors.py` and checks their CSVs against the references here (absolute tolerance 2e-6). A successful run ends with **Replication complete.** The replay never touches `analysis/results/`. It is a computational check, not new evidence.

## Running the stages directly (from `analysis/`)
```sh
python bike.py          # data checks, split sanity, tie-rule self-test
python run.py           # validation stage -> results/val.md and figures in results/
python run.py freeze    # validation stage + writes protocol.json (selected setup, file hashes)
python run.py test      # final test run, once -> results/final/
python supplementary/supp_val.py   # validation-only raw/log diagnostics -> results/supp_val.md
```
`freeze` and `test` are already done: `protocol.json` exists and `results/final/RUN_STARTED` marks the one test run, so both commands now refuse in this directory. `run.py test` also refuses unless `bike.py`, `run.py` and `hour.csv` match the hashes in `protocol.json`, the CV selection reproduces it, and the package versions match it (or `--allow-version-mismatch` is given, which records the difference). Do not delete the marker to rerun. Use `reproduce.py`, which works in a fresh directory.

What is chosen where (all inside the training days, by time-ordered 4-fold CV, lowest mean all-hour RMSE):
the target for every model (`cnt` or `log(1 + cnt)`, back-transformed with `expm1`) and k for kNN.
kNN uses `bike.TieSplitKNN`. Rows tied at the k-th distance share the remaining weight equally.

## Files
| Path | Contents |
| --- | --- |
| `reproduce.py` | One-command replay and comparison (above). |
| `rush_errors.py` | Signed and centered rush errors and hourly kNN − OLS differences -> `figures/rush_errors.csv`, `figures/hourly_difference.csv` and the two paper figures (`figures/*.pdf`). |
| `known_truth.py`, `known_truth_reference.csv` | Synthetic rush-hour recovery check (600 seed-level rows), on training/validation inputs only. |
| `analysis/bike.py` | Data loading, day-based split, preprocessing pipeline (optional log target), deterministic kNN, reference model, metrics. |
| `analysis/run.py` | Every experiment and figure: CV selection, validation tables, bias decomposition, rolling-origin refits, bootstrap intervals and block-length check, the freeze, and the one final test run. |
| `analysis/protocol.json` | Frozen protocol (2026-11-30): estimand, split, selection, selected models, code/data hashes, package versions. |
| `analysis/supplementary/supp_val.py` | Validation-only log-vs-raw target contrasts and exact calendar matches -> `results/supp_val.md`. |
| `analysis/results/val.md`, `supp_val.md` + figures | Validation outputs. |
| `analysis/results/final/` | The final test run (`test.md`, figures, `RUN_STARTED`). |
| `analysis/results/2026-10-16/`, `2026-11-08/` | The two earlier, superseded test scorings (kept unchanged). They are part of the evaluation history, so the final run is not an untouched holdout. |
| `analysis/save_ckpt.py`, `analysis/ckpt/` | Archived models of the 2026-10-16 setup (k = 5, sklearn kNN); superseded. |
| `analysis/requirements-lock.txt`, `analysis/environment.yml` | Pinned package versions (Python 3.12.3). |
| `checkpoint/` | Baseline checkpoint submission. |
| `paper.pdf`, `paper.tex`, `neurips_2026.sty` | Final manuscript, its LaTeX source and the unmodified NeurIPS 2026 style file. |
| `report.md` | Earlier validation-stage report (2026-11-28, before the test run). |
| `plan.md`, `proposal.md`, `ESE5420_Topic Proposal.docx` | Project plan and proposal. |

The code up to the revised draft (flat layout, before this archive) is at revision [850522c](https://github.com/AidenLyu/ese5420-bike-demand/tree/850522c22cfa41ee72c3011c0e21f9c4faedf0ce).

## Build the paper
From the repo root: `tectonic paper.tex`, or run pdfLaTeX twice. It needs `neurips_2026.sty` and `figures/*.pdf` (regenerate the figures with `python rush_errors.py`).

## Data
UCI Bike Sharing Dataset: Fanaee-T, H. (2013), https://doi.org/10.24432/C5W894, licensed CC BY 4.0. The original files are in `analysis/data/raw/` (unmodified). `analysis/data/README.md` has the download command.
