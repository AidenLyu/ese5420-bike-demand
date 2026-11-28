# How Accurate Is Hourly Bike Sharing Demand Estimation?
Linear regression vs kNN for hourly bike-sharing demand.

ESE 5420 final project, group ESE_5420_112 (Jinge, Shuo, Yujie).

Given observed weather and calendar information, how accurately do linear regression and kNN estimate hourly bike rentals, and which one does better during weekday rush hours?

## Reproduce
```bash
conda env create -f environment.yml && conda activate ese5420   # or: pip install -r requirements-lock.txt
python bike.py          # data checks, split sanity, tie-rule self-test
python run.py           # validation stage -> results/val.md and figures in results/
python run.py freeze    # validation stage + writes protocol.json (selected setup, file hashes); commit it
python run.py test      # final test run, once -> results/final/
```
`run.py test` refuses to run unless `protocol.json` exists, `bike.py`, `run.py` and `hour.csv` still match the hashes in it,
the CV selection reproduces it, the package versions match it (or `--allow-version-mismatch` is given, which records the
difference), and `results/final/RUN_STARTED` does not exist. That marker is created exclusively before the first test
prediction, so a crashed, repeated or concurrent run cannot score the test set again; if a run fails, report it rather than
deleting the marker. So the order is: freeze, commit and push `protocol.json`, then run the test once and commit
`results/final/` (including `RUN_STARTED`).

What is chosen where (all inside the training days, by time-ordered 4-fold CV, lowest mean all-hour RMSE):
the target for every model (`cnt` or `log(1 + cnt)`, back-transformed with `expm1`) and k for kNN.
kNN uses `bike.TieSplitKNN`. Rows tied at the k-th distance share the remaining weight equally. Shuffling the training
rows reproduced the validation predictions within an absolute tolerance of 1e-9.

## Files
- `bike.py`: data loading, day-based split, preprocessing pipeline (optional log target), deterministic kNN, reference model, metrics (RMSE, MAE, bias, and the MSE split into bias² and the rest).
- `run.py`: every experiment and figure: CV selection, validation tables, bias decomposition, rolling-origin refits, bootstrap intervals and block-length check, the freeze, and the one final test run.
- `protocol.json`: the frozen protocol (written by `python run.py freeze`).
- `results/val.md` + figures: current validation outputs. `results/final/`: the final test run.
- `results/2026-10-16/`, `results/2026-11-08/`: the two earlier, superseded test scorings (kept unchanged).
- `checkpoint/`: baseline checkpoint submission (`baseline.txt`, `baseline.png`).
- [Revised paper](paper/draft.pdf) and [LaTeX source](paper/draft.tex). [Validation report](report.md) gives the numerical results and test history. The final test comparison is pending.
- `plan.md`: project plan. `proposal.md`, `ESE5420_Topic Proposal.docx`: the proposal.
- `ckpt/`, `save_ckpt.py`: archived models of the 2026-10-16 setup (k = 5, sklearn kNN); superseded.
- `requirements-lock.txt`, `environment.yml`: pinned package versions.

## Data
UCI Bike Sharing Dataset: Fanaee-T, H. (2013), https://doi.org/10.24432/C5W894, licensed CC BY 4.0. The original files are in `data/raw/` (unmodified); `data/README.md` has the download command.
