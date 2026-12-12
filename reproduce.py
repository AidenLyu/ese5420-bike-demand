"""Replay the archived protocol into a new directory and compare the computed tables."""
import argparse
import difflib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "analysis"


def comparable(text):
    # Only the run timestamp and local git revision can legitimately change.
    return re.sub(r"(?m)^Run [^,]+, git commit [^,]+, ", "Run <local>, ", text).splitlines()


def compare_csv(reference, generated, keys):
    import numpy as np
    import pandas as pd
    a, b = [pd.read_csv(path).set_index(keys).sort_index() for path in [reference, generated]]
    if not (a.index.equals(b.index) and a.columns.equals(b.columns)
            and np.allclose(a.to_numpy(), b.to_numpy(), rtol=0, atol=2e-6)):
        raise SystemExit(f"Computed values differ from {reference}")
    print(f"Verified {len(a)} rows of {generated.name}", flush=True)


def check_diagnostics(dest, env):
    root = SOURCE.parent
    for script, out in [("known_truth.py", dest / "known_truth.csv"),
                        ("rush_errors.py", dest / "figures")]:
        with (dest / (Path(script).stem + ".log")).open("w", encoding="utf-8") as stream:
            subprocess.run([sys.executable, str(root / script), "--output", str(out)],
                           cwd=dest, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    compare_csv(root / "known_truth_reference.csv", dest / "known_truth.csv",
                ["peak", "model", "seed"])
    compare_csv(root / "figures/rush_errors.csv", dest / "figures/rush_errors.csv",
                ["period", "model", "metric"])
    compare_csv(root / "figures/hourly_difference.csv", dest / "figures/hourly_difference.csv",
                ["workingday", "hour"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="new directory for replay logs and results")
    args = parser.parse_args()
    if args.output is None:
        dest = Path(tempfile.mkdtemp(prefix="bike-replay-", dir=Path.cwd()))
    else:
        dest = args.output.resolve()
        dest.mkdir(parents=True, exist_ok=False)
    print(f"Replication directory: {dest}", flush=True)
    for name in ("bike.py", "run.py", "protocol.json"):
        shutil.copy2(SOURCE / name, dest / name)
    for name in ("data", "supplementary"):
        shutil.copytree(SOURCE / name, dest / name)
    env = dict(os.environ, PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    for log, command in [("checks", ["bike.py"]), ("experiment", ["run.py", "test"]),
                         ("supplement", ["supplementary/supp_val.py"])]:
        print(f"Running {' '.join(command)}", flush=True)
        with (dest / f"{log}.log").open("w", encoding="utf-8") as stream:
            subprocess.run([sys.executable, *command], cwd=dest, env=env,
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
    for name in ("val.md", "final/test.md", "supp_val.md"):
        archived, replayed = [comparable((root / "results" / name).read_text(encoding="utf-8"))
                              for root in (SOURCE, dest)]
        if archived != replayed:
            diff = difflib.unified_diff(archived, replayed, fromfile="archive", tofile="replay")
            (dest / "comparison.diff").write_text("\n".join(diff), encoding="utf-8")
            raise SystemExit(f"Difference in {name}. See {dest / 'comparison.diff'}")
        print(f"Verified {name}", flush=True)
    check_diagnostics(dest, env)
    print("Replication complete.", flush=True)


if __name__ == "__main__":
    main()
