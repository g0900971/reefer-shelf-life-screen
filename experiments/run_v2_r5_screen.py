#!/usr/bin/env python3
"""R5 A3: the screen replication study on the CURRENT code and calibration.

Cells:
- the ten r3 cells (results/v2/r3_map/summary/partC_cells.csv: six marginal-fail, four marginal-pass);
- the three r4 cells (results/v2/r4_screen/cells.csv: transshipment, service-fail, breach-fail).
50 replications each, with fresh training, screening and confirmation draws. The job functions are
those of run_v2_r3_screen_audit.py and run_v2_r4_screen.py; the truth classification is recomputed
on the current instance for every selected policy.

Tabulated with correct denominators per cell and pooled: runs; selections reaching confirmation;
truly failing selections reaching confirmation; deployed; deployed truly failing (false approvals);
deployed truly passing; each with exact 95% intervals.

Writes results/v2/r5_screen/{rows.csv, table.csv, run_config.json}.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import pandas as pd  # noqa: E402
from scipy.stats import beta as beta_dist  # noqa: E402

import run_v2_r3_screen_audit as S3  # noqa: E402
import run_v2_r4_screen as S4  # noqa: E402
from src.v2.jobs import run_jobs  # noqa: E402
from src.v2.setups import assert_base_matches_calibration, write_run_config  # noqa: E402

OUT = PROJECT_ROOT / "results" / "v2" / "r5_screen"
DECLARED = tuple(sorted(set(S3.DECLARED) | set(S4.DECLARED)))
LABELS = ("cell", "cell_class")


def job(spec: dict) -> dict:
    return S4.job(spec)


def ci(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return lo, hi


def table(d: pd.DataFrame) -> dict:
    sel = d[d.Stage != "screen"]
    fail = sel[~sel.truth_pass]
    pas = sel[sel.truth_pass]
    fa, dp = int((fail.Verdict == "deploy").sum()), int((pas.Verdict == "deploy").sum())
    out = dict(Runs=len(d), Selected=len(sel), Selected_fail=len(fail), Selected_pass=len(pas),
               Deployed=int((d.Verdict == "deploy").sum()), False_approvals=fa, Deployed_pass=dp,
               Rejected_screen=int((d.Stage == "screen").sum()),
               Rejected_confirmation=int(((d.Stage == "confirmation") & (d.Verdict == "reject")).sum()))
    out["FA_lo"], out["FA_hi"] = ci(fa, len(fail))
    out["DP_lo"], out["DP_hi"] = ci(dp, len(pas))
    out["Sel_lo"], out["Sel_hi"] = ci(len(sel), len(d))
    return out


def main() -> None:
    assert_base_matches_calibration()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    t0 = time.perf_counter()
    c3 = pd.read_csv(S3.CELLS).reset_index(drop=True)
    c4 = pd.read_csv(PROJECT_ROOT / "results" / "v2" / "r4_screen" / "cells.csv").reset_index(drop=True)
    specs, meta = [], []
    for i, row in c3.iterrows():
        name = f"r3_{row.Class}_{i}_{row.Corridor}"
        meta.append(dict(cell=name, Origin="r3", Class=row.Class, Corridor=row.Corridor, h=row.h, po=row.po, r=row.r,
                         Cap=row.Cap, Deadline=row.Deadline, Freight_delta=0.0, Gamma=24.0))
        specs += [dict(S3.cell_spec(row), cell=name, cell_class=row.Class, replicate=k) for k in range(1, args.reps + 1)]
    for i, row in c4.iterrows():
        name = f"r4_{row.Class}_{i}_{row.Corridor}"
        meta.append(dict(cell=name, Origin="r4", Class=row.Class, Corridor=row.Corridor, h=row.h, po=row.po, r=row.r,
                         Cap=row.Cap, Deadline=row.Deadline, Freight_delta=row.Freight_delta, Gamma=row.Gamma))
        specs += [dict(S4.cell_spec(row), cell=name, cell_class=row.Class, replicate=k) for k in range(1, args.reps + 1)]
    write_run_config(OUT, specs, DECLARED, labels=LABELS, script=Path(__file__).name, reps=args.reps, cells=meta,
                     blas_threads=1)
    df = run_jobs(job, specs, lambda s: f"{s['cell']}_r{s['replicate']}", OUT / "jobs", args.workers,
                  declared=DECLARED, labels=LABELS)
    df.to_csv(OUT / "rows.csv", index=False)
    meta = pd.DataFrame(meta)
    tab = pd.DataFrame([dict(cell=k, **table(g)) for k, g in df.groupby("cell")]).merge(meta, on="cell")
    pooled = pd.DataFrame([dict(cell=f"pooled_{k}", Class=k, **table(g)) for k, g in
                           df.merge(meta[["cell", "Class"]], on="cell").groupby("Class")]
                          + [dict(cell="pooled_all", Class="all", **table(df))])
    pd.concat([tab, pooled]).to_csv(OUT / "table.csv", index=False)
    pd.set_option("display.width", 250)
    print(pd.concat([tab, pooled])[["cell", "Runs", "Selected", "Selected_fail", "Deployed", "False_approvals",
                                    "FA_hi", "Deployed_pass", "Rejected_screen", "Rejected_confirmation"]].to_string())
    print(f"wall {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
