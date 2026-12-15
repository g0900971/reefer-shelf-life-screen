#!/usr/bin/env python3
"""R5 A4: the r4 map groups for exogenous_literal at the 96 h, 120 h and hub-specific buffers.

The r4 map ran exogenous_literal only at the 60 h buffer. This runs the missing groups with the
r4 job function (all waits, origin levels, r, caps, both deadline rules, both freight settings), so
transshipment counts exist for both rollover modes at every buffer.

Writes results/v2/r5_map_exo/{cells.csv.gz, run_config.json}.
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

import run_v2_r4_map as M  # noqa: E402
from src.v2.jobs import run_jobs  # noqa: E402
from src.v2.setups import assert_base_matches_calibration, write_run_config  # noqa: E402

OUT = PROJECT_ROOT / "results" / "v2" / "r5_map_exo"


def group_specs(n: int) -> list[dict]:
    out = []
    for g in M.group_specs(n):
        if g["buffer"] != "B60" and g["roll_mode"] == "calibrated_total":
            g = dict(g, roll_mode="exogenous_literal", group=g["group"].replace("calibrated_total", "exogenous_literal"))
            out.append(g)
    return out


def job(g: dict) -> list[dict]:
    return M.job(g)


def main() -> None:
    assert_base_matches_calibration()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n", type=int, default=100_000)
    args = ap.parse_args()
    t0 = time.perf_counter()
    groups = group_specs(args.n)
    write_run_config(OUT, groups, M.DECLARED, labels=M.LABELS, script=Path(__file__).name, n_truth=args.n,
                     note="exogenous_literal at B96, B120, Bhub; job function of run_v2_r4_map.py", blas_threads=1)
    df = run_jobs(job, groups, lambda s: s["group"].replace("|", "_").replace("=", ""), OUT / "jobs", args.workers,
                  declared=M.DECLARED, labels=M.LABELS)
    df[df.Kind_row == "cell"].dropna(axis=1, how="all").to_csv(OUT / "cells.csv.gz", index=False)
    print(f"{(df.Kind_row == 'cell').sum()} cells, wall {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
