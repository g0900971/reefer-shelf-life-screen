#!/usr/bin/env python3
"""R3 Part C: screen audit with truly failing policies present.

Cells come from results/v2/r3_map/summary/partC_cells.csv:
- "marginal_fail": the least-cost near-acceptable short-list policy fails truth marginally
  (ES just above Gamma or breach just above beta). In every selected cell NO acceptable policy exists,
  so no passing alternative competes (see run_v2_r4_screen.py for winner's-curse cells). Pooled rates
  in pooled.csv use all runs as the denominator; r4_screen/r3_recomputed.csv gives the false-approval
  rate among runs that actually selected a failing policy;
- "marginal_pass": the least-cost near-acceptable policy passes truth marginally.

Each cell runs the full short-list screen 50 times. Each replication has fresh training,
screening and confirmation draws (replicate 1..50); the truth population is fixed and equals
the map's. The screen is as prespecified: pooled gate on 5x200 screening folds, selection =
least screening cost with service LCB >= 0.955, then a one-shot pooled confirmation on 5x200
fresh folds.

Per replication the script records the verdict, the stage and the selected policy, and whether
that policy truly passes (truth service >= 0.95, ES <= Gamma, breach <= beta, on the cell's own
deadline).

Writes results/v2/r3_screen_audit/{rows.csv, per_cell.csv, pooled.csv, run_config.json}.
Usage: python experiments/run_v2_r3_screen_audit.py [--reps 50] [--workers 12]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import beta as beta_dist  # noqa: E402

from src.v2.jobs import run_jobs  # noqa: E402
from src.v2.setups import (BASE, assert_base_matches_calibration, build, spec_of,  # noqa: E402
                           write_run_config)
from src.v2.shortlist import shortlist_screen  # noqa: E402

OUT = PROJECT_ROOT / "results" / "v2" / "r3_screen_audit"
CELLS = PROJECT_ROOT / "results" / "v2" / "r3_map" / "summary" / "partC_cells.csv"
DECLARED = ("headway_rule", "headway", "origin_headway", "origin_roll_p_normal", "origin_roll_p_congested",
            "ratio", "remaining", "deadline_rule")
LABELS = ("cell", "cell_class")


def cell_spec(row: pd.Series) -> dict:
    """Job spec of a map cell (L fixed at 30 d; the cap is reached through R = (720 - cap) / 24)."""
    h = str(row.h)
    hk = (dict(headway_rule=f"per_leg_{h.split('_')[1]}") if h.startswith("leg_")
          else dict(headway_rule="fixed", headway=float(h), origin_headway=float(h)))
    remaining = (24.0 * BASE["shelf_life_days"] - float(row.Cap)) / 24.0
    return spec_of(corridor=row.Corridor, ratio=float(row.r), remaining=remaining,
                   origin_roll_p_normal=float(row.po) * BASE["roll_p_normal"],
                   origin_roll_p_congested=float(row.po) * BASE["roll_p_congested"],
                   deadline_rule="contract" if row.Deadline == "buyer" else "route_own", **hk)


def job(spec: dict) -> dict:
    ci, product, econ, _ = build(spec)
    res = shortlist_screen(ci, product, econ, spec["margin"], spec["gate_seed"], spec["n_boot"])
    r = res.record
    return dict(cell=spec["cell"], cell_class=spec["cell_class"], replicate=spec["replicate"],
                Corridor=spec["corridor"], Verdict=res.verdict, Stage=res.stage, Policy=r.get("Policy"),
                Route=r.get("Route"), Cooling=r.get("Cooling"), Allowance_h=r.get("Allowance_h"),
                truth_service=r.get("truth_service"), truth_breach=r.get("truth_breach"), truth_es=r.get("truth_es"),
                truth_pass=bool(r.get("truth_pass", False)),
                Confirm_passed=r.get("Confirm_passed"), Screen_pass_margin=r.get("N_Screen_Pass_Margin"))


def cp_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval for k successes in n."""
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta_dist.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - a, k + 1, n - k))
    return lo, hi


def summarise(d: pd.DataFrame) -> dict:
    sel_fail = d[~d.truth_pass & d.Policy.notna()]
    fa = sel_fail[sel_fail.Verdict == "deploy"]
    sel_pass = d[d.truth_pass]
    fr = sel_pass[sel_pass.Verdict == "reject"]
    lo, hi = cp_interval(len(fa), len(sel_fail)) if len(sel_fail) else (np.nan, np.nan)
    return dict(Reps=len(d), Deploy=int((d.Verdict == "deploy").sum()), Selected_truly_fail=len(sel_fail),
                False_approvals=len(fa), FA_rate_given_failing=(len(fa) / len(sel_fail)) if len(sel_fail) else np.nan,
                FA_CI95=f"[{lo:.3f}, {hi:.3f}]", Selected_truly_pass=len(sel_pass), Rejected_truly_pass=len(fr),
                Reject_stage_screen=int(((d.Verdict == "reject") & (d.Stage == "screen")).sum()),
                Reject_stage_confirmation=int(((d.Verdict == "reject") & (d.Stage == "confirmation")).sum()),
                FR_stage_screen=int((fr.Stage == "screen").sum()), FR_stage_confirmation=int((fr.Stage == "confirmation").sum()))


def main() -> None:
    assert_base_matches_calibration()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    t0 = time.perf_counter()
    cells = pd.read_csv(CELLS)
    specs = []
    for i, row in cells.reset_index(drop=True).iterrows():
        name = f"{row.Class}_{i}_{row.Corridor}"
        for rep in range(1, args.reps + 1):
            specs.append(dict(cell_spec(row), cell=name, cell_class=row.Class, replicate=rep))
    write_run_config(OUT, specs, DECLARED, labels=LABELS, script=Path(__file__).name, reps=args.reps,
                     cells=cells.to_dict(orient="records"),
                     screen="pooled gate 5x200, margin 0.955, one-shot 5x200 confirmation; fresh roles per replicate; "
                            "truth = map truth (role truth index 0, n = BASE n_truth)")
    df = run_jobs(job, specs, lambda s: f"{s['cell']}_r{s['replicate']}", OUT / "jobs", args.workers,
                  declared=DECLARED, labels=LABELS)
    df.to_csv(OUT / "rows.csv", index=False)
    per = pd.DataFrame([dict(cell=k[0], cell_class=k[1], **summarise(g))
                        for k, g in df.groupby(["cell", "cell_class"])])
    per = per.merge(cells.reset_index(drop=True).assign(
        cell=lambda d: [f"{c}_{i}_{k}" for i, (c, k) in enumerate(zip(d.Class, d.Corridor))])[
        ["cell", "h", "po", "r", "Cap", "Deadline", "Route", "Cooling", "Breach", "ES"]], on="cell")
    per.to_csv(OUT / "per_cell.csv", index=False)
    pooled = pd.DataFrame([dict(cell_class=k, **summarise(g)) for k, g in df.groupby("cell_class")]
                          + [dict(cell_class="all", **summarise(df))])
    pooled.to_csv(OUT / "pooled.csv", index=False)
    pd.set_option("display.width", 260)
    print(per.round(3).to_string(index=False))
    print(pooled.to_string(index=False))
    print(f"wall {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
