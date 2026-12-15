#!/usr/bin/env python3
"""R5 A2 (rerun of r4 item 5b with 1,000 replications and deterministic seeding): power curves of the screen's pooled gates on fixed policies.

Base policy: C2-direct at 6 C (r 0.73) under the calibration, on a 100,000-scenario truth population.
Its damage and elapsed distributions are kept, and the requirement's threshold is moved so the TRUE
value hits each target:
- ES: the cap is set (bisection, 0.01 SEH) so true ES = t x Gamma, t in {0.6, 0.7, ..., 1.3};
- breach: the cap is set at the quantile with true breach = t x beta, t in {0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5};
- service: the deadline is set at the quantile with true service in {0.93, 0.94, ..., 0.98}.

For n in {250, 1000, 4000}, 1,000 samples of n scenarios are drawn i.i.d. from the population and the
gate is applied:
- ES: bootstrap UCB (2,000 resamples) <= Gamma;
- breach: Clopper-Pearson upper bound <= beta;
- service: Clopper-Pearson lower bound >= 0.95 (the gate), and >= 0.955 (the selection margin).
Each pass probability is reported with an exact 95% interval.

Writes results/v2/r5_gate_power/{power.csv, run_config.json}.
"""

from __future__ import annotations

import argparse
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import beta as beta_dist  # noqa: E402

from src.v2.gates import cp_lower, cp_upper, es_bootstrap_ucb  # noqa: E402
from src.v2.jobs import run_jobs  # noqa: E402
from src.v2.policy import es_alpha, evaluate  # noqa: E402
from src.v2.r2 import corridor_samples, network_draw, policy_of  # noqa: E402
from src.v2.setups import (BASE, assert_base_matches_calibration, make_econ, make_params, make_product,  # noqa: E402
                           spec_of, write_run_config)

OUT = PROJECT_ROOT / "results" / "v2" / "r5_gate_power"
ES_T = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3)
BR_T = (0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5)
SV_T = (0.93, 0.94, 0.95, 0.96, 0.97, 0.98)
NS = (250, 1000, 4000)
REPS = 1000


def population() -> tuple[np.ndarray, np.ndarray]:
    spec = spec_of()
    params, econ, product = make_params(spec), make_econ(spec), make_product(spec)
    draw = network_draw(params, spec["seed"], spec["n_truth"])
    s = corridor_samples("C2", params, spec["seed"], draw)["C2-direct"]
    o = evaluate(s.model, policy_of(s.model, "int"), s.X, product, econ)
    return np.sort(o.z), o.elapsed


def cap_for_es(z: np.ndarray, target: float, alpha: float) -> float:
    lo, hi = float(z.min()) - 1.0, float(z.max())
    while hi - lo > 0.01:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if es_alpha(np.maximum(z - mid, 0), alpha) > target else (lo, mid)
    return 0.5 * (lo + hi)


def job(spec: dict) -> dict:
    econ = make_econ(BASE)
    z, el = population()
    # deterministic seed: (fixed base, requirement index, target in thousandths, n)
    rng = np.random.default_rng([20261123, ("es", "breach", "service").index(spec["req"]),
                                 int(round(spec["t"] * 1000)), int(spec["n_s"])])
    n = spec["n_s"]
    if spec["req"] == "es":
        cap = cap_for_es(z, spec["t"] * econ.gamma_h, econ.alpha)
        excess = np.maximum(z - cap, 0.0)
        true = es_alpha(excess, econ.alpha)
        passes = [es_bootstrap_ucb(excess[rng.integers(0, len(z), n)], 2000, rng, econ.alpha) <= econ.gamma_h + 1e-9
                  for _ in range(REPS)]
        extra = {}
    elif spec["req"] == "breach":
        target = spec["t"] * econ.beta
        cap = float(np.quantile(z, 1 - target))
        b = z > cap
        true = float(b.mean())
        passes = [cp_upper(int(b[rng.integers(0, len(z), n)].sum()), n) <= econ.beta + 1e-9 for _ in range(REPS)]
        extra = {}
    else:
        D = float(np.quantile(el, spec["t"]))
        ok = el <= D
        true = float(ok.mean())
        ks = [int(ok[rng.integers(0, len(el), n)].sum()) for _ in range(REPS)]
        passes = [cp_lower(k, n) >= econ.service - 1e-9 for k in ks]
        extra = dict(P_pass_margin_0955=float(np.mean([cp_lower(k, n) >= 0.955 for k in ks])))
    k = int(np.sum(passes))
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, REPS - k + 1))
    hi = 1.0 if k == REPS else float(beta_dist.ppf(0.975, k + 1, REPS - k))
    return dict(Requirement=spec["req"], Target_multiple=spec["t"], True_value=true, n=n, Reps=REPS,
                P_pass=k / REPS, CI_lo=lo, CI_hi=hi, **extra)


def main() -> None:
    assert_base_matches_calibration()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    t0 = time.perf_counter()
    specs = ([dict(req="es", t=t, n_s=n) for t in ES_T for n in NS] + [dict(req="breach", t=t, n_s=n) for t in BR_T
             for n in NS] + [dict(req="service", t=t, n_s=n) for t in SV_T for n in NS])
    write_run_config(OUT, [BASE], (), script=Path(__file__).name, policy="C2-direct int, calibration base",
                     es_targets=ES_T, breach_targets=BR_T, service_targets=SV_T, ns=NS, reps=REPS)
    df = run_jobs(job, specs, lambda s: f"{s['req']}_{s['t']:g}_{s['n_s']}", OUT / "jobs", args.workers)
    df.to_csv(OUT / "power.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.pivot_table(index=["Requirement", "Target_multiple"], columns="n", values="P_pass").round(3).to_string())
    print(f"wall {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
