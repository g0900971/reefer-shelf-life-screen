"""Gurobi environment start-up with retries (WLS token requests occasionally fail)."""

from __future__ import annotations

import os
import time

import gurobipy as gp


def start_env(output_flag: int = 0, max_attempts: int = 6) -> gp.Env:
    """Start a Gurobi environment, retrying transient licence-server failures.

    If the configured licence has expired, the default licence lookup is tried.
    """
    last: Exception | None = None
    for attempt in range(max_attempts):
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", output_flag)
        try:
            env.start()
            return env
        except gp.GurobiError as exc:
            env.dispose()
            last = exc
            if "expired" in str(exc).lower():
                os.environ.pop("GRB_LICENSE_FILE", None)
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"could not start Gurobi: {last}")
