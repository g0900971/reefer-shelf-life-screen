#!/usr/bin/env python3
"""Write the instance-v2 data tables to data_v2/.

    routes.csv          candidate-route table (included or not, and why)
    route_stages.csv    nominal stage hours of every candidate route, with sources
    distances.csv       Pub. 151 vs searoute, >5% flags, distance used
    calibration.csv     every parameter, value and source line (or ASSUMED)
    roll_calibration.csv exogenous / endogenous roll probabilities per hub route
    training_<route>.csv the 30 normal-regime training coordinates per route
    build_config.json   seed and versions

Usage:
    python experiments/build_v2_instance.py --seed 20261116
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.v2 import network as nw  # noqa: E402
from src.v2 import sources as src  # noqa: E402
from src.v2.instance import RoleSizes, build_corridor, draw_roles  # noqa: E402
from src.v2.setups import BASE, calibration_frame, make_econ, make_params  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=20261116)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data_v2"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # the instance values come from data_v2/calibration.csv (single source of truth): this
    # script re-renders that file (sources refreshed from the code) and never resets it to code defaults
    params, econ = make_params(BASE), make_econ(BASE)

    nw.route_table().to_csv(out / "routes.csv", index=False)
    nw.distance_table().to_csv(out / "distances.csv", index=False)

    calibration_frame(params, econ).to_csv(out / "calibration.csv", index=False)

    roles = draw_roles(params, args.seed, RoleSizes(n_truth=1000))
    stage_rows, roll_rows = [], []
    for corr in nw.CORRIDORS:
        ci = build_corridor(corr, params, roles, args.seed, econ.deadline_percentile,
                            deadline_rule=econ.deadline_rule, deadline_slack_h=econ.deadline_slack_h)
        for rid, rd in ci.routes.items():
            m = rd.model
            for name, h, how, post in zip(m.stage_names, m.h0, m.nominal_sources, m.post):
                stage_rows.append(dict(Corridor=corr.corridor_id, Route=rid, Stage=name, Post_Hub=bool(post),
                                       Nominal_h=round(float(h), 2), Source=how))
            stage_rows.append(dict(Corridor=corr.corridor_id, Route=rid, Stage="TOTAL", Post_Hub=None,
                                   Nominal_h=round(m.nominal_total(), 2), Source=f"deadline D = {ci.deadline:.1f} h"))
            if rd.rolls is not None:
                roll_rows.append(dict(Corridor=corr.corridor_id, Route=rid, Mode=params.roll_mode,
                                      **{k: round(v, 5) for k, v in asdict(rd.rolls).items()}))
            pd.DataFrame(rd.train, columns=m.coord_names).to_csv(out / f"training_{rid}.csv", index=False)
    pd.DataFrame(stage_rows).to_csv(out / "route_stages.csv", index=False)
    pd.DataFrame(roll_rows).to_csv(out / "roll_calibration.csv", index=False)
    (out / "build_config.json").write_text(json.dumps(dict(
        seed=args.seed, delay_params=asdict(params), economics=asdict(econ),
        python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__), indent=2, default=str))
    print(f"wrote instance tables to {out}")


if __name__ == "__main__":
    main()
