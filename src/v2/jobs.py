"""Resumable, failure-tolerant parallel job runner for the v2 experiments.

Every job writes its result to ``<jobs_dir>/<key>.json`` as soon as it finishes
(atomic rename), jobs whose file exists are skipped, and an exception is
recorded in the job's file instead of stopping the run.
"""

from __future__ import annotations

import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd


def _to_json(o):
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def _run_one(fn: Callable[[dict], list[dict] | dict], spec: dict, path: str) -> str:
    t0 = time.perf_counter()
    try:
        res = fn(spec)
        rows = res if isinstance(res, list) else [res]
        for r in rows:
            r.setdefault("Error", "")
    except Exception as exc:  # recorded, never raised
        rows = [dict(spec, Error=f"{type(exc).__name__}: {exc}", Traceback=traceback.format_exc()[-3000:])]
    for r in rows:
        r.setdefault("Job_Wall_s", time.perf_counter() - t0)
    p = Path(path)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, default=_to_json))
    tmp.replace(p)
    return p.name


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 4)


def run_jobs(fn: Callable[[dict], list[dict] | dict], specs: list[dict], key: Callable[[dict], str],
             jobs_dir: Path, workers: int | None = None, log=print, declared: Iterable[str] | None = None,
             labels: Iterable[str] = ()) -> pd.DataFrame:
    """Run ``fn`` on every spec not yet done; return all rows (done earlier or now).

    Cache safety: each job file is named ``<key>__<cache_tag>.json`` where the tag hashes the
    calibration file, the src/v2 code and the full spec, so a rerun never reuses rows from
    another configuration. If ``declared`` is given, every spec is first checked against the
    calibration (``setups.verify_spec``); an undeclared difference raises before any job runs.
    """
    from .setups import cache_tag, script_hash, verify_spec
    sh = script_hash(fn)
    if declared is not None:
        for s in specs:
            verify_spec(s, tuple(declared), labels=tuple(labels))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    jobs_dir.mkdir(parents=True, exist_ok=True)
    paths = {key(s): jobs_dir / f"{key(s)}__{cache_tag(s, sh)}.json" for s in specs}
    if len(paths) != len(specs):
        raise ValueError("job keys are not unique")
    todo = [s for s in specs if not paths[key(s)].exists()]
    t0 = time.perf_counter()
    log(f"{len(specs)} jobs, {len(todo)} to run", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=workers or default_workers()) as ex:
            futs = [ex.submit(_run_one, fn, s, str(paths[key(s)])) for s in todo]
            for i, f in enumerate(as_completed(futs), 1):
                f.result()
                if i % 20 == 0 or i == len(futs):
                    log(f"  {i}/{len(futs)} ({time.perf_counter() - t0:.0f}s)", flush=True)
    rows = []
    for s in specs:
        if paths[key(s)].exists():
            rows.extend(json.loads(paths[key(s)].read_text()))
    return pd.DataFrame(rows)
