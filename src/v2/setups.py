"""Base configuration of the v2 experiments, read from the ONE instance calibration file.

Single source of truth: every instance parameter of the experiments (delay
model, rollover mode, product, economics, deadline rule) is read from
``data_v2/calibration.csv``. ``BASE`` is derived from that file; there is no
second hard-coded copy. Only run controls (seeds, sample sizes, the screen
margin) live here.

Guard: :func:`verify_spec` rebuilds the calibration table from the objects a
job spec actually resolves to and compares it row by row with the CSV. Any
difference that is not an explicitly *declared* override raises
:class:`CalibrationMismatch`. Every experiment script calls it (through
:func:`write_run_config` or :func:`assert_base_matches_calibration`) before
running and logs the resolved configuration.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import math
import platform
import subprocess
from dataclasses import asdict, fields, replace
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from . import network as nw
from . import sources as src
from .calibration import DelayParams, calibration_table
from .instance import CorridorInstance, RoleSizes, build_corridor, corridor_by_id, draw_roles
from .products import Economics, Product, banana, dragon_fruit, product_table

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CALIBRATION_CSV = PROJECT_ROOT / "data_v2" / "calibration.csv"

# Run controls only (not instance parameters): prespecified before any result was seen.
RUN_CONTROLS: dict = dict(seed=20261116, gate_seed=7, margin=0.955, product="dragon_fruit", route_set="all",
                          n_truth=100_000, n_boot=2_000, replicate=0)
# keys a job spec may carry besides instance parameters (identify the job, not the instance)
RUN_KEYS = frozenset(RUN_CONTROLS) | {"corridor"}

CORRIDOR_IDS = ("C1", "C2", "C3", "C4", "C5")

PRODUCT_SETTINGS = {  # E2 cells
    "dragon_0.60": dict(product="dragon_fruit", ratio=0.60),
    "dragon_0.73": dict(product="dragon_fruit", ratio=0.73),
    "dragon_0.86": dict(product="dragon_fruit", ratio=0.86),
    "banana": dict(product="banana"),
}

DELAY_FIELDS = tuple(f.name for f in fields(DelayParams))
# spec key -> calibration rows it (and its derived rows) controls; {p} = product key
SPEC_ROWS: dict[str, tuple[str, ...]] = {
    "ratio": ("{p}.ratio_kint_kstd",),
    "remaining": ("{p}.remaining_days_on_receipt", "{p}.cap"),
    "shelf_life_days": ("{p}.shelf_life_L", "{p}.cap"),
    "value": ("{p}.value_V", "{p}.pi_z"),
    "allow_max": ("econ.allowance_max_steps",),
    "allow_price": ("econ.allowance_price_per_step",),
    "gamma_h": ("econ.gamma_h",),
    "beta": ("econ.beta",),
    "service": ("econ.service",),
    "cool_int": ("econ.cool_int_override", "{p}.cool_int_per_day"),
    "deadline_rule": ("econ.deadline_rule",),
    "deadline_slack_h": ("econ.deadline_slack_h",),
    "deadline_percentile": ("econ.deadline_percentile",),
    "trigger_timing": ("econ.trigger_timing",),
    "hub_freight_delta_usd": ("econ.hub_freight_delta_usd",),
    **{f: (f"delay.{f}",) for f in DELAY_FIELDS},
}


class CalibrationMismatch(AssertionError):
    """The configuration an experiment would run differs from data_v2/calibration.csv."""


# --------------------------------------------------------------------------- calibration file
def calibration_frame(params: DelayParams, econ: Economics, main: Product | None = None,
                      second: Product | None = None) -> pd.DataFrame:
    """The calibration table exactly as written to data_v2/calibration.csv."""
    main = dragon_fruit() if main is None else main
    second = banana() if second is None else second
    prod = pd.DataFrame(product_table(main, econ) + product_table(second, econ)[:10])
    prod["Assumed"] = prod.Source.map(lambda s: src.is_assumed(str(s)))
    net_rows = [dict(Parameter="network.speed_kn", Value=nw.SPEED_KN, Source=nw.SPEED_SOURCE, Assumed=True),
                dict(Parameter="network.port_call_h", Value=nw.PORT_CALL_H, Source=nw.PORT_CALL_SOURCE,
                     Assumed=src.is_assumed(nw.PORT_CALL_SOURCE)),
                dict(Parameter="network.max_detour_ratio", Value=nw.MAX_DETOUR_RATIO, Source=nw.DETOUR_SOURCE,
                     Assumed=True)]
    net_rows.append(dict(Parameter="network.service_count_rule", Value="v4", Source=nw.SERVICE_COUNT_RULE,
                         Assumed=True))
    net_rows.append(dict(Parameter="network.week_h", Value=float(nw.WEEK_H), Source="structural: 7 x 24 h",
                         Assumed=False))
    net_rows.append(dict(Parameter="network.hubs", Value="|".join(nw.HUBS), Source="candidate hub set (structural)",
                         Assumed=True))
    for code, port in sorted(nw.PORTS.items()):
        net_rows.append(dict(Parameter=f"port.{code}", Value=f"{port.region}|{port.role}|{port.lat:.3f}|{port.lon:.3f}",
                             Source="region (CPPI grouping) | role | approximate terminal position [D]", Assumed=True))
    return pd.concat([pd.DataFrame(net_rows), pd.DataFrame(leg_rows()), calibration_table(params), prod],
                     ignore_index=True)


def leg_rows() -> list[dict]:
    """Per-leg calibration rows: published transit, nominal hours and the two weekly-service counts."""
    rows = []
    for leg_id, leg in nw.LEGS.items():
        hours, how = leg.nominal_hours()
        rows += [
            dict(Parameter=f"leg.{leg_id}.published_transit_h",
                 Value="" if leg.published_transit_h is None else float(leg.published_transit_h),
                 Source=leg.published_source or "none published: distance / 14 kn + port calls (see nominal_h)",
                 Assumed=leg.published_transit_h is None or src.is_assumed(leg.published_source)),
            dict(Parameter=f"leg.{leg_id}.nominal_h", Value=round(float(hours), 4), Source=f"derived: {how}",
                 Assumed=True),
            dict(Parameter=f"leg.{leg_id}.intermediate_calls", Value="|".join(leg.intermediate_calls) or "none",
                 Source=leg.service_source, Assumed=src.is_assumed(leg.service_source)),
            dict(Parameter=f"leg.{leg_id}.services_same_carrier", Value=int(leg.services_same),
                 Source=src.assumed(f"rule network.service_count_rule; {leg.services_note}"), Assumed=True),
            dict(Parameter=f"leg.{leg_id}.services_all", Value=int(leg.services_all),
                 Source=src.assumed(f"rule network.service_count_rule; {leg.services_note}"), Assumed=True),
        ]
    return rows


def _as_csv_strings(df: pd.DataFrame) -> dict[str, str]:
    """Parameter -> Value exactly as the CSV round trip renders it."""
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    back = pd.read_csv(buf, dtype=str, keep_default_na=False)
    return dict(zip(back.Parameter, back.Value))


@lru_cache(maxsize=4)
def _load(path: str, mtime: float) -> tuple[tuple[str, str], ...]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if df.Parameter.duplicated().any():
        raise CalibrationMismatch(f"duplicate parameters in {path}: {df.Parameter[df.Parameter.duplicated()].tolist()}")
    return tuple(zip(df.Parameter, df.Value))


def load_calibration(path: Path = CALIBRATION_CSV) -> dict[str, str]:
    """Parameter -> Value (string) of the calibration file."""
    return dict(_load(str(path), Path(path).stat().st_mtime))


def calibration_hash(path: Path = CALIBRATION_CSV) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def _parse(text: str, default):
    if isinstance(default, bool):
        if text not in ("True", "False"):
            raise CalibrationMismatch(f"not a boolean: {text!r}")
        return text == "True"
    if isinstance(default, int):
        return int(float(text))
    if isinstance(default, float):
        return float(text)
    if isinstance(default, tuple):
        return ast.literal_eval(text)
    return text


def delay_params_from_calibration(cal: dict[str, str]) -> DelayParams:
    """DelayParams with EVERY field read from the calibration (missing row -> error)."""
    defaults = DelayParams()
    kw = {}
    for f in DELAY_FIELDS:
        key = f"delay.{f}"
        if key not in cal:
            raise CalibrationMismatch(f"{key} missing from the calibration file")
        kw[f] = _parse(cal[key], getattr(defaults, f))
    return DelayParams(**kw)


def base_spec(cal: dict[str, str] | None = None) -> dict:
    """The base job spec: run controls + every instance parameter read from the calibration."""
    cal = load_calibration() if cal is None else cal
    spec = dict(RUN_CONTROLS)
    spec.update(asdict(delay_params_from_calibration(cal)))
    spec.update(ratio=float(cal["dragon_fruit.ratio_kint_kstd"]),
                remaining=float(cal["dragon_fruit.remaining_days_on_receipt"]),
                shelf_life_days=float(cal["dragon_fruit.shelf_life_L"]) / 24.0,
                allow_max=int(float(cal["econ.allowance_max_steps"])),
                deadline_rule=cal["econ.deadline_rule"],
                deadline_slack_h=float(cal["econ.deadline_slack_h"]),
                deadline_percentile=float(cal["econ.deadline_percentile"]),
                trigger_timing=cal["econ.trigger_timing"],
                hub_freight_delta_usd=float(cal["econ.hub_freight_delta_usd"]))
    return spec


def _base_or_none() -> dict:
    try:
        return base_spec()
    except (CalibrationMismatch, KeyError, ValueError, FileNotFoundError) as exc:  # surfaced by verify_spec / tests
        return dict(RUN_CONTROLS, _calibration_error=f"{type(exc).__name__}: {exc}")


BASE: dict = _base_or_none()


# --------------------------------------------------------------------------- spec -> objects
def make_product(spec: dict) -> Product:
    if spec["product"] == "banana":
        if spec.get("shelf_life_days") not in (None, BASE.get("shelf_life_days")):
            raise ValueError("banana green life is fixed by its model; shelf_life_days cannot be varied")
        p = banana(remaining_days=spec["remaining"])
    else:
        p = dragon_fruit(ratio=spec["ratio"], remaining_days=spec["remaining"],
                         shelf_life_days=spec.get("shelf_life_days", 30.0))
    if spec.get("value") is not None:
        p = replace(p, value_usd=float(spec["value"]))
    return p


def make_econ(spec: dict) -> Economics:
    kw = dict(allowance_max_steps=spec["allow_max"])
    for key, field in (("gamma_h", "gamma_h"), ("beta", "beta"), ("service", "service"),
                       ("allow_price", "allowance_price_per_step"), ("cool_int", "cool_int_override"),
                       ("deadline_rule", "deadline_rule"), ("deadline_slack_h", "deadline_slack_h"),
                       ("deadline_percentile", "deadline_percentile"), ("trigger_timing", "trigger_timing"),
                       ("hub_freight_delta_usd", "hub_freight_delta_usd")):
        if spec.get(key) is not None:
            kw[field] = spec[key]
    return Economics(**kw)


def make_params(spec: dict, **over) -> DelayParams:
    """Delay parameters: the calibration file, overridden by delay fields present in ``spec`` and ``over``."""
    base = delay_params_from_calibration(load_calibration())
    kw = {f: spec[f] for f in DELAY_FIELDS if f in spec}
    kw.update(over)
    if isinstance(kw.get("dest_dwell_planned"), list):  # JSON round trip of a logged spec
        kw["dest_dwell_planned"] = tuple(tuple(x) for x in kw["dest_dwell_planned"])
    return replace(base, **kw)


def build(spec: dict) -> tuple[CorridorInstance, Product, Economics, DelayParams]:
    """Corridor instance, product, economics and delay parameters of a job spec."""
    params = make_params(spec)
    econ = make_econ(spec)
    product = make_product(spec)
    roles = draw_roles(params, spec["seed"], RoleSizes(n_truth=spec["n_truth"]), replicate=spec.get("replicate", 0))
    ci = build_corridor(corridor_by_id(spec["corridor"]), params, roles, spec["seed"], econ.deadline_percentile,
                        route_set=spec.get("route_set", "all"), deadline_rule=econ.deadline_rule,
                        deadline_slack_h=econ.deadline_slack_h)
    return ci, product, econ, params


def spec_of(**over) -> dict:
    s = dict(BASE)
    s.update(over)
    return s


# --------------------------------------------------------------------------- the guard
def resolved_table(spec: dict) -> dict[str, str]:
    """Calibration rows (Parameter -> CSV string) of the objects ``spec`` resolves to."""
    params, econ, product = make_params(spec), make_econ(spec), make_product(spec)
    rows = calibration_frame(params, econ, product if product.key == "dragon_fruit" else dragon_fruit(),
                             product if product.key == "banana" else banana())
    out = _as_csv_strings(rows)
    other = "banana" if product.key == "dragon_fruit" else "dragon_fruit"
    return {k: v for k, v in out.items() if not k.startswith(other + ".")}


def _same(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        fa, fb = float(a), float(b)
    except ValueError:
        return False
    return math.isclose(fa, fb, rel_tol=1e-9, abs_tol=1e-12)


def declared_rows(spec: dict, declared: Iterable[str]) -> set[str]:
    """Calibration rows a set of declared spec-key overrides is allowed to change."""
    rows: set[str] = set()
    for key in declared:
        if key not in SPEC_ROWS:
            raise CalibrationMismatch(f"unknown declared override {key!r}")
        rows.update(r.format(p=spec.get("product", "dragon_fruit")) for r in SPEC_ROWS[key])
    return rows


def calibration_diff(spec: dict, path: Path = CALIBRATION_CSV) -> dict[str, tuple[str, str]]:
    """Rows where the resolved configuration differs from the file: {row: (file, resolved)}."""
    cal = load_calibration(path)
    res = resolved_table(spec)
    diff = {}
    for k, v in res.items():
        if k not in cal:
            diff[k] = ("<missing>", v)
        elif not _same(cal[k], v):
            diff[k] = (cal[k], v)
    return diff


def verify_spec(spec: dict, declared: Iterable[str] = (), path: Path = CALIBRATION_CSV,
                labels: Iterable[str] = ()) -> dict[str, tuple[str, str]]:
    """Fail loudly unless ``spec`` equals the calibration file up to the DECLARED overrides.

    Returns:
        The declared differences {row: (file value, run value)} for logging.

    Raises:
        CalibrationMismatch: on any undeclared difference.
    """
    if "_calibration_error" in spec:
        raise CalibrationMismatch(spec["_calibration_error"])
    unknown = sorted(set(spec) - set(SPEC_ROWS) - RUN_KEYS - set(labels))
    if unknown:
        raise CalibrationMismatch(f"unknown spec keys {unknown}: neither instance parameters, run controls nor "
                                  "declared labels (a typo would otherwise be silently ignored)")
    spec = {**BASE, **spec}   # keys a hand-built spec omits resolve to the calibration
    allowed = declared_rows(spec, declared)
    diff = calibration_diff(spec, path)
    bad = {k: v for k, v in diff.items() if k not in allowed}
    if bad:
        lines = "; ".join(f"{k}: file={a!r} run={b!r}" for k, (a, b) in sorted(bad.items()))
        raise CalibrationMismatch(f"configuration differs from {path} on undeclared parameters: {lines}")
    return diff


def assert_base_matches_calibration() -> None:
    """Start-of-script guard: BASE must equal data_v2/calibration.csv exactly."""
    verify_spec(BASE)


@lru_cache(maxsize=1)
def code_hash() -> str:
    """Content hash of src/v2/*.py."""
    h = hashlib.sha256()
    for f in sorted((PROJECT_ROOT / "src" / "v2").glob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def script_hash(fn) -> str:
    """Hash of the source FILE that defines ``fn`` (the experiment script: its constants and the job function)."""
    import inspect
    try:
        path = inspect.getsourcefile(fn)
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16] if path else "nosource"
    except TypeError:
        return "nosource"


def cache_tag(spec: dict, script: str = "") -> str:
    """Job-cache key suffix: calibration hash + src/v2 code hash + script hash + the full job spec.

    A cached job is reused only if the instance file, the code, the experiment script (constants and
    job function) and every spec entry are identical.
    """
    blob = json.dumps(dict(cal=calibration_hash(), code=code_hash(), script=script, spec=spec), sort_keys=True,
                      default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def code_version() -> dict:
    """git HEAD and a content hash of src/v2 (the tree is usually dirty during a revision)."""
    h = hashlib.sha256()
    for f in sorted((PROJECT_ROOT / "src" / "v2").glob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception:  # pragma: no cover - git unavailable
        head = "unknown"
    return dict(git_head=head, src_v2_sha256=h.hexdigest()[:16])


def write_run_config(out_dir: Path, specs: list[dict], declared: Iterable[str] = (), labels: Iterable[str] = (),
                     **extra) -> dict:
    """Verify BASE and every job spec against the calibration, then log the configuration.

    ``declared`` lists the spec keys the experiment deliberately varies; every
    other parameter must equal the calibration file or this raises.
    """
    declared = tuple(declared)
    assert_base_matches_calibration()
    seen: dict[str, set] = {}
    for s in specs:
        for row, (_, b) in verify_spec(s, declared, labels=labels).items():
            seen.setdefault(row, set()).add(b)
    cfg = dict(calibration_file=str(CALIBRATION_CSV.relative_to(PROJECT_ROOT)), calibration_sha256=calibration_hash(),
               base=BASE, declared_overrides=list(declared),
               override_values={k: sorted(v) for k, v in seen.items()}, n_jobs=len(specs),
               code=code_version(), python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
               **extra)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_config.json").write_text(json.dumps(cfg, indent=2, default=str))
    return cfg
