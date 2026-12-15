"""Shared tiny-instance fixtures for the v2 tests."""

from __future__ import annotations

import numpy as np

from src.v2.network import RouteSpec
from src.v2.products import Economics, Product
from src.v2.routes import RouteModel, Support

HEADWAY = 24.0   # short headway keeps every loss piece reachable in the tiny support


def tiny_product(ratio: float = 0.73, cap_h: float = 120.0, value: float = 1000.0) -> Product:
    """A product whose cap is reachable inside the tiny support."""
    shelf = 200.0
    return Product(key="toy", name="toy", t_std_c=10.0, t_int_c=6.0, t_floor_c=5.0,
                   shelf_life_h=shelf, ratio=ratio, remaining_days=(shelf - cap_h) / 24.0,
                   value_usd=value, sources={})


def tiny_econ(**kw) -> Economics:
    base = dict(freight_usd=100.0, allowance_price_per_step=10.0, allowance_max_steps=4,
                y_ref_h=5.0, gamma_h=6.0)
    base.update(kw)
    return Economics(**base)


def tiny_hub_route(headway: float = HEADWAY, mct: float = 4.0, metric: str = "total") -> RouteModel:
    """Hub route with short stages: H = h0 + A x, coordinates (o, f, dep, on, d, M)."""
    spec = RouteSpec("toy-hub", "T", "O", "D", "H", ("O-H", "H-D"), "test")
    A = np.array([[1, 0, 0, 0, 0, 0],
                  [0, 1, 0, 0, 0, 0],
                  [-1, -1, 1, 0, 0, headway],
                  [0, 0, 0, 1, 0, 0],
                  [0, 0, 0, 0, 1, 0]], float)
    return RouteModel(spec=spec, coord_names=("orig_dev", "feeder_dev", "dep_dev", "onward_dev", "dest_dev", "M"),
                      stage_names=("origin_dwell", "feeder", "hub_dwell", "onward", "dest_dwell"),
                      h0=np.array([10.0, 20.0, 12.0, 30.0, 10.0]), A=A,
                      post=np.array([False, False, True, True, True]),
                      signal=np.array([1, 1, 0, 0, 0, 0], float),
                      weights=np.array([1, 1, 1, 1, 1, headway], float),
                      m_index=5, hub_stage=2, mct=mct, nominal_sources=("",) * 5, metric=metric)


def tiny_direct_route() -> RouteModel:
    spec = RouteSpec("toy-direct", "T", "O", "D", None, ("O-D",), "test")
    return RouteModel(spec=spec, coord_names=("orig_dev", "sail_dev", "dest_dev"),
                      stage_names=("origin_dwell", "sail", "dest_dwell"),
                      h0=np.array([10.0, 60.0, 10.0]), A=np.eye(3), post=np.zeros(3, bool),
                      signal=np.zeros(3), weights=np.ones(3), m_index=None, hub_stage=None, mct=4.0,
                      nominal_sources=("",) * 3)


def tiny_hub_support() -> Support:
    return Support(lo=np.array([-4.0, -6.0, -5.0, -6.0, -4.0, 0.0]),
                   hi=np.array([10.0, 12.0, 8.0, 15.0, 9.0, 2.0]))


def tiny_direct_support() -> Support:
    return Support(lo=np.array([-4.0, -8.0, -4.0]), hi=np.array([12.0, 40.0, 10.0]))
