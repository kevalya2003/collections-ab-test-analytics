"""Known-answer unit tests for A/B test statistical helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from collections_analytics.ab_test import (
    _bh_adjust,
    _two_proportion_test,
    check_srm,
    compute_mde_and_power,
)


def test_two_proportion_known_lift() -> None:
    # 500/1000 = 50% vs 560/1000 = 56% -> +6.0 pp lift, strongly significant
    res = _two_proportion_test(500, 1000, 560, 1000)
    assert np.isclose(res["abs_lift"], 0.06, atol=1e-12)
    assert np.isclose(res["rel_lift"], 0.12, atol=1e-12)
    assert res["ci_95_low"] > 0.0
    assert res["p_value_z"] < 0.01
    assert np.isclose(res["p_value_z"], res["p_value_chi2"], atol=1e-6)


def test_srm_detects_severe_imbalance() -> None:
    bad = pd.DataFrame({"variant": ["control_human"] * 5600 + ["treatment_voice_ai"] * 4400})
    assert not check_srm(bad)["srm_passed"]

    good = pd.DataFrame({"variant": ["control_human"] * 5020 + ["treatment_voice_ai"] * 4980})
    assert check_srm(good)["srm_passed"]


def test_bh_fdr_monotonicity() -> None:
    raw = [0.001, 0.02, 0.04, 0.50]
    adj = _bh_adjust(raw)
    assert all(a >= r for a, r in zip(adj, raw))
    assert all(0.0 <= a <= 1.0 for a in adj)
    assert np.isclose(adj[0], 0.004, atol=1e-12)
    assert np.isclose(adj[-1], 0.50, atol=1e-12)


def test_power_increases_with_sample_size() -> None:
    small = compute_mde_and_power(p_ctrl=0.50, n_ctrl=500, n_trt=500, observed_lift=0.04)
    large = compute_mde_and_power(p_ctrl=0.50, n_ctrl=5000, n_trt=5000, observed_lift=0.04)
    assert large["mde_absolute"] < small["mde_absolute"]
    assert large["achieved_power_at_observed_lift"] > small["achieved_power_at_observed_lift"]
