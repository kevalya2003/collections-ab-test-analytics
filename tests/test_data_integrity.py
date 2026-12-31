"""Data integrity and simulation-invariant checks."""

from __future__ import annotations

from data.generate_data import generate_dataset


def test_generator_is_deterministic() -> None:
    a = generate_dataset(n_loans=2_000, seed=7)
    b = generate_dataset(n_loans=2_000, seed=7)
    for name in a:
        assert a[name].equals(b[name]), f"Non-deterministic output in {name}"


def test_funnel_monotonicity_and_keys() -> None:
    tables = generate_dataset(n_loans=3_000, seed=42)
    loans = tables["loans"]
    cycles = tables["loan_cycles"]
    exp = tables["experiment_assignments"]
    out = tables["collection_outcomes"]

    assert loans["loan_id"].is_unique
    assert not cycles.duplicated(["loan_id", "cycle_id"]).any()
    assert exp["loan_id"].is_unique
    assert not out.duplicated(["loan_id", "cycle_id"]).any()

    # Funnel containment: kept_ptp <= ptp <= rpc <= contacted
    assert (out["rpc"] <= out["contacted"]).all()
    assert (out["ptp"] <= out["rpc"]).all()
    assert (out["kept_ptp"] <= out["ptp"]).all()
    # Escalations occur only for contacted Voice AI accounts
    esc = out[out["escalated_to_human"] == 1]
    assert (esc["channel"] == "voice_ai").all()
    assert (esc["contacted"] == 1).all()
    # Experiment enrolls only 1-30 DPD loans
    assert (exp["start_dpd_bucket"] == "1-30").all()
    assert set(exp["enrollment_cycle"].unique()).issubset({5, 6})


def test_cycle_state_continuity() -> None:
    tables = generate_dataset(n_loans=1_500, seed=42)
    cycles = tables["loan_cycles"].sort_values(["loan_id", "cycle_id"])
    cycles["prev_end_dpd"] = cycles.groupby("loan_id")["end_dpd_days"].shift(1)
    check = cycles.dropna(subset=["prev_end_dpd"])
    assert (check["start_dpd_days"] == check["prev_end_dpd"]).all()
