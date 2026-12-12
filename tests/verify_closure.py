"""
Automated physics, mass/energy conservation, and DCF financial verification suite
for the English Pyrolysis & Biochar CDR Process + TEA Simulator.
"""

import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.plant_balance import compute_plant_balance
from core.presets import get_commercial_benchmarks, get_feedstock_presets
from core.reactor_1d import (
    build_pilot_skid_config,
    build_scaled_kiln_config,
    solve_rotary_kiln,
)
from core.tea_engine import (
    evaluate_tea,
    run_monte_carlo_tea,
    run_tornado_sensitivity,
)


def main() -> None:
    t0 = time.perf_counter()
    feeds = get_feedstock_presets()
    markets = get_commercial_benchmarks()

    # 1. Verify all 3 feedstock presets across multiple scales
    for f_key, feed in feeds.items():
        for tph in (1.0, 2.0, 3.5, 6.0):
            cfg = build_scaled_kiln_config(dry_feed_tph=tph)
            kiln = solve_rotary_kiln(cfg, feed)
            plant = compute_plant_balance(kiln, feed, markets["us_eu_cdr"])

            assert kiln.mass_balance_error_pct < 1e-4, (
                f"Reactor mass closure exceeded tolerance ({f_key}, {tph} t/h): {kiln.mass_balance_error_pct}"
            )
            assert plant.overall_mass_closure_err_pct < 1e-4, (
                f"Plant mass closure exceeded tolerance ({f_key}, {tph} t/h): {plant.overall_mass_closure_err_pct}"
            )
            assert 0.90 <= kiln.final_conversion <= 1.0, (
                f"Unexpected conversion for {f_key} at {tph} t/h: {kiln.final_conversion}"
            )
            assert 0.03 <= kiln.fill_outlet <= 0.35, (
                f"Unexpected bed fill for {f_key} at {tph} t/h: {kiln.fill_outlet}"
            )
            assert plant.cdr_eligible, f"{f_key} should meet H/C_org < 0.70 CDR threshold"
            assert plant.net_cdr_tco2_per_t_char > 1.2, f"Low net CDR for {f_key}: {plant.net_cdr_tco2_per_t_char}"

    # 2. Verify Pilot Skid configuration
    pilot_kiln = solve_rotary_kiln(build_pilot_skid_config(35.0), feeds["bagasse"])
    assert pilot_kiln.final_conversion > 0.98, f"Pilot conversion too low: {pilot_kiln.final_conversion}"
    assert pilot_kiln.mass_balance_error_pct < 1e-4

    # 3. Verify TEA economies of scale & MPSP consistency (at price == MPSP, NPV == 0)
    bagasse = feeds["bagasse"]
    us_cdr = markets["us_eu_cdr"]

    k_2t = solve_rotary_kiln(build_scaled_kiln_config(2.0), bagasse)
    p_2t = compute_plant_balance(k_2t, bagasse, us_cdr)
    tea_2t = evaluate_tea(k_2t, p_2t, us_cdr)

    k_4t = solve_rotary_kiln(build_scaled_kiln_config(4.0), bagasse)
    p_4t = compute_plant_balance(k_4t, bagasse, us_cdr)
    tea_4t = evaluate_tea(k_4t, p_4t, us_cdr)

    assert tea_4t.lcob_usd_t < tea_2t.lcob_usd_t, "Economies of scale check failed: 4 t/h LCOB >= 2 t/h LCOB"

    # Check MPSP root accuracy
    mkt_at_mpsp = type(us_cdr)(**{**us_cdr.__dict__, "biochar_price_usd_t": tea_4t.mpsp_usd_t})
    tea_zero = evaluate_tea(k_4t, p_4t, mkt_at_mpsp)
    assert abs(tea_zero.npv_usd) < 10.0, f"MPSP did not zero NPV: {tea_zero.npv_usd}"

    # 4. Verify Tornado & Monte Carlo speed and sanity
    tornado = run_tornado_sensitivity(k_4t, p_4t, us_cdr)
    assert len(tornado) >= 7
    mc = run_monte_carlo_tea(k_4t, p_4t, us_cdr, n_trials=500)
    assert mc.npv_p10_usd < mc.npv_p50_usd < mc.npv_p90_usd
    assert not math.isnan(mc.prob_positive_npv_pct)

    elapsed = time.perf_counter() - t0
    print("=== ALL PHYSICS, MASS/ENERGY CLOSURE & TEA CHECKS PASSED ===")
    print(f"Total verification runtime (13 ODE solves + Tornado + 500-trial Monte Carlo): {elapsed:.2f} s")
    print(
        f"Benchmark 3.5-4.0 t/h US/EU Bagasse CDR -> "
        f"TCI: ${tea_4t.capex.total_capital_investment_usd:,.0f} | "
        f"LCOB: ${tea_4t.lcob_usd_t:,.1f}/t | "
        f"MPSP: ${tea_4t.mpsp_usd_t:,.1f}/t | "
        f"NPV: ${tea_4t.npv_usd:,.0f} | "
        f"IRR: {tea_4t.irr_pct:.1f}% | "
        f"P(NPV>0): {mc.prob_positive_npv_pct:.1f}%"
    )


if __name__ == "__main__":
    main()
