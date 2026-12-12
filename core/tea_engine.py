"""
Techno-Economic Assessment (TEA), Bare-Module CAPEX (CEPCI = 800),
Discounted Cash Flow (DCF), Tornado Sensitivity, and Stochastic Monte Carlo Risk Engine.

Auditable Equipment Costing References:
- Turton et al. (2018), Analysis, Synthesis, and Design of Chemical Processes, 5th ed., Appendix A
- Couper, Penney, Fair & Walas (2012), Chemical Process Equipment, 3rd ed., Ch. 9 & 21
- Peters, Timmerhaus & West (2003), Plant Design and Economics for Chemical Engineers, 5th ed.
- Mani, Sokhansanj, Bi & Turhollow (2006), Applied Eng. in Agriculture 22(3):421-426
- U.S. EPA Air Pollution Control Cost Manual (Thermal Oxidizers Sec. 3.2; Cyclones Vatavuk 1990)
- Woods (2007), Rules of Thumb in Engineering Practice (Wiley-VCH)
"""

from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import brentq

from .plant_balance import PlantBalance
from .presets import CommercialBenchmark
from .reactor_1d import KilnResult


@dataclass
class CapexBreakdown:
    """Auditable Bare-Module CAPEX breakdown [real 2026 USD, CEPCI = 800]."""

    fob_equipment_usd: dict[str, float]
    bare_module_usd: dict[str, float]
    literature_sources: dict[str, str]
    fob_subtotal_usd: float
    bare_module_subtotal_usd: float
    fci_process_isbl_usd: float
    contingency_fee_usd: float
    finishing_and_storage_usd: float
    fci_total_usd: float
    working_capital_usd: float
    total_capital_investment_usd: float
    retort_alloy: str
    retort_wall_mm: float
    retort_mass_kg: float


@dataclass
class TEAResult:
    """Complete DCF financial and unit-economics metrics."""

    capex: CapexBreakdown
    pilot_net_cost_usd: float
    include_pilot_stage: bool
    annual_biochar_t: float
    annual_wet_feed_t: float
    annual_net_cdr_tco2: float

    revenue_biochar_usd_yr: float
    revenue_cdr_usd_yr: float
    revenue_total_usd_yr: float
    opex_breakdown_usd_yr: dict[str, float]
    opex_total_usd_yr: float
    ebitda_usd_yr: float
    ebitda_margin_pct: float

    npv_usd: float
    irr_pct: float
    simple_payback_yr: float
    discounted_payback_yr: float
    lcob_usd_t: float       # Levelized Cost of Biochar [USD/t char]
    mpsp_usd_t: float       # Minimum Biochar Selling Price for NPV=0 [USD/t char]
    net_lcoc_usd_tco2: float  # Net Cost per Tonne CO2 Removed after biochar sales [USD/tCO2e]
    cash_flow_table: list[dict[str, float | str]]


@dataclass
class MonteCarloSummary:
    """Stochastic risk simulation outputs (P10 / P50 / P90 and probability of positive NPV)."""

    n_trials: int
    prob_positive_npv_pct: float
    npv_samples_usd: np.ndarray
    irr_samples_pct: np.ndarray
    lcob_samples_usd_t: np.ndarray
    npv_p10_usd: float
    npv_p50_usd: float
    npv_p90_usd: float
    irr_p10_pct: float
    irr_p50_pct: float
    irr_p90_pct: float
    lcob_p10_usd_t: float
    lcob_p50_usd_t: float
    lcob_p90_usd_t: float


def _turton_cp0(
    K1: float,
    K2: float,
    K3: float,
    A: float,
    A_min: float,
    A_max: float,
    cepci_now: float = 800.0,
    cepci_base: float = 397.0,
) -> float:
    """Log-quadratic FOB base equipment cost correlation (Turton et al., 2018, Table A.1)."""
    def _in_range(x: float) -> float:
        lg = float(np.log10(x))
        return float(10.0 ** (K1 + K2 * lg + K3 * (lg ** 2)))

    if A < A_min:
        c_2001 = _in_range(A_min) * ((max(A, 1e-6) / A_min) ** 0.60)
    elif A > A_max:
        n_tang = float(np.clip(K2 + 2.0 * K3 * np.log10(A_max), 0.55, 0.90))
        c_2001 = _in_range(A_max) * ((A / A_max) ** n_tang)
    else:
        c_2001 = _in_range(A)

    return c_2001 * (cepci_now / cepci_base)


def estimate_bare_module_capex(
    kiln: KilnResult,
    plant: PlantBalance,
    market: CommercialBenchmark,
    cepci: float = 800.0,
    capex_multiplier: float = 1.0,
    brownfield_aux_factor: float = 0.25,
    contingency_factor: float = 0.18,
) -> CapexBreakdown:
    """Computes auditable Bare-Module CAPEX updated to CEPCI = 800."""
    Di = kiln.config.inner_diameter_m
    L = kiln.config.length_m
    Tw_C = kiln.T_wall_max_K - 273.15

    # 1. Rotary Kiln Retort Metallurgy & Creep Wall Thickness
    if Tw_C < 420.0:
        f_thk, rho_m, alloy, usd_kg = 0.0070, 7850.0, "CS SA-516 Gr.70", 6.0
    elif Tw_C < 600.0:
        f_thk, rho_m, alloy, usd_kg = 0.0085, 7930.0, "AISI 304H", 13.5
    elif Tw_C < 850.0:
        f_thk, rho_m, alloy, usd_kg = 0.0107, 7980.0, "AISI 310S", 22.5
    else:
        f_thk, rho_m, alloy, usd_kg = 0.0120, 7950.0, "Incoloy 800H", 40.0

    e_ret = max(0.006, f_thk * Di)
    Do_ret = Di + 2.0 * e_ret
    vol_shell = np.pi * ((Do_ret / 2.0) ** 2 - (Di / 2.0) ** 2) * (L * 1.15)
    mass_retort_kg = float(vol_shell * rho_m * 1.215)

    alloy_adder = max(mass_retort_kg * (usd_kg - 6.0), 0.0)
    area_drum_m2 = float(np.pi * Di * L)
    c_drum_cs = _turton_cp0(3.5645, 1.1118, -0.0777, area_drum_m2, 5.0, 100.0, cepci, 397.0)
    c_jacket_seals = 0.25 * c_drum_cs

    # 2. Flue-Gas Integrated Rotary Biomass Dryer (Mani et al., 2006, Table 3; no dedicated burner)
    water_evap = max(plant.water_evaporated_dryer_kg_h, 100.0)
    c_dryer = 0.90 * 566_813.0 * ((water_evap / 4800.0) ** 0.65) * (cepci / 499.6)

    # 3. Pyrolysis-Gas Thermal Oxidizer / Combustor (U.S. EPA OAQPS Sec. 3.2 Eq. 2.31)
    q_comb_scfm = max((plant.flue_gas_total_kg_h / 60.0) / 1.20 * 35.3147, 500.0)
    if q_comb_scfm <= 5500.0:
        c_combustor = 10_294.0 * (q_comb_scfm ** 0.2355) * (cepci / 342.5)
    else:
        c_base = 10_294.0 * (5500.0 ** 0.2355) * (cepci / 342.5)
        c_combustor = c_base * ((q_comb_scfm / 5500.0) ** 0.60)

    # 4. Hot Cyclones in AISI 304H/310S (Vatavuk 1990 / EPA + Turton Table A.7)
    g_int = float(kiln.Gg_kg_s[-1]) + kiln.config.inert_gas_kg_s
    q_cyc_m3_s = max(g_int * 8.314 * kiln.T_gas_out_K / (0.029 * 101_325.0), 0.2)
    a_in_ft2 = (q_cyc_m3_s / 18.0) * 10.7639
    n_cyc = max(1, int(np.ceil(a_in_ft2 / 2.64)))
    c_cyc_cs = n_cyc * 0.65 * 6_520.0 * (max(a_in_ft2 / n_cyc, 0.20) ** 0.903) * (cepci / 342.5)
    c_cyclones = c_cyc_cs * 2.30

    # 5. Biomass Hammer Milling (<1 mm) & Rotary Airlock Feed (Mani 2006 + Turton + Woods 2007)
    t_cond_h = max(plant.conditioned_feed_kg_h / 1000.0, 0.1)
    c_mill = 95_881.0 * ((t_cond_h / 6.0) ** 0.65) * (cepci / 499.6)
    c_feed_screw = _turton_cp0(3.6062, 0.2659, 0.1982, max(1.25 * (plant.dry_feed_kg_h / 1000.0), 0.5), 0.5, 30.0, cepci, 397.0)
    c_airlock = 8_500.0 * (((plant.dry_feed_kg_h / 2000.0)) ** 0.60) * (cepci / 525.4)
    c_milling_feed = c_mill + c_feed_screw + c_airlock

    # 6. Water-Jacketed Char Cooling Screw + Double High-T Lockhopper (Turton + Couper + Woods)
    q_cool_W = max(kiln.char_out_kg_s * 1350.0 * max(kiln.T_char_out_K - 333.15, 50.0), 5000.0)
    a_cool_m2 = max(q_cool_W / (45.0 * 235.0), 1.0)
    n_cool = max(1, int(np.ceil(a_cool_m2 / 28.0)))
    c_cool_cs = n_cool * _turton_cp0(3.6062, 0.2659, 0.1982, a_cool_m2 / n_cool, 0.5, 30.0, cepci, 397.0)
    c_char_locks = 15_800.0 * ((max(plant.biochar_out_kg_h, 50.0) / 600.0) ** 0.60) * (cepci / 525.4)
    c_cooler = c_cool_cs * 2.10 + c_char_locks

    # 7. Combustion Air Blower & High-T Recirculation Fan (Turton Tables A.1 & A.3)
    p_air_kw = max(((plant.combustion_air_kg_h / 3600.0) / 1.15) * 12.0, 2.0)
    c_blower = 1.25 * _turton_cp0(5.0355, -1.8002, 0.8253, p_air_kw, 18.0, 950.0, cepci, 397.0)
    q_rec_m3_s = max((kiln.config.jacket_gas_kg_s + kiln.config.inert_gas_kg_s) / 0.45, 1.0)
    c_fan_cs = _turton_cp0(3.5391, -0.3533, 0.4477, q_rec_m3_s, 1.0, 100.0, cepci, 397.0)
    c_fan_ht = c_fan_cs * 2.50
    c_fans = c_blower + c_fan_ht

    k_drum = f"Rotary Kiln Base Drum CS (A = {area_drum_m2:.1f} m²)"
    k_jkt = "Indirect Refractory Jacket & Purged Rotary Seals"
    k_all = f"Retort Alloy Upgrade: {alloy} ({mass_retort_kg:,.0f} kg, t = {e_ret*1000:.1f} mm)"
    k_dry = "Flue-Gas Rotary Biomass Dryer (Purge-Integrated)"
    k_ox = "Adiabatic Pyrolysis-Gas Combustor / Thermal Oxidizer"
    k_cyc = f"Hot Gas Cyclones AISI 304H ({n_cyc}x units)"
    k_mil = "Hammer Mill (<1 mm) & Airlock Feed System"
    k_col = "Water-Jacketed Char Screw Cooler & Lockhoppers"
    k_fan = "Combustion Air Blower & High-T Recirculation Fan"

    fob = {
        k_drum: c_drum_cs,
        k_jkt: c_jacket_seals,
        k_all: alloy_adder,
        k_dry: c_dryer,
        k_ox: c_combustor,
        k_cyc: c_cyclones,
        k_mil: c_milling_feed,
        k_col: c_cooler,
        k_fan: c_fans,
    }
    cbm = {
        k_drum: c_drum_cs * 2.15,
        k_jkt: c_jacket_seals * 2.15,
        k_all: alloy_adder * 1.15,
        k_dry: c_dryer * 1.60,
        k_ox: c_combustor * 1.85,
        k_cyc: c_cyc_cs * 2.86 + (c_cyclones - c_cyc_cs) * 1.15,
        k_mil: c_mill * 1.40 + c_feed_screw * 1.10 + c_airlock * 1.30,
        k_col: c_cooler * 1.40,
        k_fan: c_blower * 2.50 + c_fan_cs * 2.75 + (c_fan_ht - c_fan_cs) * 1.15,
    }
    refs = {
        k_drum: "Turton et al. (2018) Table A.1 Rotary Drum CS (CEPCI 397->800, F_BM=2.15)",
        k_jkt: "Couper et al. (2012) Ch. 9/21 & Perry 9th ed. (+25% indirect shell & seals)",
        k_all: "Peters, Timmerhaus & West (2003) Ch. 12 fabricated high-T alloy differential",
        k_dry: "Mani et al. (2006) Table 3 & NREL/TP-6A20-46586 (n=0.65, F_BM=1.60)",
        k_ox: "U.S. EPA Air Pollution Control Cost Manual Sec. 3.2 Eq. 2.31 (F_BM=1.85)",
        k_cyc: "Vatavuk (1990) / EPA Cyclone Eq. 4-15 (Fm=2.30 SS304H) + Turton F_BM=2.86",
        k_mil: "Mani et al. (2006) Hammer Mill + Turton Screw Feeder + Woods (2007) Airlock",
        k_col: "Turton Screw Conveyor + Couper (2012) U=45 W/m²K Jacketed SS304 (F_BM=1.40)",
        k_fan: "Turton Tables A.1 & A.3 Rotary Blower (F_BM=2.50) + High-T Radial Fan (Fm=2.50)",
    }

    fob_sum = sum(fob.values())
    cbm_sum = sum(cbm.values())
    fci_isbl = cbm_sum * (1.0 + brownfield_aux_factor) * capex_multiplier
    contingency = fci_isbl * contingency_factor
    extra_capex = (market.finishing_capex_usd + market.storage_pad_capex_usd) * capex_multiplier
    fci_tot = fci_isbl + contingency + extra_capex
    wc = 0.10 * fci_tot

    return CapexBreakdown(
        fob_equipment_usd=fob,
        bare_module_usd=cbm,
        literature_sources=refs,
        fob_subtotal_usd=fob_sum,
        bare_module_subtotal_usd=cbm_sum,
        fci_process_isbl_usd=fci_isbl,
        contingency_fee_usd=contingency,
        finishing_and_storage_usd=extra_capex,
        fci_total_usd=fci_tot,
        working_capital_usd=wc,
        total_capital_investment_usd=fci_tot + wc,
        retort_alloy=alloy,
        retort_wall_mm=e_ret * 1000.0,
        retort_mass_kg=mass_retort_kg,
    )


def _npv(cfs: list[float], rate: float) -> float:
    return sum(cf / ((1.0 + rate) ** t) for t, cf in enumerate(cfs))


def _irr(cfs: list[float]) -> float:
    if all(c <= 0 for c in cfs) or all(c >= 0 for c in cfs):
        return float("nan")
    try:
        return brentq(lambda r: _npv(cfs, r), -0.75, 4.0, maxiter=150) * 100.0
    except ValueError:
        return float("nan")


def evaluate_tea(
    kiln: KilnResult,
    plant: PlantBalance,
    market: CommercialBenchmark,
    project_life_yr: int = 12,
    depreciation_yr: int = 10,
    capex_multiplier: float = 1.0,
    include_pilot_stage: bool = False,
    pilot_net_cost_usd: float = 265_000.0,
    operators_per_shift: float = 2.0,
    cdr_payment_lag_yr: int = 1,
) -> TEAResult:
    """Runs full multi-year Discounted Cash Flow (DCF) and unit-economics evaluation."""
    capex = estimate_bare_module_capex(kiln, plant, market, capex_multiplier=capex_multiplier)

    hours = market.operating_hours_yr
    annual_char_t = (plant.biochar_out_kg_h / 1000.0) * hours
    annual_wet_t = (plant.wet_feed_in_kg_h / 1000.0) * hours / max(1.0 - market.storage_loss_frac, 0.5)
    annual_cdr_tco2 = (
        annual_char_t * plant.net_cdr_tco2_per_t_char
        if (market.enable_cdr_credits and plant.cdr_eligible)
        else 0.0
    )

    rev_char = annual_char_t * market.biochar_price_usd_t
    rev_cdr = annual_cdr_tco2 * market.cdr_credit_price_usd_tco2
    rev_total = rev_char + rev_cdr

    # Annual steady-state OPEX
    c_feed = annual_wet_t * (market.feedstock_cost_wet_usd_t + market.storage_handling_wet_usd_t)
    c_elec = plant.power_total_kW * hours * market.electricity_usd_kwh
    mmbtu_def = (plant.auxiliary_fuel_deficit_kW / 0.85) * hours * 3.41214e-3
    c_gas = (market.cold_startups_yr * plant.startup_energy_MMBTU_per_event + mmbtu_def) * market.natural_gas_usd_mmbtu

    seasonal_labor_factor = 0.65 if hours < 5200.0 else 1.00
    c_labor = (
        operators_per_shift * 4.0 * market.operator_cost_usd_yr
        + 0.5 * market.supervisor_cost_usd_yr
    ) * seasonal_labor_factor

    c_maint = 0.04 * capex.fci_total_usd
    c_insur = 0.015 * capex.fci_total_usd
    c_finish_mrv = annual_char_t * market.finishing_opex_usd_t + (
        market.annual_mrv_cost_usd if market.enable_cdr_credits else 0.0
    )
    c_gross_tax = rev_total * market.gross_receipts_tax_rate

    opex_map = {
        "Feedstock & Storage": c_feed,
        "Operating Labor": c_labor,
        "Maintenance (4.0% FCI)": c_maint,
        "Electricity": c_elec,
        "Packaging & MRV Audit": c_finish_mrv,
        "Insurance & G&A (1.5% FCI)": c_insur,
        "Start-up & Backup Fuel": c_gas,
    }
    if market.gross_receipts_tax_rate > 0.0:
        opex_map["Gross Receipts / Local Turnover Tax"] = c_gross_tax

    opex_tot = sum(opex_map.values())
    ebitda = rev_total - opex_tot
    ebitda_margin = (ebitda / rev_total * 100.0) if rev_total > 0 else 0.0

    dep_annual = capex.fci_total_usd / max(depreciation_yr, 1)
    offset = 1 if include_pilot_stage else 0
    lag = max(int(cdr_payment_lag_yr), 0)

    def _simulate_cashflows(test_char_price: float) -> tuple[list[float], list[dict[str, float | str]]]:
        char_rev_full = annual_char_t * test_char_price
        cdr_schedule = {k: 0.0 for k in range(1, project_life_yr + 1)}
        if rev_cdr > 0.0:
            for m in range(1, project_life_yr + 1):
                ramp_m = 0.85 if m == 1 else 1.00
                k_pay = min(m + lag, project_life_yr)
                cdr_schedule[k_pay] += rev_cdr * ramp_m

        rows: list[dict[str, float | str]] = []
        cfs: list[float] = []

        if include_pilot_stage:
            cf0 = -pilot_net_cost_usd
            cfs.append(cf0)
            rows.append({
                "year": 0, "phase": "Pilot Skid Validation",
                "revenue": 0.0, "opex": 0.0, "opex_ex_turnover": 0.0,
                "capex": cf0, "taxes": 0.0, "net_cf": cf0, "disc_cf": cf0,
                "char_tonnes": 0.0,
            })

        cf_build = -capex.total_capital_investment_usd
        cfs.append(cf_build)
        rows.append({
            "year": offset, "phase": "Commercial Construction",
            "revenue": 0.0, "opex": 0.0, "opex_ex_turnover": 0.0,
            "capex": cf_build, "taxes": 0.0, "net_cf": cf_build,
            "disc_cf": cf_build / ((1.0 + market.wacc_real) ** offset),
            "char_tonnes": 0.0,
        })

        for k in range(1, project_life_yr + 1):
            t = offset + k
            ramp = 0.85 if k == 1 else 1.00
            rev_t = char_rev_full * ramp + cdr_schedule[k]

            opex_var = (c_feed + c_elec + c_gas + annual_char_t * market.finishing_opex_usd_t) * ramp
            opex_fix = c_labor + c_maint + c_insur + (market.annual_mrv_cost_usd if market.enable_cdr_credits else 0.0)
            opex_core = opex_var + opex_fix
            turnover_t = max(rev_t, 0.0) * market.gross_receipts_tax_rate
            opex_t = opex_core + turnover_t
            dep_t = dep_annual if k <= depreciation_yr else 0.0

            salvage_rec = 0.0
            taxable_salvage = 0.0
            if k == project_life_yr:
                salvage_fci = 0.10 * capex.fci_total_usd
                salvage_rec = capex.working_capital_usd + salvage_fci
                book_val = max(capex.fci_total_usd - dep_annual * min(project_life_yr, depreciation_yr), 0.0)
                taxable_salvage = max(salvage_fci - book_val, 0.0)

            ebt = rev_t - opex_t - dep_t + taxable_salvage
            tax_t = max(ebt, 0.0) * market.corporate_tax_rate
            cf_t = rev_t - opex_t - tax_t + salvage_rec
            cfs.append(cf_t)

            rows.append({
                "year": t, "phase": f"Operation Yr {k}",
                "revenue": rev_t, "opex": -opex_t, "opex_ex_turnover": -opex_core,
                "capex": salvage_rec, "taxes": -tax_t, "net_cf": cf_t,
                "disc_cf": cf_t / ((1.0 + market.wacc_real) ** t),
                "char_tonnes": annual_char_t * ramp,
            })

        return cfs, rows

    cfs, table = _simulate_cashflows(market.biochar_price_usd_t)
    npv_val = _npv(cfs, market.wacc_real)
    irr_val = _irr(cfs)

    op_start_idx = offset + 1

    def _calc_payback(series: list[float]) -> float:
        cum = 0.0
        for idx, val in enumerate(series):
            prev = cum
            cum += val
            if idx >= op_start_idx and prev < 0.0 <= cum and val > 0.0:
                return (idx - op_start_idx) + (-prev / val)
        return float("inf")

    pb_simple = _calc_payback(cfs)
    pb_disc = _calc_payback([float(r["disc_cf"]) for r in table])

    # Levelized Cost of Biochar (LCOB)
    pv_costs = 0.0
    pv_char_t = 0.0
    for r in table:
        t = int(r["year"])
        disc = (1.0 + market.wacc_real) ** t
        cap_v = float(r["capex"])
        if cap_v < 0:
            pv_costs += (-cap_v) / disc
        elif cap_v > 0:
            pv_costs -= cap_v / disc
        pv_costs += (-float(r["opex_ex_turnover"])) / disc
        pv_char_t += float(r["char_tonnes"]) / disc

    net_turnover_factor = max(1.0 - market.gross_receipts_tax_rate, 1e-6)
    lcob = (pv_costs / max(pv_char_t, 1e-6)) / net_turnover_factor

    # Minimum Biochar Selling Price (MPSP) for NPV = 0
    try:
        mpsp = brentq(lambda p: _npv(_simulate_cashflows(p)[0], market.wacc_real), -300.0, 3000.0, maxiter=100)
    except ValueError:
        mpsp = float("nan")

    # Net Levelized Cost of Carbon Removal [USD / tCO2e] after physical biochar revenue
    if plant.net_cdr_tco2_per_t_char > 0:
        net_lcoc = max(lcob - market.biochar_price_usd_t, 0.0) / plant.net_cdr_tco2_per_t_char
    else:
        net_lcoc = float("nan")

    return TEAResult(
        capex=capex,
        pilot_net_cost_usd=pilot_net_cost_usd if include_pilot_stage else 0.0,
        include_pilot_stage=include_pilot_stage,
        annual_biochar_t=annual_char_t,
        annual_wet_feed_t=annual_wet_t,
        annual_net_cdr_tco2=annual_cdr_tco2,
        revenue_biochar_usd_yr=rev_char,
        revenue_cdr_usd_yr=rev_cdr,
        revenue_total_usd_yr=rev_total,
        opex_breakdown_usd_yr=opex_map,
        opex_total_usd_yr=opex_tot,
        ebitda_usd_yr=ebitda,
        ebitda_margin_pct=ebitda_margin,
        npv_usd=npv_val,
        irr_pct=irr_val,
        simple_payback_yr=pb_simple,
        discounted_payback_yr=pb_disc,
        lcob_usd_t=lcob,
        mpsp_usd_t=mpsp,
        net_lcoc_usd_tco2=net_lcoc,
        cash_flow_table=table,
    )


def run_tornado_sensitivity(
    kiln: KilnResult,
    plant: PlantBalance,
    market: CommercialBenchmark,
    swing: float = 0.25,
    include_pilot_stage: bool = False,
) -> list[dict[str, float | str]]:
    """Univariate ±25% Tornado NPV sensitivity sweep across key engineering & market drivers."""
    base = evaluate_tea(kiln, plant, market, include_pilot_stage=include_pilot_stage)
    base_npv = base.npv_usd
    items: list[dict[str, float | str]] = []

    def _test(label: str, mutator) -> None:
        p_lo, m_lo, cap_lo = mutator(1.0 - swing)
        p_hi, m_hi, cap_hi = mutator(1.0 + swing)
        r_lo = evaluate_tea(kiln, p_lo, m_lo, capex_multiplier=cap_lo, include_pilot_stage=include_pilot_stage)
        r_hi = evaluate_tea(kiln, p_hi, m_hi, capex_multiplier=cap_hi, include_pilot_stage=include_pilot_stage)
        items.append({
            "parameter": label,
            "npv_low_usd": r_lo.npv_usd,
            "npv_high_usd": r_hi.npv_usd,
            "npv_base_usd": base_npv,
            "swing_usd": abs(r_hi.npv_usd - r_lo.npv_usd),
        })

    _test(
        "Biochar Selling Price (±25%)",
        lambda f: (plant, CommercialBenchmark(**{**market.__dict__, "biochar_price_usd_t": market.biochar_price_usd_t * f}), 1.0),
    )
    if market.enable_cdr_credits and plant.cdr_eligible:
        _test(
            "CDR Carbon Credit Price (±25%)",
            lambda f: (plant, CommercialBenchmark(**{**market.__dict__, "cdr_credit_price_usd_tco2": market.cdr_credit_price_usd_tco2 * f}), 1.0),
        )
    _test(
        "Installed CAPEX (±25%)",
        lambda f: (plant, market, f),
    )
    _test(
        "Effective Biochar Yield (±25%)",
        lambda f: (PlantBalance(**{**plant.__dict__, "biochar_out_kg_h": plant.biochar_out_kg_h * f}), market, 1.0),
    )
    _test(
        "Annual Operating Hours (±25%)",
        lambda f: (plant, CommercialBenchmark(**{**market.__dict__, "operating_hours_yr": min(market.operating_hours_yr * f, 8500.0)}), 1.0),
    )
    _test(
        "Discount Rate / WACC (±25%)",
        lambda f: (plant, CommercialBenchmark(**{**market.__dict__, "wacc_real": market.wacc_real * f}), 1.0),
    )
    _test(
        "Feedstock & Storage Cost (±25%)",
        lambda f: (
            plant,
            CommercialBenchmark(**{
                **market.__dict__,
                "feedstock_cost_wet_usd_t": market.feedstock_cost_wet_usd_t * f,
                "storage_handling_wet_usd_t": market.storage_handling_wet_usd_t * f,
            }),
            1.0,
        ),
    )
    _test(
        "Electricity Tariff (±25%)",
        lambda f: (plant, CommercialBenchmark(**{**market.__dict__, "electricity_usd_kwh": market.electricity_usd_kwh * f}), 1.0),
    )

    items.sort(key=lambda d: float(d["swing_usd"]), reverse=True)
    return items


def run_monte_carlo_tea(
    kiln: KilnResult,
    plant: PlantBalance,
    market: CommercialBenchmark,
    n_trials: int = 500,
    seed: int = 42,
    include_pilot_stage: bool = False,
) -> MonteCarloSummary:
    """
    Stochastic Monte Carlo DCF risk simulation using triangular uncertainty distributions:
    - CAPEX factor: Triangular(0.85, 1.00, 1.25)  [asymmetric EPC overrun tail]
    - Biochar price: Triangular(0.80, 1.00, 1.20)
    - CDR CORC price: Triangular(0.75, 1.00, 1.30)
    - Feedstock cost: Triangular(0.75, 1.00, 1.35)
    - Annual hours: Triangular(0.85, 1.00, 1.05)
    - Char yield: Triangular(0.92, 1.00, 1.08)
    """
    rng = np.random.default_rng(seed)
    f_capex = rng.triangular(0.85, 1.00, 1.25, size=n_trials)
    f_pchar = rng.triangular(0.80, 1.00, 1.20, size=n_trials)
    f_pcdr = rng.triangular(0.75, 1.00, 1.30, size=n_trials)
    f_feed = rng.triangular(0.75, 1.00, 1.35, size=n_trials)
    f_hours = rng.triangular(0.85, 1.00, 1.05, size=n_trials)
    f_yield = rng.triangular(0.92, 1.00, 1.08, size=n_trials)

    npvs = np.zeros(n_trials)
    irrs = np.zeros(n_trials)
    lcobs = np.zeros(n_trials)

    base_mkt_dict = market.__dict__.copy()
    base_plt_dict = plant.__dict__.copy()

    for i in range(n_trials):
        m_i = CommercialBenchmark(**{
            **base_mkt_dict,
            "biochar_price_usd_t": market.biochar_price_usd_t * float(f_pchar[i]),
            "cdr_credit_price_usd_tco2": market.cdr_credit_price_usd_tco2 * float(f_pcdr[i]),
            "feedstock_cost_wet_usd_t": market.feedstock_cost_wet_usd_t * float(f_feed[i]),
            "operating_hours_yr": min(market.operating_hours_yr * float(f_hours[i]), 8500.0),
        })
        p_i = PlantBalance(**{
            **base_plt_dict,
            "biochar_out_kg_h": plant.biochar_out_kg_h * float(f_yield[i]),
        })
        res_i = evaluate_tea(
            kiln, p_i, m_i,
            capex_multiplier=float(f_capex[i]),
            include_pilot_stage=include_pilot_stage,
        )
        npvs[i] = res_i.npv_usd
        irrs[i] = res_i.irr_pct
        lcobs[i] = res_i.lcob_usd_t

    valid_irrs = irrs[~np.isnan(irrs)]
    if len(valid_irrs) == 0:
        valid_irrs = np.array([0.0])

    return MonteCarloSummary(
        n_trials=n_trials,
        prob_positive_npv_pct=float(np.mean(npvs > 0.0) * 100.0),
        npv_samples_usd=npvs,
        irr_samples_pct=valid_irrs,
        lcob_samples_usd_t=lcobs,
        npv_p10_usd=float(np.percentile(npvs, 10)),
        npv_p50_usd=float(np.percentile(npvs, 50)),
        npv_p90_usd=float(np.percentile(npvs, 90)),
        irr_p10_pct=float(np.percentile(valid_irrs, 10)),
        irr_p50_pct=float(np.percentile(valid_irrs, 50)),
        irr_p90_pct=float(np.percentile(valid_irrs, 90)),
        lcob_p10_usd_t=float(np.percentile(lcobs, 10)),
        lcob_p50_usd_t=float(np.percentile(lcobs, 50)),
        lcob_p90_usd_t=float(np.percentile(lcobs, 90)),
    )
