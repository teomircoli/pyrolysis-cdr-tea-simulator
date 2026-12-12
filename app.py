"""
Autothermal Biomass Pyrolysis & Biochar CDR — Process & Techno-Economic Simulator
Interactive Engineering Showcase built with Python, SciPy (Radau 1D ODEs), Plotly, and Streamlit.

Author: Teo Mircoli, Chemical Engineer
"""

import csv
import io
from dataclasses import replace

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from core.plant_balance import compute_plant_balance
from core.presets import (
    CommercialBenchmark,
    FeedstockSpec,
    get_commercial_benchmarks,
    get_feedstock_presets,
)
from core.reactor_1d import build_scaled_kiln_config, solve_rotary_kiln
from core.tea_engine import (
    evaluate_tea,
    run_monte_carlo_tea,
    run_tornado_sensitivity,
)


st.set_page_config(
    page_title="Biomass Pyrolysis & CDR Process + TEA Simulator | Teo Mircoli",
    page_icon="⚙️",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _cached_simulation(
    feed: FeedstockSpec,
    market: CommercialBenchmark,
    dry_feed_tph: float,
    T_jacket_out_C: float,
    rpm: float,
    inclination_deg: float,
    auto_geometry: bool,
    custom_L: float,
    custom_Di: float,
    include_pilot: bool,
):
    cfg = build_scaled_kiln_config(
        dry_feed_tph=dry_feed_tph,
        T_jacket_out_C=T_jacket_out_C,
        rpm=rpm,
        inclination_deg=inclination_deg,
        auto_geometry=auto_geometry,
        custom_length_m=custom_L,
        custom_diameter_m=custom_Di,
        insulated_losses=True,
    )
    kiln = solve_rotary_kiln(cfg, feed)
    plant = compute_plant_balance(kiln, feed, market)
    tea = evaluate_tea(kiln, plant, market, include_pilot_stage=include_pilot)
    tornado = run_tornado_sensitivity(kiln, plant, market, swing=0.25, include_pilot_stage=include_pilot)
    mc = run_monte_carlo_tea(kiln, plant, market, n_trials=500, include_pilot_stage=include_pilot)
    return kiln, plant, tea, tornado, mc


def _format_usd_millions(val: float) -> str:
    sign = "-" if val < 0 else ""
    return f"{sign}${abs(val) / 1e6:.2f}M"


def _cashflow_csv_bytes(rows: list[dict]) -> bytes:
    buf = io.StringIO()
    if not rows:
        return b""
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Autothermal Biomass Pyrolysis & Biochar CDR — Process + TEA Simulator")
st.caption(
    "**Engineering Portfolio Showcase | Teo Mircoli, Chemical Engineer** — "
    "Coupled 1D counter-current rotary-kiln ODE solver (Saeman granular transport + Li/Tscheng-Watkinson heat transfer + TGA kinetics), "
    "flue-gas dryer heat integration, auditable Bare-Module CAPEX (Turton/EPA, CEPCI = 800), and Monte Carlo DCF / Carbon Removal accounting."
)

feed_presets = get_feedstock_presets()
mkt_presets = get_commercial_benchmarks()

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Feedstock & Benchmark")
    feed_key = st.selectbox(
        "Biomass Feedstock Preset",
        options=list(feed_presets.keys()),
        format_func=lambda k: feed_presets[k].name,
        index=0,
    )
    base_feed = feed_presets[feed_key]
    st.caption(base_feed.subtitle)

    mkt_key = st.selectbox(
        "Commercial & Regional Benchmark",
        options=list(mkt_presets.keys()),
        format_func=lambda k: mkt_presets[k].name,
        index=1,
    )
    base_mkt = mkt_presets[mkt_key]

    st.divider()
    st.header("2. Plant Scale & Moisture")
    dry_feed_tph = st.slider(
        "Dry Biomass Throughput [t/h dry]",
        min_value=0.5,
        max_value=8.0,
        value=3.5,
        step=0.25,
        help="2.0 t/h matches the baseline thesis industrial design; 3.0-6.0 t/h captures commercial scale economies.",
    )
    raw_moisture_pct = st.slider(
        "As-Received Feed Moisture [% wet basis]",
        min_value=12,
        max_value=58,
        value=int(round(base_feed.raw_moisture_wb * 100)),
        step=1,
        key=f"raw_moist_{feed_key}",
    )
    kiln_moisture_pct = st.slider(
        "Dryer Outlet / Kiln Inlet Moisture [% wb]",
        min_value=3,
        max_value=15,
        value=int(round(base_feed.kiln_inlet_moisture_wb * 100)),
        step=1,
        key=f"kiln_moist_{feed_key}",
    )

    st.divider()
    st.header("3. Rotary Kiln Design")
    auto_geom = st.checkbox("Auto-scale drum geometry to throughput", value=True)
    if not auto_geom:
        custom_Di = st.slider("Internal Drum Diameter Di [m]", 0.60, 3.00, 1.50, 0.05)
        custom_L = st.slider("Heated Drum Length L [m]", 4.0, 22.0, 10.0, 0.5)
    else:
        custom_Di, custom_L = 1.50, 10.0

    T_jacket_out_C = st.slider(
        "Jacket Gas Outlet Temp at z=0 [°C]",
        min_value=560,
        max_value=800,
        value=725,
        step=5,
        help="Counter-current heating gas exits the annulus at z=0 (solids inlet) at this temperature.",
    )
    rpm = st.slider("Drum Rotation Speed [RPM]", 0.6, 4.0, 1.5, 0.1)
    slope_deg = st.slider("Drum Inclination [deg]", 0.8, 3.0, 1.5, 0.1)

    st.divider()
    st.header("4. Market & Finance Overrides")
    biochar_price = st.slider(
        "Biochar Physical Price [USD/t]",
        min_value=100,
        max_value=650,
        value=int(base_mkt.biochar_price_usd_t),
        step=10,
        key=f"char_p_{mkt_key}",
    )
    enable_cdr = st.checkbox(
        "Monetize CDR Carbon Credits (CORCs)",
        value=base_mkt.enable_cdr_credits,
        key=f"en_cdr_{mkt_key}",
    )
    cdr_price = st.slider(
        "Net CDR Credit Price [USD/tCO₂e]",
        min_value=60,
        max_value=260,
        value=int(base_mkt.cdr_credit_price_usd_tco2) if base_mkt.cdr_credit_price_usd_tco2 > 0 else 145,
        step=5,
        disabled=not enable_cdr,
        key=f"cdr_p_{mkt_key}",
    )
    feed_cost_wet = st.slider(
        "Delivered Wet Feedstock Cost [USD/t wet]",
        min_value=0.0,
        max_value=55.0,
        value=float(base_mkt.feedstock_cost_wet_usd_t),
        step=1.0,
        key=f"feed_c_{mkt_key}",
    )
    wacc_pct = st.slider(
        "Real Discount Rate / WACC [%]",
        min_value=6.0,
        max_value=18.0,
        value=round(base_mkt.wacc_real * 100.0, 1),
        step=0.5,
        key=f"wacc_{mkt_key}",
    )
    op_hours = st.slider(
        "Annual Operating Hours [h/yr]",
        min_value=3600,
        max_value=8200,
        value=int(base_mkt.operating_hours_yr),
        step=200,
        key=f"hours_{mkt_key}",
    )
    include_pilot = st.checkbox("Include Year-0 Pilot Skid ($265k) in DCF", value=False)

# Apply user overrides cleanly
active_feed = replace(
    base_feed,
    raw_moisture_wb=raw_moisture_pct / 100.0,
    kiln_inlet_moisture_wb=min(kiln_moisture_pct, raw_moisture_pct) / 100.0,
)
active_mkt = replace(
    base_mkt,
    biochar_price_usd_t=float(biochar_price),
    enable_cdr_credits=enable_cdr,
    cdr_credit_price_usd_tco2=float(cdr_price) if enable_cdr else 0.0,
    feedstock_cost_wet_usd_t=float(feed_cost_wet),
    wacc_real=wacc_pct / 100.0,
    operating_hours_yr=float(op_hours),
)

kiln, plant, tea, tornado, mc = _cached_simulation(
    active_feed,
    active_mkt,
    dry_feed_tph,
    float(T_jacket_out_C),
    float(rpm),
    float(slope_deg),
    auto_geom,
    float(custom_L),
    float(custom_Di),
    include_pilot,
)

# ---------------------------------------------------------------------------
# Top Executive KPI Strip
# ---------------------------------------------------------------------------
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric(
    "Net Present Value (NPV)",
    _format_usd_millions(tea.npv_usd),
    delta=f"P(NPV>0): {mc.prob_positive_npv_pct:.0f}% (Monte Carlo)",
    delta_color="normal" if tea.npv_usd >= 0 else "inverse",
)
irr_str = f"{tea.irr_pct:.1f}%" if not np.isnan(tea.irr_pct) else "N/A"
pb_str = f"{tea.discounted_payback_yr:.1f} yr disc." if np.isfinite(tea.discounted_payback_yr) else ">12 yr"
k2.metric("Real IRR", irr_str, delta=f"Payback: {pb_str}", delta_color="off")
k3.metric(
    "Total Capital (TCI)",
    _format_usd_millions(tea.capex.total_capital_investment_usd),
    delta=f"Retort: {kiln.alloy_code}",
    delta_color="off",
)
k4.metric(
    "LCOB / Min Char Price",
    f"${tea.lcob_usd_t:,.0f}/t",
    delta=f"MPSP (NPV=0): ${tea.mpsp_usd_t:,.0f}/t",
    delta_color="off",
)
k5.metric(
    "Biochar & Net CDR",
    f"{tea.annual_biochar_t:,.0f} t/yr",
    delta=f"{tea.annual_net_cdr_tco2:,.0f} tCO₂e/yr ({plant.net_cdr_tco2_per_t_char:.2f} t/t)",
    delta_color="normal" if plant.cdr_eligible else "inverse",
)
auto_label = "Autothermal (Kiln + Dryer)" if plant.is_plant_autothermal else (
    "Kiln Only (Dryer Deficit)" if plant.is_kiln_autothermal else "Aux Fuel Required"
)
k6.metric(
    "Thermal Integration",
    auto_label,
    delta=(
        f"+{plant.thermal_surplus_kW:,.0f} kW surplus"
        if plant.is_plant_autothermal
        else f"-{plant.auxiliary_fuel_deficit_kW:,.0f} kW deficit"
    ),
    delta_color="normal" if plant.is_plant_autothermal else "inverse",
)

if kiln.engineering_warnings:
    for w_msg in kiln.engineering_warnings:
        st.warning(f"**Reactor Design Alert:** {w_msg}")

# ---------------------------------------------------------------------------
# Main Engineering Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_reactor, tab_tea, tab_cdr = st.tabs([
    "1. Plant Mass & Energy Closure",
    "2. 1D Rotary-Kiln Axial Profiles",
    "3. Bare-Module CAPEX, DCF & Monte Carlo",
    "4. Carbon Removal (CDR / ISO-14040 LCA)",
])

# === TAB 1: PLANT MASS & ENERGY CLOSURE ===
with tab_overview:
    col_e1, col_e2 = st.columns([1.25, 1.0])

    with col_e1:
        st.subheader("Plant Thermal Integration & Autothermality Check")
        fig_therm = go.Figure()
        categories = [
            "Dry Feed HHV",
            "Biochar Product HHV",
            "Pyro-Gas Combustor Useful Heat",
            "Rotary Kiln Total Duty",
            "Purge Flue-Gas Recoverable Heat",
            "Rotary Dryer Heat Demand",
        ]
        vals_MW = [
            plant.chem_energy_feed_kW / 1000.0,
            plant.chem_energy_biochar_kW / 1000.0,
            plant.combustor_useful_heat_kW / 1000.0,
            plant.kiln_total_duty_kW / 1000.0,
            plant.purge_recoverable_heat_kW / 1000.0,
            plant.dryer_heat_required_kW / 1000.0,
        ]
        colors = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#06b6d4"]
        fig_therm.add_trace(
            go.Bar(
                x=categories,
                y=vals_MW,
                marker_color=colors,
                text=[f"{v:.2f} MW" for v in vals_MW],
                textposition="outside",
            )
        )
        fig_therm.update_layout(
            yaxis_title="Thermal / Chemical Duty [MW]",
            height=400,
            margin=dict(l=20, r=20, t=25, b=40),
            yaxis=dict(range=[0, max(vals_MW) * 1.18]),
        )
        st.plotly_chart(fig_therm, width="stretch")

        st.info(
            f"**Acid Dew-Point Stack Guard:** Recoverable dryer heat from purge flue gas is capped so stack exhaust "
            f"stays **≥ {plant.stack_min_temp_C:.0f} °C** (char sulfur = {active_feed.frac_S_char*100:.2f}% wt d.b.), "
            f"preventing $\\text{{H}}_2\\text{{SO}}_4$ cold-end corrosion in the rotary dryer baghouse/ID fan."
        )

    with col_e2:
        st.subheader("Steady-State Process Stream Summary")
        stream_rows = [
            {"Stream": "1. Wet Biomass Feed (to Dryer)", "Mass Flow [kg/h]": f"{plant.wet_feed_in_kg_h:,.0f}", "Notes": f"{raw_moisture_pct}% moisture (wb)"},
            {"Stream": "2. Dryer Water Evaporated", "Mass Flow [kg/h]": f"{plant.water_evaporated_dryer_kg_h:,.0f}", "Notes": f"Duty = {plant.dryer_heat_required_kW:,.0f} kW"},
            {"Stream": "3. Conditioned Feed (to Kiln)", "Mass Flow [kg/h]": f"{plant.conditioned_feed_kg_h:,.0f}", "Notes": f"{active_feed.kiln_inlet_moisture_wb*100:.0f}% moisture ({plant.dry_feed_kg_h:,.0f} kg/h bone-dry)"},
            {"Stream": "4. Biochar Product (Cooled)", "Mass Flow [kg/h]": f"{plant.biochar_out_kg_h:,.0f}", "Notes": f"Yield = {kiln.effective_char_yield*100:.1f}% d.b. | HHV = {active_feed.hhv_char_MJ_kg:.1f} MJ/kg"},
            {"Stream": "5. Pyrolysis Vapors + Syngas", "Mass Flow [kg/h]": f"{plant.pyrolysis_volatiles_kg_h:,.0f}", "Notes": "Routed hot to adiabatic thermal oxidizer"},
            {"Stream": "6. Combustion Air (35% Excess)", "Mass Flow [kg/h]": f"{plant.combustion_air_kg_h:,.0f}", "Notes": "Rotary blower ΔP = 12 kPa"},
            {"Stream": "7. Total Combustor Flue Gas", "Mass Flow [kg/h]": f"{plant.flue_gas_total_kg_h:,.0f}", "Notes": "Split between kiln jacket recycle & dryer purge"},
        ]
        st.table(stream_rows)

        st.markdown(
            f"**Conservation & Design Audit**\n"
            f"- **1D Reactor Solid-Gas Mass Closure Error:** `{kiln.mass_balance_error_pct:.6f}%`\n"
            f"- **Integrated Wet-Plant Mass Closure Error:** `{plant.overall_mass_closure_err_pct:.6f}%`\n"
            f"- **Kiln Geometry:** `Di = {kiln.config.inner_diameter_m:.2f} m × L = {kiln.config.length_m:.1f} m` "
            f"(`MRT = {kiln.mean_residence_time_min:.1f} min`, `Fill = {kiln.fill_inlet*100:.1f}% → {kiln.fill_outlet*100:.1f}%`)\n"
            f"- **Biochar Chemical Energy Retention:** `{plant.char_energy_retention_eff*100:.1f}%` of dry feed HHV\n"
            f"- **Auxiliary Plant Power:** `{plant.power_total_kW:.1f} kW` (`{plant.specific_electricity_kWh_t_char:.0f} kWh / t biochar`)"
        )


# === TAB 2: 1D ROTARY-KILN AXIAL PROFILES ===
with tab_reactor:
    r_col1, r_col2 = st.columns(2)

    with r_col1:
        st.subheader("Counter-Current Axial Temperature Profiles")
        fig_t = go.Figure()
        fig_t.add_trace(go.Scatter(x=kiln.z_m, y=kiln.T_jacket_K - 273.15, name="Annular Jacket Gas Tf(z)", line=dict(color="#ef4444", width=2.5)))
        fig_t.add_trace(go.Scatter(x=kiln.z_m, y=kiln.T_wall_K - 273.15, name="Retort Metal Wall Tw(z)", line=dict(color="#a855f7", width=2.2, dash="dash")))
        fig_t.add_trace(go.Scatter(x=kiln.z_m, y=kiln.T_gas_K - 273.15, name="Internal Freeboard Gas Tg(z)", line=dict(color="#3b82f6", width=2.0, dash="dot")))
        fig_t.add_trace(go.Scatter(x=kiln.z_m, y=kiln.T_bed_K - 273.15, name="Granular Biomass/Char Bed T(z)", line=dict(color="#111827", width=2.8)))
        fig_t.update_layout(
            xaxis_title="Axial Coordinate z from Solids Inlet [m]",
            yaxis_title="Temperature [°C]",
            height=410,
            margin=dict(l=20, r=20, t=20, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_t, width="stretch")

    with r_col2:
        st.subheader("Devolatilization Conversion & Saeman Granular Fill")
        fig_xf = make_subplots(specs=[[{"secondary_y": True}]])
        fig_xf.add_trace(
            go.Scatter(x=kiln.z_m, y=kiln.conversion * 100.0, name="Biomass Conversion x(z) [%]", line=dict(color="#10b981", width=2.8)),
            secondary_y=False,
        )
        fig_xf.add_trace(
            go.Scatter(x=kiln.z_m, y=kiln.fill_fraction * 100.0, name="Cross-Sectional Bed Fill [%]", line=dict(color="#f59e0b", width=2.4, dash="dash")),
            secondary_y=True,
        )
        fig_xf.add_hrect(y0=5.0, y1=25.0, fillcolor="#f59e0b", opacity=0.08, line_width=0, secondary_y=True)
        fig_xf.update_xaxes(title_text="Axial Coordinate z from Solids Inlet [m]")
        fig_xf.update_yaxes(title_text="Conversion [%]", range=[-2, 104], secondary_y=False)
        fig_xf.update_yaxes(title_text="Saeman Bed Fill Fraction [%]", range=[0, max(32.0, kiln.fill_outlet * 120.0)], secondary_y=True)
        fig_xf.update_layout(
            height=410,
            margin=dict(l=20, r=20, t=20, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_xf, width="stretch")

    st.subheader("Axial Heat-Transfer Mechanism Breakdown [kW/m]")
    fig_ht = go.Figure()
    fig_ht.add_trace(go.Scatter(x=kiln.z_m, y=kiln.q_cond_W_m / 1000.0, name="Wall-to-Bed Contact Penetration Conduction (Li et al.)", line=dict(color="#ef4444", width=2.5)))
    fig_ht.add_trace(go.Scatter(x=kiln.z_m, y=kiln.q_rad_wall_bed_W_m / 1000.0, name="Exposed Wall-to-Bed Surface Radiation", line=dict(color="#f59e0b", width=2.2)))
    fig_ht.add_trace(go.Scatter(x=kiln.z_m, y=kiln.q_gas_bed_W_m / 1000.0, name="Freeboard Gas-to-Bed Convection + Radiation", line=dict(color="#3b82f6", width=2.0)))
    fig_ht.add_trace(go.Scatter(x=kiln.z_m, y=kiln.q_loss_W_m / 1000.0, name="External Shell Ambient Loss", line=dict(color="#6b7280", width=1.8, dash="dot")))
    fig_ht.update_layout(
        xaxis_title="Axial Coordinate z [m]",
        yaxis_title="Linear Heat Transfer Rate [kW/m]",
        height=340,
        margin=dict(l=20, r=20, t=20, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig_ht, width="stretch")

    with st.expander("Experimental & Aspen Plus V15 Validation Pedigree (Sugarcane Bagasse Baseline)"):
        st.markdown(
            "- **Thermogravimetric Kinetics (ASTM D7582, LECO TGA701):** Multi-crucible TGA runs at 5 and 10 °C/min yielded "
            "$A = 83.505\\text{ s}^{-1}$, $E_a = 49.95\\text{ kJ/mol}$, $n = 1.77$ ($R^2 = 0.987$ at 5 °C/min; $R^2 = 0.968$ at 10 °C/min).\n"
            "- **Pilot-Scale Slow Pyrolysis & Product Characterization:** 9 pilot batch runs to 600 °C produced $30.9\\%$ average biochar yield, "
            "$\\text{HHV} = 24.11\\text{ MJ/kg}$ dry basis (Parr 6200 bomb calorimeter, ASTM D240), and $C = 61.46\\%, H = 3.08\\%, N = 0.37\\%, S = 0.35\\%$ "
            "(LECO CHN628, ASTM D3176), confirming molar $H/C_{\\text{org}} = 0.60 < 0.70$.\n"
            "- **Flowsheet Simulator Coupling:** Iterative convergence between the 1D ODE reactor model and **Aspen Plus V15** "
            "(`HCOALGEN`/`DCOALIGT` non-conventional solids, `RGibbs` combustor, Peng-Robinson EOS) closed jacket temperatures within $0.3\\%$, "
            "reactor duty within $2.2\\%$, and conversion within $1.5\\%$."
        )


# === TAB 3: BARE-MODULE CAPEX, DCF & MONTE CARLO ===
with tab_tea:
    t_col1, t_col2 = st.columns(2)

    with t_col1:
        st.subheader("Tornado NPV Sensitivity (±25% Parameter Swing)")
        params_rev = [str(item["parameter"]) for item in reversed(tornado)]
        low_deltas = [(float(item["npv_low_usd"]) - float(item["npv_base_usd"])) / 1e6 for item in reversed(tornado)]
        high_deltas = [(float(item["npv_high_usd"]) - float(item["npv_base_usd"])) / 1e6 for item in reversed(tornado)]

        fig_tor = go.Figure()
        fig_tor.add_trace(go.Bar(y=params_rev, x=low_deltas, orientation="h", name="-25% Input", marker_color="#ef4444"))
        fig_tor.add_trace(go.Bar(y=params_rev, x=high_deltas, orientation="h", name="+25% Input", marker_color="#10b981"))
        fig_tor.update_layout(
            barmode="overlay",
            xaxis_title=f"NPV Change vs. Base ({_format_usd_millions(tea.npv_usd)}) [USD Millions]",
            height=410,
            margin=dict(l=20, r=20, t=20, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_tor, width="stretch")

    with t_col2:
        st.subheader(f"Monte Carlo NPV Risk Distribution ({mc.n_trials} Trials)")
        fig_mc = go.Figure()
        fig_mc.add_trace(
            go.Histogram(
                x=mc.npv_samples_usd / 1e6,
                nbinsx=34,
                marker_color="#3b82f6",
                opacity=0.82,
                name="NPV Trials",
            )
        )
        fig_mc.add_vline(x=0.0, line_width=2, line_dash="dash", line_color="#ef4444", annotation_text="NPV = 0")
        fig_mc.add_vline(x=mc.npv_p50_usd / 1e6, line_width=2, line_color="#10b981", annotation_text=f"P50: {_format_usd_millions(mc.npv_p50_usd)}")
        fig_mc.update_layout(
            xaxis_title="Net Present Value [USD Millions]",
            yaxis_title="Frequency [Trials]",
            height=410,
            margin=dict(l=20, r=20, t=20, b=40),
        )
        st.plotly_chart(fig_mc, width="stretch")

    mc_cols = st.columns(4)
    mc_cols[0].metric("Probability NPV > 0", f"{mc.prob_positive_npv_pct:.1f}%")
    mc_cols[1].metric("P10 / P50 / P90 NPV", f"{_format_usd_millions(mc.npv_p50_usd)}", delta=f"P10 {_format_usd_millions(mc.npv_p10_usd)} | P90 {_format_usd_millions(mc.npv_p90_usd)}", delta_color="off")
    mc_cols[2].metric("P10 / P50 / P90 IRR", f"{mc.irr_p50_pct:.1f}%", delta=f"P10 {mc.irr_p10_pct:.1f}% | P90 {mc.irr_p90_pct:.1f}%", delta_color="off")
    mc_cols[3].metric("P10 / P50 / P90 LCOB", f"${mc.lcob_p50_usd_t:,.0f}/t", delta=f"P10 ${mc.lcob_p10_usd_t:,.0f} | P90 ${mc.lcob_p90_usd_t:,.0f}", delta_color="off")

    st.subheader("Auditable Bare-Module CAPEX Schedule (CEPCI = 800)")
    capex_rows = []
    for eq_name, fob_v in tea.capex.fob_equipment_usd.items():
        capex_rows.append({
            "Unit Operation / Subsystem": eq_name,
            "Purchased FOB [USD]": f"${fob_v:,.0f}",
            "Bare-Module C_BM [USD]": f"${tea.capex.bare_module_usd[eq_name]:,.0f}",
            "Correlation & Engineering Reference": tea.capex.literature_sources[eq_name],
        })
    st.table(capex_rows)

    c_left, c_right = st.columns([1.4, 1.0])
    with c_left:
        st.markdown(
            f"**Capital Roll-Up:** Purchased FOB `${tea.capex.fob_subtotal_usd:,.0f}` → "
            f"Bare-Module $\\sum C_{{BM}}$ `${tea.capex.bare_module_subtotal_usd:,.0f}` → "
            f"Brownfield Process ISBL (+25%) `${tea.capex.fci_process_isbl_usd:,.0f}` → "
            f"Contingency & Contractor Fee (+18%) `${tea.capex.contingency_fee_usd:,.0f}` → "
            f"Finishing & Feed Storage `${tea.capex.finishing_and_storage_usd:,.0f}` → "
            f"**Fixed Capital (FCI) `${tea.capex.fci_total_usd:,.0f}`** + Working Capital `${tea.capex.working_capital_usd:,.0f}` = "
            f"**Total Capital Investment `${tea.capex.total_capital_investment_usd:,.0f}`**."
        )
    with c_right:
        st.download_button(
            label="📥 Download 12-Year DCF Cash-Flow Schedule (CSV)",
            data=_cashflow_csv_bytes(tea.cash_flow_table),
            file_name=f"pyrolysis_cdr_dcf_{dry_feed_tph:.1f}tph.csv",
            mime="text/csv",
        )


# === TAB 4: CARBON REMOVAL (CDR / ISO-14040 LCA) ===
with tab_cdr:
    cdr_c1, cdr_c2 = st.columns([1.2, 1.0])

    with cdr_c1:
        st.subheader("Cradle-to-Gate Carbon Removal Waterfall [tCO₂e / t Biochar]")
        labile_loss = -(plant.gross_stored_tco2_per_t_char - plant.permanent_tco2_per_t_char)
        fig_cdr = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=["absolute", "relative", "relative", "relative", "relative", "total"],
                x=[
                    "Gross Biogenic CO₂",
                    "100-Yr Labile Decay",
                    "Scope 1 Start-up/Aux Gas",
                    "Scope 2 Grid Power",
                    "Scope 3 Transport/Handling",
                    "Net Certifiable CDR",
                ],
                y=[
                    plant.gross_stored_tco2_per_t_char,
                    labile_loss,
                    -plant.scope1_fuel_tco2_per_t_char,
                    -plant.scope2_elec_tco2_per_t_char,
                    -plant.scope3_logistics_tco2_per_t_char,
                    plant.net_cdr_tco2_per_t_char,
                ],
                decreasing=dict(marker=dict(color="#ef4444")),
                increasing=dict(marker=dict(color="#3b82f6")),
                totals=dict(marker=dict(color="#10b981")),
                text=[
                    f"+{plant.gross_stored_tco2_per_t_char:.2f}",
                    f"{labile_loss:.2f}",
                    f"-{plant.scope1_fuel_tco2_per_t_char:.3f}",
                    f"-{plant.scope2_elec_tco2_per_t_char:.3f}",
                    f"-{plant.scope3_logistics_tco2_per_t_char:.3f}",
                    f"{plant.net_cdr_tco2_per_t_char:.2f} tCO₂e/t",
                ],
                textposition="outside",
            )
        )
        fig_cdr.update_layout(
            yaxis_title="tCO₂e per tonne dry biochar",
            height=410,
            margin=dict(l=20, r=20, t=25, b=40),
            yaxis=dict(range=[0, plant.gross_stored_tco2_per_t_char * 1.2]),
        )
        st.plotly_chart(fig_cdr, width="stretch")

    with cdr_c2:
        st.subheader("Permanence & Auxiliary Electrical Breakdown")
        lcoc_txt = f"${tea.net_lcoc_usd_tco2:,.0f} / tCO₂e" if not np.isnan(tea.net_lcoc_usd_tco2) else "N/A"
        st.markdown(
            f"- **Molar $H/C_{{\\text{{org}}}}$ Ratio:** `{plant.molar_H_C_org:.3f}` "
            f"({'✅ Meets < 0.70 Puro.earth / WBC threshold' if plant.cdr_eligible else '❌ Exceeds 0.70 threshold'})\n"
            f"- **100-Year Permanence Factor ($f_{{\\text{{perm}}}}$):** `{plant.permanence_factor_100yr*100:.1f}%`\n"
            f"- **Annual Certifiable Removal:** `{tea.annual_net_cdr_tco2:,.0f} tCO₂e / yr`\n"
            f"- **Net Cost per Tonne $\\text{{CO}}_2$ Removed (after char sales):** `{lcoc_txt}`"
        )
        elec_rows = [
            {"Subsystem": "Biomass Hammer Milling (<1 mm)", "Load [kW]": f"{plant.power_milling_kW:.1f}"},
            {"Subsystem": "Rotary Dryer Drive & ID Fan", "Load [kW]": f"{plant.power_dryer_kW:.1f}"},
            {"Subsystem": "Combustion Air Blower & High-T Recirc Fan", "Load [kW]": f"{plant.power_blowers_kW:.1f}"},
            {"Subsystem": "Rotary Kiln VFD Drive & Airlocks", "Load [kW]": f"{plant.power_kiln_handling_kW:.1f}"},
            {"Subsystem": "Water-Jacketed Screw Cooler & Controls", "Load [kW]": f"{plant.power_char_cooling_kW:.1f}"},
            {"Subsystem": "Total Plant Electrical Demand", "Load [kW]": f"{plant.power_total_kW:.1f} ({plant.specific_electricity_kWh_t_char:.0f} kWh/t char)"},
        ]
        st.table(elec_rows)
