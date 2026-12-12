"""
Integrated Plant Mass, Energy, Auxiliary Power, and Carbon Dioxide Removal (CDR) Balance.

Couples the 1D rotary kiln exit streams with:
- Upstream rotary biomass dryer (recovering purge flue-gas heat above acid dew-point)
- Adiabatic pyrolysis-gas combustor / thermal oxidizer
- Auxiliary electrical loads (milling, drying, blowers, kiln drive, water-cooled screw)
- Cradle-to-gate biogenic carbon removal (ISO 14040 / IPCC / Puro.earth permanence accounting)
"""

from dataclasses import dataclass
import numpy as np

from .presets import CommercialBenchmark, FeedstockSpec
from .reactor_1d import KilnResult


@dataclass
class PlantBalance:
    """Steady-state mass, thermal, electrical, and CDR summary of the integrated plant."""

    name: str

    # Mass streams [kg/h]
    wet_feed_in_kg_h: float
    conditioned_feed_kg_h: float
    dry_feed_kg_h: float
    water_evaporated_dryer_kg_h: float
    residual_moisture_kiln_kg_h: float
    biochar_out_kg_h: float
    unreacted_biomass_kg_h: float
    pyrolysis_volatiles_kg_h: float
    combustion_air_kg_h: float
    flue_gas_total_kg_h: float
    overall_mass_closure_err_pct: float

    # Thermal balance [kW]
    chem_energy_feed_kW: float
    chem_energy_biochar_kW: float
    chem_energy_volatiles_kW: float
    combustor_useful_heat_kW: float
    kiln_total_duty_kW: float
    dryer_heat_required_kW: float
    purge_recoverable_heat_kW: float
    thermal_surplus_kW: float
    auxiliary_fuel_deficit_kW: float
    is_kiln_autothermal: bool
    is_plant_autothermal: bool
    stack_min_temp_C: float

    # Electrical balance [kW]
    power_milling_kW: float
    power_dryer_kW: float
    power_blowers_kW: float
    power_kiln_handling_kW: float
    power_char_cooling_kW: float
    power_total_kW: float
    specific_electricity_kWh_t_char: float

    # Cold start-up fuel
    startup_energy_MMBTU_per_event: float

    # Cradle-to-Gate Carbon Removal (CDR) [per tonne dry biochar]
    molar_H_C_org: float
    cdr_eligible: bool
    permanence_factor_100yr: float
    gross_stored_tco2_per_t_char: float
    permanent_tco2_per_t_char: float
    scope1_fuel_tco2_per_t_char: float
    scope2_elec_tco2_per_t_char: float
    scope3_logistics_tco2_per_t_char: float
    net_cdr_tco2_per_t_char: float

    # Energy conversion efficiency
    char_energy_retention_eff: float


def compute_plant_balance(
    kiln: KilnResult,
    feed: FeedstockSpec,
    market: CommercialBenchmark,
    combustor_efficiency: float = 0.88,
    volatile_heat_retention: float = 0.90,
    dryer_efficiency: float = 0.80,
    excess_air_frac: float = 0.35,
    logistics_kgco2_per_t_char: float = 90.0,
) -> PlantBalance:
    """Computes full plant mass/energy closure and cradle-to-gate CDR metrics."""
    Gb0 = kiln.config.dry_feed_kg_s
    Gc = kiln.char_out_kg_s
    Gb_unreact = max(float(kiln.Gb_kg_s[-1]), 0.0)
    Gvol = kiln.volatiles_gen_kg_s

    # 1. Moisture & rotary dryer balance
    w_in = float(np.clip(feed.raw_moisture_wb, 0.02, 0.75))
    w_kiln = float(np.clip(min(feed.kiln_inlet_moisture_wb, w_in), 0.01, 0.35))

    G_wet_in = Gb0 / (1.0 - w_in)
    G_cond = Gb0 / (1.0 - w_kiln)
    water_in = Gb0 * (w_in / (1.0 - w_in))
    water_kiln = Gb0 * (w_kiln / (1.0 - w_kiln))
    G_water_evap = max(water_in - water_kiln, 0.0)

    # Effective latent + sensible heat of evaporation in rotary dryer [kJ/kg H2O]
    evap_enthalpy_kJ_kg = 2550.0
    Q_dryer_kW = G_water_evap * evap_enthalpy_kJ_kg / max(dryer_efficiency, 0.3)

    # Residual moisture entering kiln adds internal vaporization duty
    Q_residual_moisture_kW = water_kiln * 2450.0
    kiln_total_duty_kW = kiln.total_jacket_duty_kW + Q_residual_moisture_kW

    # 2. Chemical energy & pyrolysis-gas thermal oxidizer
    E_feed_kW = Gb0 * feed.hhv_feed_MJ_kg * 1000.0
    E_char_kW = Gc * feed.hhv_char_MJ_kg * 1000.0
    E_unreact_kW = Gb_unreact * feed.hhv_feed_MJ_kg * 1000.0
    E_vol_kW = max(E_feed_kW - E_char_kW - E_unreact_kW, 0.0) * volatile_heat_retention
    Q_comb_useful_kW = E_vol_kW * combustor_efficiency

    stoich_air_ratio = 4.8
    G_air = Gvol * stoich_air_ratio * (1.0 + excess_air_frac)
    G_flue = Gvol + G_air + water_kiln

    # Acid dew-point stack constraint based on feedstock sulfur content
    # Higher sulfur (>0.25%) enforces >=150 °C stack temperature (72% purge recovery factor)
    if feed.frac_S_char >= 0.0025:
        stack_min_C = 150.0
        purge_recovery_frac = 0.72
    else:
        stack_min_C = 125.0
        purge_recovery_frac = 0.78

    is_kiln_auto = Q_comb_useful_kW >= kiln_total_duty_kW
    heat_after_kiln_kW = max(Q_comb_useful_kW - kiln_total_duty_kW, 0.0)
    Q_purge_avail_kW = heat_after_kiln_kW * purge_recovery_frac

    is_plant_auto = is_kiln_auto and (Q_purge_avail_kW >= Q_dryer_kW)
    if is_plant_auto:
        surplus_kW = Q_purge_avail_kW - Q_dryer_kW
        deficit_kW = 0.0
    else:
        surplus_kW = 0.0
        deficit_kiln = max(kiln_total_duty_kW - Q_comb_useful_kW, 0.0)
        deficit_dryer = max(Q_dryer_kW - Q_purge_avail_kW, 0.0)
        deficit_kW = deficit_kiln + deficit_dryer

    # Overall wet-plant mass conservation audit:
    # Wet_In + Air_In == Dryer_H2O_Evap + Solid_Char_Out + Unreacted_Solid + Flue_Gas_Out
    total_in = G_wet_in + G_air
    total_out = G_water_evap + Gc + Gb_unreact + G_flue
    plant_mass_err_pct = abs(total_out - total_in) / max(total_in, 1e-12) * 100.0

    # 3. Auxiliary electrical power [kW]
    dry_tph = Gb0 * 3.6
    pot_milling = max(28.0 * dry_tph, 1.2)
    pot_dryer = max(14.0 * (G_water_evap * 3.6), 0.8)
    pot_comp = (G_air / 1.15) * 12_000.0 / (0.68 * 1000.0)
    pot_recirc = ((kiln.config.jacket_gas_kg_s + kiln.config.inert_gas_kg_s) / 0.45) * 4500.0 / (0.65 * 1000.0)
    pot_blowers = max(pot_comp + pot_recirc, 0.7)
    ind_scale = Gb0 / 0.555
    pot_kiln = max(18.0 * (ind_scale ** 0.75), 1.0)
    pot_cooling = max(12.0 * (ind_scale ** 0.75), 0.6)
    pot_total = pot_milling + pot_dryer + pot_blowers + pot_kiln + pot_cooling

    char_tph = max(Gc * 3.6, 1e-6)
    spec_kwh_t_char = pot_total / char_tph

    # 4. Cold startup natural gas [MMBTU / event]
    preheat_h = 4.0 if Gb0 > 0.1 else 1.5
    startup_kWh = (kiln_total_duty_kW / max(combustor_efficiency, 0.5)) * 0.85 * preheat_h
    startup_MMBTU = startup_kWh * 3.41214e-3

    # 5. Cradle-to-gate Carbon Dioxide Removal (CDR) accounting
    H_C = feed.molar_H_C_org
    cdr_ok = (H_C < 0.70) and (kiln.final_conversion >= 0.90)
    # IPCC / Puro.earth 100-year permanence correlation with H/C_org (0.80 at H/C=0.60)
    f_perm = float(np.clip(1.04 - 0.40 * H_C, 0.65, 0.92)) if cdr_ok else 0.0

    gross_co2 = feed.frac_C_char * (44.01 / 12.011)
    perm_co2 = gross_co2 * f_perm

    # Scope 1: startup gas + any auxiliary thermal deficit (EPA NG factor ~ 53.06 kg CO2 / MMBTU)
    annual_char_t = max(char_tph * market.operating_hours_yr, 1.0)
    deficit_mmbtu_hr = (deficit_kW / 0.85) * 3.41214e-3
    annual_ng_mmbtu = market.cold_startups_yr * startup_MMBTU + deficit_mmbtu_hr * market.operating_hours_yr
    scope1_tco2 = (annual_ng_mmbtu * 53.06 / 1000.0) / annual_char_t

    # Scope 2: grid electricity
    scope2_tco2 = (spec_kwh_t_char * market.grid_emission_factor_kgco2_kwh) / 1000.0

    # Scope 3: feedstock transport & handling
    scope3_tco2 = logistics_kgco2_per_t_char / 1000.0

    net_cdr = max(perm_co2 - (scope1_tco2 + scope2_tco2 + scope3_tco2), 0.0) if cdr_ok else 0.0

    return PlantBalance(
        name=kiln.config.name,
        wet_feed_in_kg_h=G_wet_in * 3600.0,
        conditioned_feed_kg_h=G_cond * 3600.0,
        dry_feed_kg_h=Gb0 * 3600.0,
        water_evaporated_dryer_kg_h=G_water_evap * 3600.0,
        residual_moisture_kiln_kg_h=water_kiln * 3600.0,
        biochar_out_kg_h=Gc * 3600.0,
        unreacted_biomass_kg_h=Gb_unreact * 3600.0,
        pyrolysis_volatiles_kg_h=Gvol * 3600.0,
        combustion_air_kg_h=G_air * 3600.0,
        flue_gas_total_kg_h=G_flue * 3600.0,
        overall_mass_closure_err_pct=plant_mass_err_pct,
        chem_energy_feed_kW=E_feed_kW,
        chem_energy_biochar_kW=E_char_kW,
        chem_energy_volatiles_kW=E_vol_kW,
        combustor_useful_heat_kW=Q_comb_useful_kW,
        kiln_total_duty_kW=kiln_total_duty_kW,
        dryer_heat_required_kW=Q_dryer_kW,
        purge_recoverable_heat_kW=Q_purge_avail_kW,
        thermal_surplus_kW=surplus_kW,
        auxiliary_fuel_deficit_kW=deficit_kW,
        is_kiln_autothermal=is_kiln_auto,
        is_plant_autothermal=is_plant_auto,
        stack_min_temp_C=stack_min_C,
        power_milling_kW=pot_milling,
        power_dryer_kW=pot_dryer,
        power_blowers_kW=pot_blowers,
        power_kiln_handling_kW=pot_kiln,
        power_char_cooling_kW=pot_cooling,
        power_total_kW=pot_total,
        specific_electricity_kWh_t_char=spec_kwh_t_char,
        startup_energy_MMBTU_per_event=startup_MMBTU,
        molar_H_C_org=H_C,
        cdr_eligible=cdr_ok,
        permanence_factor_100yr=f_perm,
        gross_stored_tco2_per_t_char=gross_co2,
        permanent_tco2_per_t_char=perm_co2,
        scope1_fuel_tco2_per_t_char=scope1_tco2,
        scope2_elec_tco2_per_t_char=scope2_tco2,
        scope3_logistics_tco2_per_t_char=scope3_tco2,
        net_cdr_tco2_per_t_char=net_cdr,
        char_energy_retention_eff=E_char_kW / max(E_feed_kW, 1e-6),
    )
