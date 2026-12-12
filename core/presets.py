"""
Feedstock physicochemical presets, commercial market scenarios, and regional
financial benchmarks for the Autothermal Biomass Pyrolysis & Biochar CDR Simulator.

Primary experimental validation reference for Sugarcane Bagasse preset:
- TGA kinetics (LECO TGA701, ASTM D7582), Parr 6200 bomb calorimetry (ASTM D240),
  LECO CHN628 elemental analysis (ASTM D3176), and 1D/Aspen Plus V15 iterative
  validation (Mircoli, 2026).
"""

from dataclasses import dataclass


@dataclass
class FeedstockSpec:
    """Physicochemical, kinetic, and elemental properties of biomass & derived biochar."""

    id: str
    name: str
    subtitle: str

    # Single-step apparent Arrhenius kinetics from TGA: dx/dt = A * exp(-Ea/(R*T)) * (1 - x)^n
    A_preexp_s: float = 83.505          # [1/s]
    Ea_J_mol: float = 49_950.0          # [J/mol]
    n_order: float = 1.77               # [-]
    R_gas: float = 8.314                # [J/(mol·K)]

    # Mass yield of dry biochar per kg dry convertible biomass
    char_yield_dry: float = 0.298634    # [kg char / kg dry feed]

    # Granular & particle physical properties
    particle_density_kg_m3: float = 1470.0
    bed_porosity: float = 0.70
    dp_feed_m: float = 0.000885         # [m] mass-weighted mean particle size (feed)
    dp_char_m: float = 0.000291         # [m] mass-weighted mean particle size (char)
    repose_angle_rad: float = 0.657989  # [rad] dynamic angle of repose (37.7 deg)

    # Solid & radiative thermal properties
    cp_feed_J_kgK: float = 1400.0
    k_bed_W_mK: float = 0.05
    chi_film: float = 0.10
    eps_wall: float = 0.80
    eps_feed: float = 0.85
    eps_char: float = 0.95
    eps_gas: float = 0.20

    # Heating values (dry basis) and moisture levels (wet basis)
    hhv_feed_MJ_kg: float = 17.60
    hhv_char_MJ_kg: float = 24.105
    raw_moisture_wb: float = 0.50       # [kg H2O / kg wet feed] as-received
    kiln_inlet_moisture_wb: float = 0.06  # [kg H2O / kg dried feed] entering kiln

    # Dry-basis biochar ultimate analysis (mass fractions)
    frac_C_char: float = 0.61455
    frac_H_char: float = 0.03082
    frac_N_char: float = 0.00365
    frac_S_char: float = 0.00354
    frac_O_char: float = 0.34744

    @property
    def bulk_density_kg_m3(self) -> float:
        """Bulk density of granular biomass bed [kg/m3]."""
        return self.particle_density_kg_m3 * (1.0 - self.bed_porosity)

    @property
    def molar_H_C_org(self) -> float:
        """Molar H/C_org ratio of biochar (Puro.earth / WBC / IBI permanence threshold < 0.70)."""
        return (self.frac_H_char / 1.008) / max(self.frac_C_char / 12.011, 1e-9)

    @property
    def molar_O_C_org(self) -> float:
        """Molar O/C_org ratio of biochar."""
        return (self.frac_O_char / 15.999) / max(self.frac_C_char / 12.011, 1e-9)


def get_feedstock_presets() -> dict[str, FeedstockSpec]:
    """Curated industrial biomass feedstocks with realistic kinetics and ultimate analyses."""
    return {
        "bagasse": FeedstockSpec(
            id="bagasse",
            name="Sugarcane Bagasse (TGA & Pilot Validated)",
            subtitle="Experimental LECO TGA701 kinetics + pilot rotary/fixed-bed char characterization",
            A_preexp_s=83.505,
            Ea_J_mol=49_950.0,
            n_order=1.77,
            char_yield_dry=0.298634,
            particle_density_kg_m3=1470.0,
            bed_porosity=0.70,
            dp_feed_m=0.000885,
            dp_char_m=0.000291,
            repose_angle_rad=0.657989,
            hhv_feed_MJ_kg=17.60,
            hhv_char_MJ_kg=24.105,
            raw_moisture_wb=0.50,
            kiln_inlet_moisture_wb=0.06,
            frac_C_char=0.61455,
            frac_H_char=0.03082,
            frac_N_char=0.00365,
            frac_S_char=0.00354,
            frac_O_char=0.34744,
        ),
        "woody_pine": FeedstockSpec(
            id="woody_pine",
            name="Woody Forestry Residue / Pine Chips (US / EU)",
            subtitle="Low-ash softwood chips; higher fixed carbon and lower H/C_org permanence ratio",
            A_preexp_s=145.0,
            Ea_J_mol=56_200.0,
            n_order=1.65,
            char_yield_dry=0.2850,
            particle_density_kg_m3=1510.0,
            bed_porosity=0.64,
            dp_feed_m=0.00140,
            dp_char_m=0.00052,
            repose_angle_rad=0.6283,  # ~36 deg
            hhv_feed_MJ_kg=19.20,
            hhv_char_MJ_kg=28.40,
            raw_moisture_wb=0.38,
            kiln_inlet_moisture_wb=0.07,
            frac_C_char=0.7650,
            frac_H_char=0.0295,
            frac_N_char=0.0025,
            frac_S_char=0.0005,
            frac_O_char=0.2025,
        ),
        "corn_stover": FeedstockSpec(
            id="corn_stover",
            name="Corn Stover / Cereal Straw (Ag-Residue CDR)",
            subtitle="Baled agricultural harvest residue; lower field moisture, higher ash/alkali content",
            A_preexp_s=98.0,
            Ea_J_mol=51_800.0,
            n_order=1.70,
            char_yield_dry=0.3050,
            particle_density_kg_m3=1430.0,
            bed_porosity=0.72,
            dp_feed_m=0.00095,
            dp_char_m=0.00033,
            repose_angle_rad=0.6632,  # ~38 deg
            hhv_feed_MJ_kg=17.30,
            hhv_char_MJ_kg=23.80,
            raw_moisture_wb=0.25,
            kiln_inlet_moisture_wb=0.06,
            frac_C_char=0.6020,
            frac_H_char=0.0305,
            frac_N_char=0.0055,
            frac_S_char=0.0018,
            frac_O_char=0.3602,
        ),
    }


@dataclass
class CommercialBenchmark:
    """Market pricing and regional financial parameters [real 2026 USD]."""

    id: str
    name: str
    region_label: str
    operating_hours_yr: float
    cold_startups_yr: int
    feedstock_cost_wet_usd_t: float
    storage_handling_wet_usd_t: float
    storage_pad_capex_usd: float
    storage_loss_frac: float

    biochar_price_usd_t: float
    enable_cdr_credits: bool
    cdr_credit_price_usd_tco2: float
    annual_mrv_cost_usd: float
    finishing_capex_usd: float
    finishing_opex_usd_t: float

    wacc_real: float
    corporate_tax_rate: float
    gross_receipts_tax_rate: float
    electricity_usd_kwh: float
    natural_gas_usd_mmbtu: float
    operator_cost_usd_yr: float
    supervisor_cost_usd_yr: float
    grid_emission_factor_kgco2_kwh: float


def get_commercial_benchmarks() -> dict[str, CommercialBenchmark]:
    """Preset commercial & jurisdictional benchmarks for instant client scenario comparison."""
    return {
        "us_eu_cdr": CommercialBenchmark(
            id="us_eu_cdr",
            name="US / EU Voluntary CDR + Soil Amendment (Puro.earth / Isometric)",
            region_label="North America / Western Europe",
            operating_hours_yr=7800.0,
            cold_startups_yr=14,
            feedstock_cost_wet_usd_t=22.0,
            storage_handling_wet_usd_t=4.0,
            storage_pad_capex_usd=220_000.0,
            storage_loss_frac=0.03,
            biochar_price_usd_t=260.0,
            enable_cdr_credits=True,
            cdr_credit_price_usd_tco2=150.0,
            annual_mrv_cost_usd=28_000.0,
            finishing_capex_usd=75_000.0,
            finishing_opex_usd_t=18.0,
            wacc_real=0.095,
            corporate_tax_rate=0.24,
            gross_receipts_tax_rate=0.0,
            electricity_usd_kwh=0.095,
            natural_gas_usd_mmbtu=4.20,
            operator_cost_usd_yr=58_000.0,
            supervisor_cost_usd_yr=88_000.0,
            grid_emission_factor_kgco2_kwh=0.32,
        ),
        "latam_mill_cdr": CommercialBenchmark(
            id="latam_mill_cdr",
            name="LatAm Sugar/Bioethanol Mill Co-Location (Surplus Bagasse + CDR)",
            region_label="Latin America (Brazil / Argentina Brownfield Mill)",
            operating_hours_yr=7800.0,
            cold_startups_yr=18,
            feedstock_cost_wet_usd_t=8.0,
            storage_handling_wet_usd_t=5.5,
            storage_pad_capex_usd=260_000.0,
            storage_loss_frac=0.04,
            biochar_price_usd_t=240.0,
            enable_cdr_credits=True,
            cdr_credit_price_usd_tco2=135.0,
            annual_mrv_cost_usd=25_000.0,
            finishing_capex_usd=65_000.0,
            finishing_opex_usd_t=18.0,
            wacc_real=0.12,
            corporate_tax_rate=0.35,
            gross_receipts_tax_rate=0.03,
            electricity_usd_kwh=0.085,
            natural_gas_usd_mmbtu=4.50,
            operator_cost_usd_yr=16_500.0,
            supervisor_cost_usd_yr=28_000.0,
            grid_emission_factor_kgco2_kwh=0.35,
        ),
        "biocarbon_precursor": CommercialBenchmark(
            id="biocarbon_precursor",
            name="Specialty Activated-Carbon Precursor / Metallurgical Biocarbon",
            region_label="Industrial Specialty Market (No Carbon Credit Dependency)",
            operating_hours_yr=7800.0,
            cold_startups_yr=15,
            feedstock_cost_wet_usd_t=16.0,
            storage_handling_wet_usd_t=4.5,
            storage_pad_capex_usd=240_000.0,
            storage_loss_frac=0.03,
            biochar_price_usd_t=480.0,
            enable_cdr_credits=False,
            cdr_credit_price_usd_tco2=0.0,
            annual_mrv_cost_usd=0.0,
            finishing_capex_usd=110_000.0,
            finishing_opex_usd_t=25.0,
            wacc_real=0.10,
            corporate_tax_rate=0.27,
            gross_receipts_tax_rate=0.0,
            electricity_usd_kwh=0.090,
            natural_gas_usd_mmbtu=4.30,
            operator_cost_usd_yr=32_000.0,
            supervisor_cost_usd_yr=52_000.0,
            grid_emission_factor_kgco2_kwh=0.33,
        ),
    }
