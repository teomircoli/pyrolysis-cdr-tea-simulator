# Autothermal Biomass Pyrolysis & Biochar CDR — 1D Process & TEA Simulator

Interactive first-principles **Process Simulation, Heat Integration, and Techno-Economic / Carbon Removal (TEA / CDR)** showcase built in Python (`SciPy`, `NumPy`, `Plotly`, `Streamlit`).

**Author:** Teo Mircoli — Chemical Engineer (Process Simulation, Thermochemical Conversion & Techno-Economic Modeling)

---

## What This Simulator Solves Live

Unlike spreadsheet-only TEA models with hardcoded yields and static heat balances, this engine couples **1D reactor transport physics** directly to **plant-wide heat recovery, metallurgy selection, Bare-Module CAPEX, and stochastic DCF risk**:

1. **1D Counter-Current Indirectly Heated Rotary Kiln (`core/reactor_1d.py`)**
   - Integrates 10 stiff coupled axial ODEs (`scipy.integrate.solve_ivp(..., method="Radau")`):
     - **Granular solids flow & dynamic hold-up:** Saeman (1951) rolling-bed transport equation.
     - **Devolatilization kinetics:** Experimental TGA-calibrated Arrhenius power-law kinetics.
     - **Multimode heat transfer:** Wall-to-bed contact penetration conduction with particle shrinkage (Li et al., 2005), internal freeboard convection (Tscheng & Watkinson, 1979), 3-surface enclosure radiation, and external annular Dittus-Boelter jacket heat transfer.
     - **Automatic ASME/ASTM drum metallurgy selection:** Computes peak metal wall temperature $T_{w,\max}$ and automatically assigns drum alloy & creep wall thickness (`SA-516 Gr.70` $\to$ `AISI 304H` $\to$ `AISI 310S` $\to$ `Incoloy 800H`).

2. **Plant Heat Integration & Acid Dew-Point Guard (`core/plant_balance.py`)**
   - Closes wet-feed rotary drying, adiabatic pyrolysis-gas combustion, and purge flue-gas heat recovery while enforcing minimum stack temperature ($\ge 125\text{–}150\,^\circ\text{C}$ as a function of char sulfur content) to prevent $\text{H}_2\text{SO}_4$ condensation.
   - Quantifies auxiliary electrical loads and **cradle-to-gate net Carbon Dioxide Removal (CDR)** per ISO 14040 / IPCC / Puro.earth permanence criteria ($H/C_{\text{org}} < 0.70$, Scope 1–3 deductions).

3. **Auditable Bare-Module CAPEX, DCF & Monte Carlo Risk (`core/tea_engine.py`)**
   - Bare-module equipment correlations updated to **CEPCI = 800** citing *Turton et al. (2018)*, *Couper et al. (2012)*, *Peters, Timmerhaus & West (2003)*, *Mani et al. (2006)*, and *U.S. EPA OAQPS*.
   - Computes **NPV, Real IRR, Discounted Payback, LCOB, Minimum Biochar Selling Price (MPSP), Net Cost per $\text{tCO}_2\text{e}$ Removed**, univariate **Tornado ($\pm 25\%$)**, and **500-trial stochastic Monte Carlo ($P_{10}/P_{50}/P_{90}$)**.

---

## Experimental & Flowsheet Validation Pedigree

The **Sugarcane Bagasse** preset is anchored on physical laboratory, pilot-reactor, and Aspen Plus V15 validation:
- **Thermogravimetric Kinetics:** LECO TGA701 (ASTM D7582) at 5 & 10 °C/min ($A = 83.505\text{ s}^{-1}$, $E_a = 49.95\text{ kJ/mol}$, $n = 1.77$, $R^2 = 0.987$).
- **Pilot Pyrolysis & Analytical Characterization:** Parr 6200 bomb calorimetry ($\text{HHV} = 24.11\text{ MJ/kg}$ d.b., ASTM D240) and LECO CHN628 elemental analysis ($C = 61.46\%$, $H = 3.08\%$, $S = 0.35\%$, molar $H/C_{\text{org}} = 0.60$).
- **Simulator Cross-Check:** Converged iteratively against **Aspen Plus V15** (`HCOALGEN`/`DCOALIGT`, `RGibbs`, Peng-Robinson EOS) within $< 2.2\%$ thermal duty and $< 1.5\%$ conversion difference.

---

## Quick Start (Local & Free Cloud Deployment)

### Run Locally
```bash
python3 -m venv --without-pip --system-site-packages .venv
.venv/bin/python3 -m pip install -r requirements.txt
.venv/bin/python3 tests/verify_closure.py
.venv/bin/streamlit run app.py
```

### Deploy Free in 60 Seconds (Streamlit Community Cloud)
1. Push this folder as a public GitHub repository (e.g., `autothermal-pyrolysis-cdr-tea`).
2. Go to [share.streamlit.io](https://share.streamlit.io), select your repository and `app.py`, and click **Deploy**.
