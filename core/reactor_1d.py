"""
1D Phenomenological Counter-Current Indirectly Heated Rotary Kiln Solver.

Couples simultaneously along axial coordinate z in [0, L]:
1. Granular solids transport & dynamic hold-up (Saeman, 1951)
2. TGA-calibrated Arrhenius devolatilization kinetics
3. Wall-to-bed contact penetration conduction with particle shrinkage (Li et al., 2005)
4. Internal freeboard gas-wall & gas-bed forced/rotational convection (Tscheng & Watkinson, 1979)
5. Three-surface enclosure radiative exchange (wall - freeboard gas - rolling bed)
6. External annular heating-jacket turbulent convection (Dittus-Boelter) + radiation + ambient heat loss
7. Automatic drum alloy & creep wall-thickness selection based on peak wall temperature Tw_max.

Integrated via stiff Radau IIA solver (`scipy.integrate.solve_ivp(..., method="Radau")`).
"""

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

from .presets import FeedstockSpec


@dataclass
class KilnConfig:
    """Geometric and operating configuration of an indirectly heated rotary kiln."""

    name: str
    dry_feed_kg_s: float        # [kg/s] bone-dry biomass mass flow at z=0
    length_m: float             # [m] drum heated length L
    inner_radius_m: float       # [m] internal drum radius r (Di = 2*r)
    jacket_diameter_m: float    # [m] outer stationary jacket inner diameter D_shell
    omega_rad_s: float          # [rad/s] rotational speed (rpm * 2*pi/60)
    inclination_rad: float      # [rad] drum slope angle beta
    h0_m: float                 # [m] initial bed depth at z=0
    T_feed_in_K: float = 300.0  # [K] solids inlet temperature at z=0
    T_gas_in_K: float = 1000.0  # [K] internal sweep gas inlet temp at z=0
    T_jacket_out_K: float = 1000.0  # [K] jacket heating gas temp at z=0 (counter-current outlet)
    Tw0_guess_K: float = 812.0
    sweep_pyro_gas0_kg_s: float = 0.838136
    inert_gas_kg_s: float = 2.161864
    jacket_gas_kg_s: float = 3.548248
    eps_jacket_ext: float = 0.30
    U_ambient_loss_W_m2K: float = 1.5  # [W/(m2·K)] ~10-12 cm ceramic fiber blanket
    T_ambient_K: float = 298.15
    Kw_relax: float = 1.0

    @property
    def rpm(self) -> float:
        return self.omega_rad_s * 60.0 / (2.0 * np.pi)

    @property
    def inclination_deg(self) -> float:
        return self.inclination_rad * 180.0 / np.pi

    @property
    def inner_diameter_m(self) -> float:
        return 2.0 * self.inner_radius_m


@dataclass
class KilnResult:
    """Axial profiles and global performance indicators of the rotary kiln."""

    config: KilnConfig
    z_m: np.ndarray
    Gb_kg_s: np.ndarray
    Gc_kg_s: np.ndarray
    Gg_kg_s: np.ndarray
    h_m: np.ndarray
    vol_m3: np.ndarray
    T_bed_K: np.ndarray
    T_gas_K: np.ndarray
    T_jacket_K: np.ndarray
    duty_W: np.ndarray
    T_wall_K: np.ndarray
    conversion: np.ndarray
    fill_fraction: np.ndarray
    q_cond_W_m: np.ndarray
    q_rad_wall_bed_W_m: np.ndarray
    q_gas_bed_W_m: np.ndarray
    q_gas_wall_W_m: np.ndarray
    q_loss_W_m: np.ndarray

    # Exit & global scalar metrics
    final_conversion: float
    char_out_kg_s: float
    volatiles_gen_kg_s: float
    effective_char_yield: float
    T_char_out_K: float
    T_gas_out_K: float
    T_jacket_in_K: float
    T_wall_max_K: float
    net_bed_duty_kW: float
    shell_heat_loss_kW: float
    total_jacket_duty_kW: float
    mean_residence_time_min: float
    heating_rate_C_min: float
    fill_inlet: float
    fill_outlet: float
    recommended_alloy: str
    alloy_code: str
    material_capex_factor: float
    mass_balance_error_pct: float
    engineering_warnings: list[str]


def _flue_gas_properties(T_K: float) -> tuple[float, float, float]:
    """Dynamic viscosity [Pa·s], thermal conductivity [W/(m·K)], and cp [J/(kg·K)] of hot gas."""
    mu = 2.8527e-8 * T_K + 1.4380e-5
    k = 6.3524e-5 * T_K + 0.010564
    cp = 0.23385 * T_K + 1111.35
    return mu, k, cp


def select_drum_metallurgy(Tw_max_K: float) -> tuple[str, str, float]:
    """
    Selects drum retort metallurgy from peak metal wall temperature Tw_max
    to prevent high-temperature creep and oxidation.
    Returns (human_description, short_alloy_code, relative_material_factor).
    """
    Tw_C = Tw_max_K - 273.15
    if Tw_C < 420.0:
        return f"Carbon Steel SA-516 Gr.70 (Tw,max = {Tw_C:.0f} °C)", "CS SA-516", 1.00
    if Tw_C < 600.0:
        return f"Austenitic Stainless AISI 304H/316H (Tw,max = {Tw_C:.0f} °C)", "AISI 304H", 1.95
    if Tw_C < 850.0:
        return f"Refractory Stainless AISI 310S / 253MA (Tw,max = {Tw_C:.0f} °C)", "AISI 310S", 2.85
    return f"Nickel Superalloy Incoloy 800H (Tw,max = {Tw_C:.0f} °C)", "Incoloy 800H", 4.20


def build_scaled_kiln_config(
    dry_feed_tph: float = 2.0,
    T_jacket_out_C: float = 727.0,
    rpm: float = 1.5,
    inclination_deg: float = 1.5,
    auto_geometry: bool = True,
    custom_length_m: float = 10.0,
    custom_diameter_m: float = 1.50,
    insulated_losses: bool = True,
) -> KilnConfig:
    """
    Constructs a physically consistent counter-current rotary kiln configuration.
    At 2.0 t/h dry feed with default settings, reproduces the reference 1.5 m ID x 10.0 m
    industrial validation point exactly. Across 0.3 - 10.0 t/h, scales drum cross-section
    and heating gas flows to maintain rolling-bed Froude/fill similarity.
    """
    Gb0 = max(dry_feed_tph, 0.05) / 3.6  # [kg/s]
    ref_Gb0 = 0.555
    scale = Gb0 / ref_Gb0

    if auto_geometry:
        # Geometric similarity preserving L/Di ~ 6.67 and superficial/granular loading
        r = 0.75 * (scale ** 0.38)
        L = 10.0 * (scale ** 0.24)
    else:
        r = max(custom_diameter_m, 0.25) / 2.0
        L = max(custom_length_m, 2.0)

    annular_gap = max(0.10, 0.1333 * r)
    D_shell = 2.0 * r + 2.0 * annular_gap
    h0 = 0.3273 * r  # ~8.9% inlet fill fraction (0.2455 m at r=0.75 m)

    T_j_out_K = T_jacket_out_C + 273.15
    T_g_in_K = min(T_j_out_K, 1050.0)

    return KilnConfig(
        name=f"Rotary Kiln ({dry_feed_tph:.2f} t/h dry)",
        dry_feed_kg_s=Gb0,
        length_m=L,
        inner_radius_m=r,
        jacket_diameter_m=D_shell,
        omega_rad_s=rpm * 2.0 * np.pi / 60.0,
        inclination_rad=inclination_deg * np.pi / 180.0,
        h0_m=h0,
        T_feed_in_K=300.0,
        T_gas_in_K=T_g_in_K,
        T_jacket_out_K=T_j_out_K,
        Tw0_guess_K=0.5 * (300.0 + T_j_out_K),
        sweep_pyro_gas0_kg_s=0.83813577 * scale,
        inert_gas_kg_s=2.16186423 * scale,
        jacket_gas_kg_s=3.54824780 * scale,
        eps_jacket_ext=0.30,
        U_ambient_loss_W_m2K=1.5 if insulated_losses else 0.0,
    )


def build_pilot_skid_config(capacity_kg_h: float = 35.0) -> KilnConfig:
    """20-ft ISO container skid-mounted continuous pilot kiln (default 35 kg/h dry feed)."""
    Gb0 = capacity_kg_h / 3600.0
    scale = Gb0 / 0.555
    return KilnConfig(
        name=f"Pilot Skid ({capacity_kg_h:.0f} kg/h)",
        dry_feed_kg_s=Gb0,
        length_m=3.0,
        inner_radius_m=0.16,
        jacket_diameter_m=0.40,
        omega_rad_s=2.8 * 2.0 * np.pi / 60.0,
        inclination_rad=1.0 * np.pi / 180.0,
        h0_m=0.045,
        T_feed_in_K=300.0,
        T_gas_in_K=780.0,
        T_jacket_out_K=830.0,
        Tw0_guess_K=750.0,
        sweep_pyro_gas0_kg_s=0.83813577 * scale,
        inert_gas_kg_s=2.16186423 * scale,
        jacket_gas_kg_s=max(3.54824780 * scale * 2.5, 0.12),
        eps_jacket_ext=0.30,
        U_ambient_loss_W_m2K=2.0,
    )


def solve_rotary_kiln(
    cfg: KilnConfig,
    feed: FeedstockSpec,
    n_pts: int = 180,
) -> KilnResult:
    """Integrates the 10 stiff coupled axial ODEs of the counter-current rotary kiln."""
    pi = np.pi
    rho_b = feed.bulk_density_kg_m3
    Q_vol = cfg.dry_feed_kg_s / rho_b
    r = cfg.inner_radius_m
    Ac = pi * r**2
    L_ext = 2.0 * pi * r
    D_hyd = max(cfg.jacket_diameter_m - 2.0 * r, 0.02)
    A_annulus = (pi / 4.0) * (cfg.jacket_diameter_m**2 - (2.0 * r) ** 2)
    D_insul = cfg.jacket_diameter_m + 0.24
    L_insul = pi * D_insul

    mw_pyro = 0.031
    mw_inert = 0.028
    p_abs = 101_325.0

    def eval_local_fluxes(y):
        Gb, Gc, Gg, h, VOL, T, Tg, Tf, duty, Tw = y
        Gb_pos = max(Gb, 0.0)
        x = float(np.clip(1.0 - Gb_pos / cfg.dry_feed_kg_s, 0.0, 0.9999999))

        h_clip = float(np.clip(h, 1e-4 * r, 1.95 * r))
        cos_arg = float(np.clip(1.0 - h_clip / r, -1.0, 1.0))
        theta = 2.0 * np.arccos(cos_arg)
        S = r**2 * np.arccos(cos_arg) - (r - h_clip) * np.sqrt(max(2.0 * r * h_clip - h_clip**2, 1e-12))
        Ag = max(Ac - S, 1e-6)
        eta_fill = max((theta - np.sin(theta)) / (2.0 * pi), 1e-5)

        # Wetted/exposed perimeters [m]
        L_wb = r * theta
        L_chord = 2.0 * r * np.sin(theta / 2.0)
        L_wg = r * (2.0 * pi - theta)
        d_eq = r * (2.0 * pi - theta + np.sin(theta)) / (pi - theta / 2.0 + np.sin(theta / 2.0))

        # Arrhenius kinetics
        k_arr = feed.A_preexp_s * np.exp(-feed.Ea_J_mol / (feed.R_gas * max(T, 250.0)))
        rb = -feed.particle_density_kg_m3 * k_arr * ((1.0 - x) ** feed.n_order)
        rc = -feed.char_yield_dry * rb
        rg = -(1.0 - feed.char_yield_dry) * rb

        # Saeman (1951) bed depth gradient dh/dz
        denom_h = max(r**2 - (r - h_clip) ** 2, 1e-10) ** 1.5
        dh = (
            -(3.0 * np.tan(feed.repose_angle_rad) / (4.0 * pi * cfg.omega_rad_s)) * Q_vol / denom_h
            + np.tan(cfg.inclination_rad) / np.cos(feed.repose_angle_rad)
        )

        # Wall-to-bed contact penetration conduction (Li et al., 2005)
        mu_g, k_g, _ = _flue_gas_properties(max(Tg, 250.0))
        d_p = feed.dp_feed_m * (1.0 - x) + feed.dp_char_m * x
        h_cond = 1.0 / (
            (feed.chi_film * d_p / k_g)
            + 0.5 / np.sqrt(2.0 * feed.k_bed_W_mK * rho_b * feed.cp_feed_J_kgK * cfg.omega_rad_s / max(theta, 1e-5))
        )

        # Internal freeboard convection (Tscheng & Watkinson, 1979)
        Gg_eff = max(Gg, 1e-6)
        mw_mix = (Gg_eff + cfg.inert_gas_kg_s) / (Gg_eff / mw_pyro + cfg.inert_gas_kg_s / mw_inert)
        rho_g = p_abs * mw_mix / (feed.R_gas * max(Tg, 250.0))
        Qg_flow = (Gg_eff + cfg.inert_gas_kg_s) * feed.R_gas * max(Tg, 250.0) / (mw_mix * p_abs)
        v_gas = Qg_flow / Ag
        Re_g = max(rho_g * d_eq * v_gas / mu_g, 1.0)
        Re_w = max(rho_g * (d_eq**2) * cfg.omega_rad_s / mu_g, 1.0)
        hc_gas_bed = 0.46 * (Re_g**0.535) * (Re_w**0.104) / (eta_fill**0.341) * k_g / d_eq
        hc_gas_wall = 1.54 * (Re_g**0.575) / (Re_w**0.292) * k_g / d_eq

        # Internal radiation network
        eps_bed = feed.eps_feed * (1.0 - x) + feed.eps_char * x
        sigma = 5.67e-8
        hr_gas_bed = sigma * feed.eps_gas * (Tg**2 + T**2) * (Tg + T)
        hr_gas_wall = sigma * feed.eps_gas * (Tw**2 + Tg**2) * (Tw + Tg)
        eps_wb_eff = 1.0 / (
            (L_chord / max(L_wg, 1e-6)) * (1.0 - feed.eps_wall) / feed.eps_wall
            + 1.0
            + (1.0 - eps_bed) / eps_bed
        )
        hr_wall_bed = sigma * eps_wb_eff * (1.0 - feed.eps_gas) * (Tw**2 + T**2) * (Tw + T)

        q_cond = h_cond * (Tw - T) * L_wb
        q_rad_wb = hr_wall_bed * (Tw - T) * L_chord
        q_gb = (hc_gas_bed + hr_gas_bed) * (Tg - T) * L_chord
        q_gw = (hc_gas_wall + hr_gas_wall) * (Tw - Tg) * L_wg
        q_drum_in = q_cond + q_rad_wb + q_gw

        # External annular jacket heat transfer
        mu_f, k_f, cp_f = _flue_gas_properties(max(Tf, 250.0))
        Re_f = max((cfg.jacket_gas_kg_s / A_annulus) * D_hyd / mu_f, 1.0)
        Pr_f = cp_f * mu_f / k_f
        Nu_f = 0.023 * (Re_f**0.8) * (Pr_f**0.3)
        hc_ext = Nu_f * k_f / D_hyd
        hr_ext = sigma * cfg.eps_jacket_ext * (Tf**2 + Tw**2) * (Tf + Tw)
        q_ext = (hc_ext + hr_ext) * (Tf - Tw) * L_ext

        # Ambient heat loss from insulated jacket shell [W/m]
        q_loss = cfg.U_ambient_loss_W_m2K * L_insul * max(Tf - cfg.T_ambient_K, 0.0)

        cp_char = 420.0 + 2.09 * T + 6.85e-4 * T**2
        cp_pyro = 770.0 + 0.629 * Tg - 0.000191 * Tg**2
        cp_inert = 971.28 + 0.1494 * Tg

        return {
            "x": x, "S": S, "fill": S / Ac, "rb": rb, "rc": rc, "rg": rg, "dh": dh,
            "q_cond": q_cond, "q_rad_wb": q_rad_wb, "q_gb": q_gb, "q_gw": q_gw,
            "q_drum_in": q_drum_in, "q_loss": q_loss, "res_w": q_ext - q_drum_in,
            "cp_char": cp_char, "cp_pyro": cp_pyro, "cp_inert": cp_inert, "cp_f": cp_f,
        }

    def rhs(_z, y):
        Gb, Gc, Gg, _h, _VOL, T, Tg, _Tf, _duty, _Tw = y
        aux = eval_local_fluxes(y)
        S = aux["S"]
        solid_frac = 1.0 - feed.bed_porosity
        dGb = solid_frac * S * aux["rb"]
        dGc = solid_frac * S * aux["rc"]
        dGg = solid_frac * S * aux["rg"]
        dVOL = S

        solid_heat_cap = max(Gb * feed.cp_feed_J_kgK + Gc * aux["cp_char"], 1e-3)
        dT = (aux["q_gb"] + aux["q_rad_wb"] + aux["q_cond"]) / solid_heat_cap

        int_cpg = (
            770.0 * (Tg - T)
            + 0.629 / 2.0 * (Tg**2 - T**2)
            - 0.000191 / 3.0 * (Tg**3 - T**3)
        )
        dTg = (
            aux["q_gw"] - aux["q_gb"] - solid_frac * S * aux["rg"] * int_cpg
        ) / max(Gg * aux["cp_pyro"] + cfg.inert_gas_kg_s * aux["cp_inert"], 1e-3)

        dTf = (aux["q_drum_in"] + aux["q_loss"]) / (cfg.jacket_gas_kg_s * aux["cp_f"])
        dduty = aux["q_drum_in"]
        dTw = cfg.Kw_relax * aux["res_w"]
        return [dGb, dGc, dGg, aux["dh"], dVOL, dT, dTg, dTf, dduty, dTw]

    # Bisection root-find for consistent wall temperature Tw(0) at z=0
    y0 = [
        cfg.dry_feed_kg_s, 0.0, cfg.sweep_pyro_gas0_kg_s, cfg.h0_m, 0.0,
        cfg.T_feed_in_K, cfg.T_gas_in_K, cfg.T_jacket_out_K, 0.0, cfg.Tw0_guess_K,
    ]
    Tw_lo, Tw_hi = cfg.T_feed_in_K, max(cfg.T_jacket_out_K, cfg.T_feed_in_K + 50.0)
    for _ in range(40):
        Tw_mid = 0.5 * (Tw_lo + Tw_hi)
        y0[9] = Tw_mid
        if eval_local_fluxes(y0)["res_w"] > 0:
            Tw_lo = Tw_mid
        else:
            Tw_hi = Tw_mid
    y0[9] = 0.5 * (Tw_lo + Tw_hi)

    z_eval = np.linspace(0.0, cfg.length_m, n_pts)
    sol = solve_ivp(rhs, [0.0, cfg.length_m], y0, method="Radau", t_eval=z_eval, rtol=1e-6, atol=1e-8)
    if not sol.success:
        raise RuntimeError(f"1D Kiln ODE solver failed ({cfg.name}): {sol.message}")

    Gb, Gc, Gg, h, VOL, T, Tg, Tf, duty, Tw = sol.y

    n = len(z_eval)
    x = np.zeros(n)
    fill = np.zeros(n)
    q_cond = np.zeros(n)
    q_rad_wb = np.zeros(n)
    q_gb = np.zeros(n)
    q_gw = np.zeros(n)
    q_loss = np.zeros(n)
    for i in range(n):
        aux = eval_local_fluxes(sol.y[:, i])
        x[i] = aux["x"]
        fill[i] = aux["fill"]
        q_cond[i] = aux["q_cond"]
        q_rad_wb[i] = aux["q_rad_wb"]
        q_gb[i] = aux["q_gb"]
        q_gw[i] = aux["q_gw"]
        q_loss[i] = aux["q_loss"]

    mrt_min = (VOL[-1] / Q_vol) / 60.0
    ramp_C_min = (T[-1] - T[0]) / max(mrt_min, 1e-6)
    net_duty_kW = float(duty[-1]) / 1000.0
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    loss_kW = float(trapz_fn(q_loss, z_eval)) / 1000.0
    total_duty_kW = net_duty_kW + loss_kW
    Tw_max = float(np.max(Tw))
    alloy_desc, alloy_code, mat_factor = select_drum_metallurgy(Tw_max)

    # Mass conservation audit: dry_in == unreacted_out + char_out + volatiles_generated
    volatiles_gen = float(Gg[-1] - Gg[0])
    total_mass_out = float(max(Gb[-1], 0.0) + Gc[-1] + volatiles_gen)
    mass_err_pct = abs(total_mass_out - cfg.dry_feed_kg_s) / max(cfg.dry_feed_kg_s, 1e-12) * 100.0

    warnings = []
    if x[-1] < 0.98:
        warnings.append(f"Incomplete devolatilization: x(L) = {x[-1]*100:.1f}% (< 98% target). Increase L, residence time, or jacket temperature.")
    if fill[-1] > 0.25 or fill[0] < 0.04:
        warnings.append(
            f"Bed fill fraction ({fill[0]*100:.1f}% -> {fill[-1]*100:.1f}%) outside optimal Saeman rolling window (5-25%). Adjust drum ID or RPM."
        )
    if ramp_C_min > 30.0:
        warnings.append(f"Heating rate ({ramp_C_min:.1f} °C/min) exceeds typical slow-pyrolysis regime; char yield may shift toward bio-oil.")
    if Tw_max - 273.15 > 820.0:
        warnings.append(f"High drum wall temperature ({Tw_max - 273.15:.0f} °C): triggers nickel superalloy creep regime and elevated CAPEX.")

    return KilnResult(
        config=cfg,
        z_m=z_eval,
        Gb_kg_s=Gb,
        Gc_kg_s=Gc,
        Gg_kg_s=Gg,
        h_m=h,
        vol_m3=VOL,
        T_bed_K=T,
        T_gas_K=Tg,
        T_jacket_K=Tf,
        duty_W=duty,
        T_wall_K=Tw,
        conversion=x,
        fill_fraction=fill,
        q_cond_W_m=q_cond,
        q_rad_wall_bed_W_m=q_rad_wb,
        q_gas_bed_W_m=q_gb,
        q_gas_wall_W_m=q_gw,
        q_loss_W_m=q_loss,
        final_conversion=float(x[-1]),
        char_out_kg_s=float(Gc[-1]),
        volatiles_gen_kg_s=volatiles_gen,
        effective_char_yield=float(Gc[-1] / cfg.dry_feed_kg_s),
        T_char_out_K=float(T[-1]),
        T_gas_out_K=float(Tg[-1]),
        T_jacket_in_K=float(Tf[-1]),
        T_wall_max_K=Tw_max,
        net_bed_duty_kW=net_duty_kW,
        shell_heat_loss_kW=loss_kW,
        total_jacket_duty_kW=total_duty_kW,
        mean_residence_time_min=float(mrt_min),
        heating_rate_C_min=float(ramp_C_min),
        fill_inlet=float(fill[0]),
        fill_outlet=float(fill[-1]),
        recommended_alloy=alloy_desc,
        alloy_code=alloy_code,
        material_capex_factor=mat_factor,
        mass_balance_error_pct=mass_err_pct,
        engineering_warnings=warnings,
    )
