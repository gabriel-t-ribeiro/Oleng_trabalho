"""
Generate publication-grade figures and verified simulation JSON for the
Oleng_trabalho portfolio README and GitHub Pages showcase.

Uses the repository's custom GCMMA optimizer (gcmma_simples.py) and the
physically corrected Toyota Yaris analytical model (Ben-Chaim et al., 2013).
"""

import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# Ensure repository root is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from gcmma_simples import Otimizador, ProblemaOtimizacao
from scipy_benchmark import audit_simulation, run_all_scipy_studies

# ---------------------------------------------------------------------------
# Vehicle & Route Constants (Toyota Yaris — matches main.py)
# ---------------------------------------------------------------------------
PARAMS = {
    "rd": 0.30,        # Wheel radius [m]
    "nP": 6000.0,      # Rated engine speed [rpm]
    "a": 1.0,
    "b": 1.0,
    "c": 1.0,
    "PP": 73.1,        # Peak engine power [kW]
    "mv": 1005.0,      # Vehicle mass [kg]
    "g": 9.81,         # Gravity [m/s^2]
    "fr": 0.015,       # Rolling resistance [-]
    "rho_a": 1.225,    # Air density [kg/m^3]
    "CD": 0.30,        # Drag coefficient [-]
    "Af": 1.80,        # Frontal area [m^2]
    "gamma_m": 1.08,   # Rotational inertia factor [-]
    "eta_T": 0.92,     # Drivetrain efficiency [-]
    "eta_o": 0.38,     # Peak engine efficiency [-]
    "HL": 43.4e6,      # Lower heating value [J/kg]
    "xi_ax": 3.9,      # Final drive (axle) ratio [-]
}

DELTA_S = 500.0        # Distance step [m]
TOTAL_DIST = 10_000.0  # Total route length [m]
N_STEPS = int(TOTAL_DIST / DELTA_S)

V_MIN = 50.0 / 3.6     # 13.889 m/s (50 km/h)
V_MAX = 120.0 / 3.6    # 33.333 m/s (120 km/h)
N_MIN = 1000.0         # rpm
N_MAX = 6000.0         # rpm
A_MAX = 4.0            # m/s^2

# Okabe-Ito inspired publication palette (colorblind-safe)
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_PURPLE = "#6A3D9A"
C_SLATE = "#334155"
C_MUTED = "#64748B"
C_GRID = "#E2E8F0"
C_RED = "#C0151D"


def configure_matplotlib():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.labelcolor": "#1E293B",
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.8,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "savefig.dpi": 220,
        "grid.color": C_GRID,
        "grid.linewidth": 0.65,
        "grid.linestyle": "-",
    })


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True, alpha=0.85)


def smooth_gear_ratio(v_kmh, k=0.5):
    s1 = 0.5 * (1.0 + np.tanh(k * (v_kmh - 20.0)))
    s2 = 0.5 * (1.0 + np.tanh(k * (v_kmh - 40.0)))
    s3 = 0.5 * (1.0 + np.tanh(k * (v_kmh - 60.0)))
    s4 = 0.5 * (1.0 + np.tanh(k * (v_kmh - 80.0)))
    return 3.5 + (2.1 - 3.5) * s1 + (1.4 - 2.1) * s2 + (1.0 - 1.4) * s3 + (0.8 - 1.0) * s4


def discrete_gear_ratio(v_kmh):
    v = np.asarray(v_kmh, dtype=float)
    out = np.full_like(v, 0.8)
    out[v < 80.0] = 1.0
    out[v < 60.0] = 1.4
    out[v < 40.0] = 2.1
    out[v < 20.0] = 3.5
    return out


def simulate_detailed(x, v0_ms, smooth=True, k=0.5):
    """Run full Toyota Yaris vehicle-dynamics simulation with corrected RPM units."""
    p = PARAMS
    n = len(x)

    dist = np.zeros(n + 1)
    time_s = np.zeros(n + 1)
    vel_ms = np.zeros(n + 1)
    vel_ms[0] = v0_ms
    acc = np.zeros(n + 1)
    rpms = np.zeros(n + 1)
    gears = np.zeros(n + 1)
    Pe = np.zeros(n + 1)
    Pi = np.zeros(n + 1)
    P_roll = np.zeros(n + 1)
    P_aero = np.zeros(n + 1)
    P_inert = np.zeros(n + 1)
    eta = np.zeros(n + 1)
    r_P_arr = np.zeros(n + 1)
    r_n_arr = np.zeros(n + 1)
    fuel_step = np.zeros(n + 1)

    v_curr = v0_ms
    t_curr = 0.0
    for i in range(n):
        a_val = float(x[i])
        v_next_sq = v_curr ** 2 + 2.0 * a_val * DELTA_S
        if v_next_sq < 0:
            return None

        v_next = np.sqrt(v_next_sq)
        v_avg = 0.5 * (v_curr + v_next)
        v_avg_safe = max(v_avg, 1e-3)
        dt = DELTA_S / v_avg_safe
        t_curr += dt

        v_kmh = v_avg_safe * 3.6
        xi_n = float(smooth_gear_ratio(v_kmh, k=k)) if smooth else float(discrete_gear_ratio(v_kmh))

        # Corrected RPM formula: 60/(2*pi) = 9.5493 requires v in m/s
        ni = (9.55 * v_avg_safe * p["xi_ax"] * xi_n) / p["rd"]
        r_n = ni / p["nP"]
        pe_kw = p["PP"] * (p["a"] * r_n + p["b"] * r_n ** 2 - p["c"] * r_n ** 3)

        rolling_w = p["mv"] * p["g"] * p["fr"] * v_avg_safe
        aero_w = 0.5 * p["rho_a"] * p["CD"] * p["Af"] * (v_avg_safe ** 3)
        inert_w = p["mv"] * p["gamma_m"] * a_val * v_avg_safe
        pi_kw = (1.0 / p["eta_T"]) * (rolling_w + aero_w + inert_w) / 1000.0

        if pe_kw <= 0 or pi_kw <= 0:
            r_P = 0.0
            eta_val = 0.0
            fuel_kg = 0.0
        else:
            r_P = pi_kw / pe_kw
            mu_P = 0.5968 - 0.1666 * r_P + 2.4968 * (r_P ** 2) - 2.1128 * (r_P ** 3)
            mu_n = 0.7107 + 0.9963 * r_n - 1.0582 * (r_n ** 2) + 0.3124 * (r_n ** 3)
            eta_val = max(p["eta_o"] * mu_P * mu_n, 0.0)
            if eta_val <= 0:
                fuel_kg = 0.0
            else:
                fuel_kg = (pi_kw * 1000.0 * dt) / (p["HL"] * eta_val)

        idx = i + 1
        dist[idx] = (i + 1) * DELTA_S
        time_s[idx] = t_curr
        vel_ms[idx] = v_next
        acc[idx] = a_val
        rpms[idx] = ni
        gears[idx] = xi_n
        Pe[idx] = pe_kw
        Pi[idx] = pi_kw
        P_roll[idx] = (rolling_w / p["eta_T"]) / 1000.0
        P_aero[idx] = (aero_w / p["eta_T"]) / 1000.0
        P_inert[idx] = (inert_w / p["eta_T"]) / 1000.0
        eta[idx] = eta_val
        r_P_arr[idx] = r_P
        r_n_arr[idx] = r_n
        fuel_step[idx] = fuel_kg

        v_curr = v_next

    # Fill initial marker telemetry for smooth plotting from s=0
    rpms[0] = rpms[1]
    gears[0] = gears[1]
    Pe[0] = Pe[1]
    Pi[0] = Pi[1]
    eta[0] = eta[1]
    r_P_arr[0] = r_P_arr[1]
    r_n_arr[0] = r_n_arr[1]

    fuel_cum = np.cumsum(fuel_step)
    return {
        "distance_km": dist / 1000.0,
        "time_s": time_s,
        "velocity_ms": vel_ms,
        "velocity_kmh": vel_ms * 3.6,
        "acceleration_ms2": acc,
        "rpm": rpms,
        "gear_ratio": gears,
        "Pe_kW": Pe,
        "Pi_kW": Pi,
        "P_roll_kW": P_roll,
        "P_aero_kW": P_aero,
        "P_inert_kW": P_inert,
        "p_margin_kW": Pe - Pi,
        "efficiency": eta,
        "r_P": r_P_arr,
        "r_n": r_n_arr,
        "fuel_step_kg": fuel_step,
        "fuel_cum_kg": fuel_cum,
        "total_fuel_kg": float(fuel_cum[-1]),
        "total_time_s": float(time_s[-1]),
        "l_per_100km": float((fuel_cum[-1] / 0.745) * (100.0 / (TOTAL_DIST / 1000.0))),
    }


def make_gcmma_problem(v0_ms, a_bound=0.5):
    class FuelOptimizationProblem(ProblemaOtimizacao):
        def __init__(self, config_path=None):
            self.num_steps = N_STEPS
            self.a_bound = a_bound
            self._cache_x = None
            self._cache_res = None

        def _run_cached(self, x: np.ndarray):
            if self._cache_x is not None and np.array_equal(x, self._cache_x):
                return self._cache_res
            p = PARAMS
            n = self.num_steps
            v_curr = v0_ms
            fuel = 0.0
            speeds = np.zeros(n)
            rpms = np.zeros(n)
            p_margins = np.zeros(n)

            for i in range(n):
                a_val = float(x[i])
                v_next_sq = v_curr ** 2 + 2.0 * a_val * DELTA_S
                # Smooth lower guard preserves informative finite-difference gradients
                if v_next_sq > 1.0:
                    v_next = np.sqrt(v_next_sq)
                else:
                    v_next = 1.0 + 0.5 * (v_next_sq - 1.0)
                v_eff = max(v_next, 0.5)
                v_avg = max(0.5 * (v_curr + v_eff), 0.5)
                dt = DELTA_S / v_avg
                xi_n = float(smooth_gear_ratio(v_avg * 3.6, k=0.5))
                ni = (9.55 * v_avg * p["xi_ax"] * xi_n) / p["rd"]
                r_n = ni / p["nP"]
                pe_kw = p["PP"] * (p["a"] * r_n + p["b"] * r_n ** 2 - p["c"] * r_n ** 3)
                pi_kw = (1.0 / p["eta_T"]) * (
                    p["mv"] * p["g"] * p["fr"] * v_avg
                    + 0.5 * p["rho_a"] * p["CD"] * p["Af"] * (v_avg ** 3)
                    + p["mv"] * p["gamma_m"] * a_val * v_avg
                ) / 1000.0

                if pe_kw > 0 and pi_kw > 0:
                    r_P = pi_kw / pe_kw
                    mu_P = 0.5968 - 0.1666 * r_P + 2.4968 * (r_P ** 2) - 2.1128 * (r_P ** 3)
                    mu_n = 0.7107 + 0.9963 * r_n - 1.0582 * (r_n ** 2) + 0.3124 * (r_n ** 3)
                    eta_val = max(p["eta_o"] * mu_P * mu_n, 1e-4)
                    fuel += (pi_kw * 1000.0 * dt) / (p["HL"] * eta_val)

                speeds[i] = v_next
                rpms[i] = ni
                p_margins[i] = pe_kw - pi_kw
                v_curr = v_eff

            res = (fuel, speeds, rpms, p_margins)
            self._cache_x = x.copy()
            self._cache_res = res
            return res

        def objetivo(self, x: np.ndarray) -> float:
            return self._run_cached(x)[0]

        def restricoes(self, x: np.ndarray) -> dict:
            _, speeds, rpms, p_margins = self._run_cached(x)
            g_dict = {}
            idx = 1
            for i in range(self.num_steps):
                # Dimensionless normalized constraints for well-conditioned dual updates
                g_dict[f"g{idx}"] = (V_MIN - speeds[i]) / V_MIN; idx += 1
                g_dict[f"g{idx}"] = (speeds[i] - V_MAX) / V_MAX; idx += 1
                g_dict[f"g{idx}"] = (N_MIN - rpms[i]) / N_MIN; idx += 1
                g_dict[f"g{idx}"] = (rpms[i] - N_MAX) / N_MAX; idx += 1
                g_dict[f"g{idx}"] = -p_margins[i] / PARAMS["PP"]; idx += 1
            return g_dict

        def limites(self):
            return np.full(self.num_steps, -self.a_bound), np.full(self.num_steps, self.a_bound)

        def inicial(self):
            return np.zeros(self.num_steps)

        @property
        def n_vars(self):
            return self.num_steps

        @property
        def n_restricoes(self):
            return self.num_steps * 5

    return FuelOptimizationProblem


def build_hero_banner_svg(out_path: Path, opt_90: dict, base_90: dict):
    """Create a crisp dark-slate vector hero banner for README.md."""
    saving_pct = (1.0 - opt_90["total_fuel_kg"] / base_90["total_fuel_kg"]) * 100.0

    # Normalize velocity curve for decorative telemetry waveform on the right
    xs = opt_90["distance_km"]
    ys = opt_90["velocity_kmh"]
    x_svg = 735 + (xs / 10.0) * 415
    y_svg = 232 - ((ys - 40.0) / 70.0) * 150
    path_d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in zip(x_svg, y_svg))
    area_d = path_d + f" L {x_svg[-1]:.1f},240 L {x_svg[0]:.1f},240 Z"

    # Constant 90 km/h reference line y-position
    y_90 = 232 - ((90.0 - 40.0) / 70.0) * 150
    y_50 = 232 - ((50.0 - 40.0) / 70.0) * 150

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 310" width="1200" height="310" role="img" aria-label="Vehicle Fuel Consumption Optimization using GCMMA Hero Banner">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0B1120"/>
      <stop offset="55%" stop-color="#0F172A"/>
      <stop offset="100%" stop-color="#172554"/>
    </linearGradient>
    <linearGradient id="accent" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#38BDF8"/>
      <stop offset="100%" stop-color="#34D399"/>
    </linearGradient>
    <linearGradient id="areaFill" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.32"/>
      <stop offset="100%" stop-color="#38BDF8" stop-opacity="0.02"/>
    </linearGradient>
    <pattern id="grid" width="32" height="32" patternUnits="userSpaceOnUse">
      <path d="M 32 0 L 0 0 0 32" fill="none" stroke="#1E293B" stroke-width="0.9"/>
    </pattern>
  </defs>

  <rect width="1200" height="310" rx="18" fill="url(#bg)"/>
  <rect width="1200" height="310" rx="18" fill="url(#grid)" opacity="0.55"/>

  <!-- Subtle radial glow -->
  <circle cx="960" cy="145" r="210" fill="#0284C7" opacity="0.10"/>

  <!-- Left Title Block -->
  <g font-family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif">
    <rect x="48" y="38" width="296" height="28" rx="14" fill="#1E293B" stroke="#334155" stroke-width="1"/>
    <circle cx="65" cy="52" r="4.5" fill="#34D399"/>
    <text x="78" y="56.5" fill="#CBD5E1" font-size="12" font-weight="600" letter-spacing="0.6">NONLINEAR ENGINEERING OPTIMIZATION</text>

    <text x="48" y="114" fill="#F8FAFC" font-size="38" font-weight="800" letter-spacing="-0.6">Vehicle Fuel Optimization</text>
    <text x="48" y="154" fill="url(#accent)" font-size="34" font-weight="700" letter-spacing="-0.4">with Custom GCMMA Solver</text>

    <text x="48" y="191" fill="#94A3B8" font-size="15.5">Analytical Toyota Yaris powertrain dynamics · Smooth tanh gearbox surrogate ·</text>
    <text x="48" y="213" fill="#94A3B8" font-size="15.5">Unit-verified physics (Pint) &amp; from-scratch Zillober (1993) Moving Asymptotes</text>

    <!-- Metric Pills -->
    <g transform="translate(48, 240)">
      <rect x="0" y="0" width="166" height="44" rx="10" fill="#1E293B" stroke="#334155"/>
      <text x="14" y="17" fill="#94A3B8" font-size="10.5" font-weight="600">ROUTE &amp; CONTROLS</text>
      <text x="14" y="34" fill="#F8FAFC" font-size="14" font-weight="700">10 km · 20 vars · 100 g</text>

      <rect x="180" y="0" width="174" height="44" rx="10" fill="#1E293B" stroke="#334155"/>
      <text x="194" y="17" fill="#94A3B8" font-size="10.5" font-weight="600">FUEL SAVED VS 90 KM/H</text>
      <text x="194" y="34" fill="#34D399" font-size="14" font-weight="700">−{saving_pct:.1f}% ({opt_90['total_fuel_kg']:.3f} kg)</text>

      <rect x="368" y="0" width="212" height="44" rx="10" fill="#1E293B" stroke="#334155"/>
      <text x="382" y="17" fill="#94A3B8" font-size="10.5" font-weight="600">PUBLISHED REPORT DOI</text>
      <text x="382" y="34" fill="#38BDF8" font-size="13.5" font-weight="700">10.48528/48c3-x460</text>
    </g>
  </g>

  <!-- Right Telemetry Card -->
  <g transform="translate(0, 0)" font-family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif">
    <rect x="705" y="34" width="462" height="246" rx="14" fill="#0F172A" fill-opacity="0.88" stroke="#334155" stroke-width="1.2"/>
    <text x="728" y="60" fill="#E2E8F0" font-size="13" font-weight="700">GCMMA Optimal Speed Profile (v₀ = 90 km/h → 10 km)</text>
    <text x="728" y="77" fill="#64748B" font-size="11">Toyota Yaris · 1005 kg · 73.1 kW · 5-speed smooth gearbox</text>

    <!-- Baseline 90 km/h dashed line -->
    <line x1="735" y1="{y_90:.1f}" x2="1150" y2="{y_90:.1f}" stroke="#F59E0B" stroke-width="1.3" stroke-dasharray="5,4" opacity="0.8"/>
    <text x="1032" y="{y_90 - 7:.1f}" fill="#FBBF24" font-size="10.5" font-weight="600">90 km/h cruise</text>

    <!-- Min speed 50 km/h dashed line -->
    <line x1="735" y1="{y_50:.1f}" x2="1150" y2="{y_50:.1f}" stroke="#34D399" stroke-width="1.2" stroke-dasharray="3,4" opacity="0.7"/>
    <text x="1044" y="{y_50 + 14:.1f}" fill="#34D399" font-size="10.5" font-weight="600">v_min = 50 km/h</text>

    <!-- Shaded area & optimized curve -->
    <path d="{area_d}" fill="url(#areaFill)"/>
    <path d="{path_d}" fill="none" stroke="url(#accent)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>

    <!-- Axis baseline -->
    <line x1="735" y1="240" x2="1150" y2="240" stroke="#475569" stroke-width="1"/>
    <text x="735" y="258" fill="#64748B" font-size="10.5">0 km</text>
    <text x="930" y="258" fill="#64748B" font-size="10.5">5 km</text>
    <text x="1118" y="258" fill="#64748B" font-size="10.5">10 km</text>
  </g>
</svg>
"""
    out_path.write_text(svg, encoding="utf-8")


def plot_gear_smoothing_and_efficiency_map(out_path: Path, opt_90: dict, scipy_pg50: dict | None = None):
    """2-panel figure: (A) Discrete vs tanh smooth gear ratios, (B) 2D Engine Efficiency Map."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2), gridspec_kw={"width_ratios": [1.0, 1.18]})

    # --- Panel A: Discrete vs Smooth Gear Ratios ---
    v_grid = np.linspace(5.0, 125.0, 600)
    xi_disc = discrete_gear_ratio(v_grid)
    xi_smooth_05 = smooth_gear_ratio(v_grid, k=0.5)
    xi_smooth_015 = smooth_gear_ratio(v_grid, k=0.15)

    ax1.step(v_grid, xi_disc, where="post", color=C_SLATE, lw=2.0, ls="--", label="Discrete 5-speed steps")
    ax1.plot(v_grid, xi_smooth_05, color=C_BLUE, lw=2.5, label="Smooth surrogate (k = 0.5, used in GCMMA)")
    ax1.plot(v_grid, xi_smooth_015, color=C_AMBER, lw=1.8, ls=":", label="Heavy smoothing (k = 0.15)")

    # Highlight shift thresholds in clean open whitespace below/beside each step
    for s_v, y_lbl, lbl in [(20, 0.58, "1→2"), (40, 0.58, "2→3"), (60, 0.58, "3→4"), (80, 0.58, "4→5")]:
        ax1.axvline(s_v, color="#CBD5E1", lw=0.9, ls=":")
        ax1.text(s_v + 1.2, y_lbl, lbl, fontsize=8.5, color=C_MUTED, fontweight="bold")

    # Callout explaining differentiability
    ax1.annotate(
        "Jump discontinuities break\nfinite-difference gradients",
        xy=(40.0, 2.05), xytext=(46.0, 2.45),
        fontsize=8.5, color=C_RED, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1, connectionstyle="arc3,rad=-0.15"),
        bbox=dict(boxstyle="round,pad=0.32", fc="#FEF2F2", ec="#FECACA", lw=0.8),
    )

    ax1.set_title("A. Gearbox Surrogate: Discrete Steps vs. Smooth tanh", pad=12, loc="left")
    ax1.set_xlabel("Vehicle Speed, v (km/h)")
    ax1.set_ylabel("Transmission Gear Ratio, ξₙ (–)")
    ax1.set_xlim(5, 125)
    ax1.set_ylim(0.5, 3.85)
    ax1.legend(frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=8.5, loc="upper right")
    style_axis(ax1)

    # --- Panel B: 2D Engine Efficiency Map eta(r_n, r_P) ---
    rn_grid = np.linspace(0.15, 1.0, 220)
    rp_grid = np.linspace(0.01, 1.0, 220)
    RN, RP = np.meshgrid(rn_grid, rp_grid)
    MU_P = 0.5968 - 0.1666 * RP + 2.4968 * (RP ** 2) - 2.1128 * (RP ** 3)
    MU_N = 0.7107 + 0.9963 * RN - 1.0582 * (RN ** 2) + 0.3124 * (RN ** 3)
    ETA = np.clip(PARAMS["eta_o"] * MU_P * MU_N, 0.0, None) * 100.0  # in %

    levels = np.linspace(12, 38, 14)
    cf = ax2.contourf(RN * PARAMS["nP"], RP * 100.0, ETA, levels=levels, cmap="viridis", extend="both")
    cs = ax2.contour(RN * PARAMS["nP"], RP * 100.0, ETA, levels=[18, 22, 26, 30, 34, 37], colors="white", linewidths=0.75, alpha=0.8)
    ax2.clabel(cs, fmt="%.0f%%", fontsize=8, inline=True)

    # Steady-state cruise curve (50 to 120 km/h, a = 0)
    cruise_v = np.linspace(50, 120, 45)
    cruise_rpm, cruise_rp = [], []
    for vk in cruise_v:
        sim_c = simulate_detailed(np.zeros(1), v0_ms=vk / 3.6, smooth=True, k=0.5)
        cruise_rpm.append(sim_c["rpm"][1])
        cruise_rp.append(sim_c["r_P"][1] * 100.0)
    ax2.plot(cruise_rpm, cruise_rp, color="#F8FAFC", lw=2.2, ls="--", label="Steady cruise a=0 (50→120 km/h)")

    # Overlay GCMMA trajectory (v0 = 90 km/h)
    valid = opt_90["Pi_kW"][1:] > 0.1
    ax2.scatter(
        opt_90["rpm"][1:][valid],
        opt_90["r_P"][1:][valid] * 100.0,
        c=C_ORANGE, s=46, edgecolors="white", linewidths=0.9, zorder=5,
        label="GCMMA powered pts (v₀=90, η≈22%)",
    )

    # Overlay SciPy Pulse-and-Glide powered points (jumping into ~36% island!)
    if scipy_pg50 is not None:
        pg_powered = scipy_pg50["Pi_kW"][1:] > 0.1
        pg_rpm = scipy_pg50["rpm"][1:][pg_powered]
        pg_rp = scipy_pg50["r_P"][1:][pg_powered] * 100.0
        ax2.scatter(
            pg_rpm,
            pg_rp,
            c="#F43F5E", marker="D", s=62, edgecolors="white", linewidths=1.0, zorder=6,
            label="SciPy Pulse-and-Glide (v₀=50, η=35.9%)",
        )
        # Highlight high-load pulse cluster vs low-load GCMMA
        pulse_mask = pg_rp > 40.0
        if np.any(pulse_mask):
            px = float(np.mean(pg_rpm[pulse_mask]))
            py = float(np.mean(pg_rp[pulse_mask]))
            ax2.annotate(
                "P&G Pulse\n(69% load, η=35.9%)",
                xy=(px, py),
                xytext=(1180, 82.0),
                color="white", fontsize=8.3, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#FDA4AF", lw=1.3, connectionstyle="arc3,rad=0.12"),
                bbox=dict(boxstyle="round,pad=0.28", fc="#881337", ec="#FDA4AF", lw=0.9, alpha=0.92),
                zorder=7,
            )

    # Mark optimal peak efficiency island
    max_idx = np.unravel_index(np.argmax(ETA), ETA.shape)
    peak_x = float(RN[max_idx] * PARAMS["nP"])
    peak_y = float(RP[max_idx] * 100.0)
    ax2.plot(peak_x, peak_y, marker="*", markersize=13, color="#FDE047", markeredgecolor="#1E293B", zorder=7)
    ax2.annotate(
        f"Peak η ≈ {ETA[max_idx]:.1f}%",
        xy=(peak_x, peak_y),
        xytext=(peak_x + 520, peak_y + 11.0),
        color="white", fontsize=8.5, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#FDE047", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.24", fc="#0F172A", ec="#FDE047", lw=0.8, alpha=0.85),
        zorder=7,
    )

    cbar = fig.colorbar(cf, ax=ax2, pad=0.02)
    cbar.set_label("Engine Thermal Efficiency, η (%)", fontsize=9.5, color="#1E293B")
    cbar.outline.set_visible(False)

    ax2.set_title("B. Engine Efficiency Map η(RPM, Load Ratio)", pad=12, loc="left")
    ax2.set_xlabel("Engine Speed, nᵢ (RPM)")
    ax2.set_ylabel("Engine Load Ratio, Pᵢ / Pₑ (%)")
    ax2.set_xlim(1000, 6000)
    ax2.set_ylim(0, 100)
    ax2.legend(
        frameon=True, facecolor="#0F172A", framealpha=0.85,
        edgecolor="#475569", labelcolor="white", fontsize=8.0, loc="lower right",
    )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.5)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_vehicle_dynamics_dashboard(out_path: Path, opt_50: dict, opt_90: dict, baselines: dict):
    """2x2 publication-grade telemetry dashboard from the corrected GCMMA runs."""
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6))
    ax_v, ax_p, ax_e, ax_f = axes.flatten()

    d = opt_90["distance_km"]

    # --- 1. Velocity Profile vs Distance ---
    ax_v.axhspan(40, 60, color="#EFF6FF", alpha=0.65, zorder=0)
    ax_v.axhspan(60, 80, color="#F0FDF4", alpha=0.55, zorder=0)
    ax_v.axhspan(80, 125, color="#FFFBEB", alpha=0.55, zorder=0)
    ax_v.text(9.85, 52.0, "3rd gear", ha="right", fontsize=8, color=C_MUTED)
    ax_v.text(9.85, 72.0, "4th gear", ha="right", fontsize=8, color=C_MUTED)
    ax_v.text(9.85, 102.0, "5th gear", ha="right", fontsize=8, color=C_MUTED)

    ax_v.axhline(50.0, color=C_TEAL, lw=1.1, ls=":", alpha=0.9)
    ax_v.axhline(120.0, color=C_RED, lw=1.1, ls=":", alpha=0.7)
    ax_v.plot(d, baselines["90"]["velocity_kmh"], color=C_MUTED, lw=1.6, ls="--", label="Constant 90 km/h")
    ax_v.plot(d, opt_90["velocity_kmh"], color=C_BLUE, lw=2.5, marker="o", ms=4.2, label="GCMMA Optimal (v₀ = 90 km/h)")
    ax_v.plot(d, opt_50["velocity_kmh"], color=C_TEAL, lw=2.2, ls="-.", marker="s", ms=3.5, label="GCMMA Optimal (v₀ = 50 km/h)")

    ax_v.set_title("A. Optimized Speed Trajectory & Gear Regimes", loc="left", pad=10)
    ax_v.set_xlabel("Route Distance, s (km)")
    ax_v.set_ylabel("Vehicle Speed, v (km/h)")
    ax_v.set_xlim(0, 10.2)
    ax_v.set_ylim(42, 126)
    ax_v.legend(frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=8.3, loc="upper right")
    style_axis(ax_v)

    # --- 2. Power Margin: Available Pe vs Required Pi ---
    ax_p.fill_between(d, opt_90["Pi_kW"], opt_90["Pe_kW"], color="#DBEAFE", alpha=0.45, label="Power margin (Pₑ − Pᵢ ≥ 0)")
    ax_p.plot(d, opt_90["Pe_kW"], color=C_SLATE, lw=2.2, ls="--", label="Available Power Pₑ (v₀ = 90)")
    ax_p.plot(d, opt_90["Pi_kW"], color=C_ORANGE, lw=2.5, marker="o", ms=4.0, label="Required Power Pᵢ (v₀ = 90)")
    ax_p.axhline(0.0, color="#94A3B8", lw=0.9)

    min_pi_idx = 1 + int(np.argmin(opt_90["Pi_kW"][1:]))
    ax_p.annotate(
        f"Min traction load ({opt_90['Pi_kW'][min_pi_idx]:.1f} kW)\nduring deceleration",
        xy=(d[min_pi_idx], opt_90["Pi_kW"][min_pi_idx]),
        xytext=(d[min_pi_idx] + 1.1, 14.5),
        fontsize=8.2, color=C_ORANGE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.0, connectionstyle="arc3,rad=-0.15"),
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7ED", ec="#FED7AA", lw=0.8),
    )

    ax_p.set_title("B. Power Envelope: Available (Pₑ) vs. Required (Pᵢ)", loc="left", pad=10)
    ax_p.set_xlabel("Route Distance, s (km)")
    ax_p.set_ylabel("Power (kW)")
    ax_p.set_xlim(0, 10.2)
    ax_p.set_ylim(-2, 50)
    ax_p.legend(frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=8.2, loc="upper right")
    style_axis(ax_p)

    # --- 3. Engine RPM & Efficiency ---
    ax_e.plot(d[1:], opt_90["rpm"][1:], color=C_PURPLE, lw=2.3, marker="o", ms=4.0, label="Engine Speed (RPM)")
    ax_e.axhline(N_MIN, color=C_MUTED, lw=1.0, ls=":")
    ax_e.text(0.3, N_MIN + 100, "n_min = 1000 rpm", ha="left", fontsize=8.2, color=C_MUTED, fontweight="bold")
    ax_e.set_ylabel("Engine Speed, nᵢ (RPM)", color=C_PURPLE)
    ax_e.tick_params(axis="y", labelcolor=C_PURPLE)
    ax_e.set_ylim(800, 3600)
    ax_e.set_xlim(0, 10.2)
    ax_e.set_xlabel("Route Distance, s (km)")
    ax_e.set_title("C. Engine Speed & Thermal Efficiency (v₀ = 90 km/h)", loc="left", pad=10)
    style_axis(ax_e)

    ax_e2 = ax_e.twinx()
    ax_e2.plot(d[1:], opt_90["efficiency"][1:] * 100.0, color=C_TEAL, lw=2.3, ls="--", marker="^", ms=4.0, label="Thermal Efficiency η (%)")
    ax_e2.set_ylabel("Thermal Efficiency, η (%)", color=C_TEAL)
    ax_e2.tick_params(axis="y", labelcolor=C_TEAL)
    ax_e2.set_ylim(0, 38)
    ax_e2.spines["top"].set_visible(False)

    lines1, labels1 = ax_e.get_legend_handles_labels()
    lines2, labels2 = ax_e2.get_legend_handles_labels()
    ax_e.legend(lines1 + lines2, labels1 + labels2, frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=8.2, loc="lower right")

    # --- 4. Cumulative Fuel Consumption vs Constant-Speed Baselines ---
    series = [
        ("120 km/h cruise", baselines["120"], C_RED, ":", None, 0.0),
        ("90 km/h cruise", baselines["90"], C_AMBER, "--", None, 0.0),
        ("GCMMA (v₀ = 90 km/h)", opt_90, C_BLUE, "-", "o", 0.008),
        ("GCMMA (v₀ = 50 km/h)", opt_50, C_TEAL, "-.", "s", -0.008),
    ]
    for lbl, sim, col, ls, mk, y_off in series:
        ax_f.plot(sim["distance_km"], sim["fuel_cum_kg"], color=col, lw=2.3, ls=ls, marker=mk, ms=3.5, label=lbl)
        y_end = sim["total_fuel_kg"]
        ax_f.text(10.18, y_end + y_off, f"{y_end:.3f} kg", va="center", fontsize=8.5, fontweight="bold", color=col)

    ax_f.set_title("D. Cumulative Fuel Consumption vs. Cruise Baselines", loc="left", pad=10)
    ax_f.set_xlabel("Route Distance, s (km)")
    ax_f.set_ylabel("Cumulative Fuel Mass (kg)")
    ax_f.set_xlim(0, 11.75)
    ax_f.set_ylim(0, baselines["120"]["total_fuel_kg"] * 1.12)
    ax_f.legend(frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=8.3, loc="upper left")
    style_axis(ax_f)

    fig.suptitle("Toyota Yaris 10 km Route — GCMMA Optimization Telemetry", fontsize=14, fontweight="bold", color="#0F172A", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97], h_pad=2.2, w_pad=2.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_gcmma_convergence(out_path: Path, hist_90: dict, hist_50: dict):
    """2-panel GCMMA convergence history (Objective + Log Constraint Violation)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))

    iters_90 = np.arange(1, len(hist_90["f"]) + 1)
    f_90 = np.array(hist_90["f"], dtype=float)
    f_90[f_90 >= 1e9] = np.nan
    v_90 = np.maximum(np.array(hist_90["violacao"], dtype=float), 1e-12)

    iters_50 = np.arange(1, len(hist_50["f"]) + 1)
    f_50 = np.array(hist_50["f"], dtype=float)
    f_50[f_50 >= 1e9] = np.nan
    v_50 = np.maximum(np.array(hist_50["violacao"], dtype=float), 1e-12)

    # Panel A: Objective Fuel Mass
    ax1.plot(iters_90, f_90, color=C_BLUE, lw=2.3, marker="o", ms=4.2, label="v₀ = 90 km/h (highway entry)")
    ax1.plot(iters_50, f_50, color=C_TEAL, lw=2.1, ls="--", marker="s", ms=3.8, label="v₀ = 50 km/h (urban entry)")
    ax1.set_title("A. Objective Function Convergence", loc="left", pad=10)
    ax1.set_xlabel("GCMMA Outer Iteration, k")
    ax1.set_ylabel("Total Fuel Mass, f(x) (kg)")
    ax1.legend(frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=8.5, loc="upper right")
    style_axis(ax1)

    # Annotate final optimum for v0 = 90 in clean open space
    valid_idx = np.where(~np.isnan(f_90))[0]
    if len(valid_idx) > 0:
        last_i = valid_idx[-1]
        ax1.annotate(
            f"Final feasible iterate\nf = {f_90[last_i]:.4f} kg",
            xy=(iters_90[last_i], f_90[last_i]),
            xytext=(31.0, 0.405),
            fontsize=8.3, fontweight="bold", color=C_BLUE,
            arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1, connectionstyle="arc3,rad=-0.15"),
            bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec="#BFDBFE", lw=0.8),
        )
    ax1.set_ylim(0.13, 0.56)

    # Panel B: Sum of Constraint Violations (log scale)
    ax2.semilogy(iters_90, v_90, color=C_ORANGE, lw=2.3, marker="o", ms=4.2, label="v₀ = 90 km/h violation")
    ax2.semilogy(iters_50, v_50, color=C_PURPLE, lw=2.0, ls="--", marker="s", ms=3.6, label="v₀ = 50 km/h violation")
    ax2.axhline(1e-3, color=C_TEAL, lw=1.2, ls=":", label="Feasibility tolerance (10⁻³)")
    ax2.set_title("B. Total Constraint Violation Σ max(0, gⱼ)", loc="left", pad=10)
    ax2.set_xlabel("GCMMA Outer Iteration, k")
    ax2.set_ylabel("Constraint Violation (log scale)")
    ax2.set_ylim(1e-13, 1e5)
    ax2.legend(frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=8.3, loc="upper right")
    style_axis(ax2)

    fig.suptitle("Custom GCMMA Solver — Convergence & Feasibility History", fontsize=13, fontweight="bold", color="#0F172A", y=1.01)
    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _step_series_over_time(sim: dict, key: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (time_s, step_values) aligned with where='pre' over each [t_{i-1}, t_i] segment."""
    t = sim["time_s"]
    vals = sim[key].copy()
    vals[0] = vals[1]
    return t, vals


def plot_scipy_verification_dashboard(
    out_path: Path,
    pg_run: dict,
    comfort90_run: dict,
    base_50: dict,
):
    """
    3x2 Physical Verification Telemetry Dashboard vs. Time t (s):
      A. Speed v(t)
      B. Acceleration a(t)
      C. Engine Speed n_i(t)
      D. Power P_i(t) vs P_e(t) with DFCO zero-fuel coasting shaded
      E. Thermal Efficiency eta(t)
      F. Step + Cumulative Fuel m_f(t)
    Includes an embedded Physics-Audit PASS badge.
    """
    pg = pg_run["telemetry"]
    pg_audit = pg_run["audit"]
    c90 = comfort90_run["telemetry"]

    fig, axes = plt.subplots(3, 2, figsize=(14.2, 11.4))
    ax_v, ax_a, ax_n, ax_p, ax_e, ax_f = axes.flatten()

    t_pg = pg["time_s"]
    t_c90 = c90["time_s"]
    t_b50 = base_50["time_s"]
    t_max = max(float(t_b50[-1]), float(t_c90[-1])) * 1.03

    # Identify DFCO zero-fuel coast segments on Pulse-and-Glide (Pi <= 1e-3 kW)
    coast_intervals = []
    for i in range(1, len(t_pg)):
        if pg["Pi_kW"][i] <= 1e-3:
            coast_intervals.append((float(t_pg[i - 1]), float(t_pg[i])))

    def shade_coasts(ax, label_first: bool = False):
        for idx_c, (t0, t1) in enumerate(coast_intervals):
            ax.axvspan(
                t0, t1, color="#CCFBF1", alpha=0.58, zorder=0,
                label="DFCO coast (Pᵢ ≤ 0, 0 g fuel)" if (label_first and idx_c == 0) else None,
            )

    # --- Panel A: Speed v(t) ---
    shade_coasts(ax_v)
    ax_v.axhline(50.0, color=C_TEAL, lw=1.0, ls=":", alpha=0.85)
    ax_v.axhline(120.0, color=C_RED, lw=1.0, ls=":", alpha=0.75)
    ax_v.plot(t_b50, base_50["velocity_kmh"], color=C_MUTED, lw=1.8, ls=":", label="Steady 50 km/h (0.2421 kg, 720 s)")
    ax_v.plot(t_c90, c90["velocity_kmh"], color=C_ORANGE, lw=2.2, ls="--", label="Comfort v₀=90 (0.2219 kg, 702 s)")
    ax_v.plot(t_pg, pg["velocity_kmh"], color=C_BLUE, lw=2.4, marker="o", ms=3.5, label="SciPy P&G v₀=50 (0.2246 kg, 488 s)")
    ax_v.text(12.0, 121.2, "v_max = 120 km/h", ha="left", va="bottom", fontsize=7.8, color=C_RED, fontweight="bold")
    ax_v.text(t_max * 0.985, 46.8, "v_min = 50 km/h", ha="right", va="top", fontsize=7.8, color=C_TEAL, fontweight="bold")
    ax_v.set_title("A. Vehicle Speed vs. Time, v(t)", loc="left", pad=8)
    ax_v.set_xlabel("Elapsed Time, t (s)")
    ax_v.set_ylabel("Speed, v (km/h)")
    ax_v.set_xlim(0, t_max)
    ax_v.set_ylim(42, 130)
    ax_v.legend(frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.9, loc="upper right")
    style_axis(ax_v)

    # --- Panel B: Acceleration a(t) ---
    shade_coasts(ax_a)
    ax_a.axhspan(-0.30, 0.30, color="#FFF7ED", alpha=0.75, zorder=0, label="Comfort band |a| ≤ 0.30 m/s²")
    ax_a.axhline(0.0, color="#94A3B8", lw=0.9)
    t1, a_pg = _step_series_over_time(pg, "acceleration_ms2")
    t2, a_c90 = _step_series_over_time(c90, "acceleration_ms2")
    ax_a.step(t_b50, np.zeros_like(t_b50), where="pre", color=C_MUTED, lw=1.6, ls=":", label="Steady 50 (a = 0)")
    ax_a.step(t2, a_c90, where="pre", color=C_ORANGE, lw=2.1, ls="--", label="Comfort v₀=90 (|Δa| ≤ 0.25)")
    ax_a.step(t1, a_pg, where="pre", color=C_BLUE, lw=2.3, label="SciPy P&G v₀=50")
    ax_a.set_title("B. Longitudinal Acceleration, a(t)", loc="left", pad=8)
    ax_a.set_xlabel("Elapsed Time, t (s)")
    ax_a.set_ylabel("Acceleration, a (m/s²)")
    ax_a.set_xlim(0, t_max)
    ax_a.set_ylim(-0.55, 0.98)
    ax_a.legend(frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.9, loc="upper right")
    style_axis(ax_a)

    # --- Panel C: Engine RPM n_i(t) ---
    shade_coasts(ax_n)
    ax_n.axhline(N_MIN, color=C_TEAL, lw=1.0, ls=":")
    ax_n.text(t_max * 0.985, N_MIN + 70, "n_min = 1000 RPM", ha="right", fontsize=7.8, color=C_TEAL, fontweight="bold")
    t1, n_pg = _step_series_over_time(pg, "rpm")
    t2, n_c90 = _step_series_over_time(c90, "rpm")
    t3, n_b50 = _step_series_over_time(base_50, "rpm")
    ax_n.step(t3, n_b50, where="pre", color=C_MUTED, lw=1.7, ls=":", label="Steady 50 km/h")
    ax_n.step(t2, n_c90, where="pre", color=C_ORANGE, lw=2.1, ls="--", label="Comfort v₀=90")
    ax_n.step(t1, n_pg, where="pre", color=C_PURPLE, lw=2.3, label="SciPy P&G v₀=50")
    ax_n.set_title("C. Engine Rotational Speed, nᵢ(t)", loc="left", pad=8)
    ax_n.set_xlabel("Elapsed Time, t (s)")
    ax_n.set_ylabel("Engine Speed, nᵢ (RPM)")
    ax_n.set_xlim(0, t_max)
    ax_n.set_ylim(850, 3450)
    ax_n.legend(frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.9, loc="upper right")
    style_axis(ax_n)

    # --- Panel D: Power Envelope P_i(t) vs P_e(t) ---
    shade_coasts(ax_p, label_first=True)
    ax_p.axhline(0.0, color="#64748B", lw=0.9)
    t1, pe_pg = _step_series_over_time(pg, "Pe_kW")
    _, pi_pg = _step_series_over_time(pg, "Pi_kW")
    t2, pi_c90 = _step_series_over_time(c90, "Pi_kW")
    t3, pi_b50 = _step_series_over_time(base_50, "Pi_kW")
    ax_p.step(t1, pe_pg, where="pre", color=C_SLATE, lw=1.9, ls="--", label="Available Pₑ(t) (P&G)")
    ax_p.step(t1, pi_pg, where="pre", color=C_BLUE, lw=2.3, label="Required Pᵢ(t) (P&G)")
    ax_p.step(t2, pi_c90, where="pre", color=C_ORANGE, lw=1.9, ls="-.", label="Required Pᵢ(t) (Comfort v₀=90)")
    ax_p.step(t3, pi_b50, where="pre", color=C_MUTED, lw=1.5, ls=":", label="Required Pᵢ(t) (Steady 50)")
    ax_p.set_title("D. Power Envelope Pᵢ(t) ≤ Pₑ(t) & DFCO Coasts", loc="left", pad=8)
    ax_p.set_xlabel("Elapsed Time, t (s)")
    ax_p.set_ylabel("Power (kW)")
    ax_p.set_xlim(0, t_max)
    ax_p.set_ylim(-3.0, 52.0)
    ax_p.legend(frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.6, loc="upper right", ncol=1)
    style_axis(ax_p)

    # --- Panel E: Thermal Efficiency eta(t) ---
    shade_coasts(ax_e, label_first=True)
    eta_pg_clean = np.where(pg["Pi_kW"] > 1e-3, pg["efficiency"] * 100.0, 0.0)
    eta_pg_clean[0] = eta_pg_clean[1]
    eta_c90_clean = np.where(c90["Pi_kW"] > 1e-3, c90["efficiency"] * 100.0, 0.0)
    eta_c90_clean[0] = eta_c90_clean[1]
    eta_b50_clean = base_50["efficiency"] * 100.0
    eta_b50_clean[0] = eta_b50_clean[1]

    ax_e.step(t_b50, eta_b50_clean, where="pre", color=C_MUTED, lw=1.8, ls=":", label="Steady 50 (η = 21.9%)")
    ax_e.step(t_c90, eta_c90_clean, where="pre", color=C_ORANGE, lw=2.1, ls="--", label="Comfort v₀=90 (η ≈ 22.0%)")
    ax_e.step(t_pg, eta_pg_clean, where="pre", color=C_TEAL, lw=2.4, label="SciPy P&G (35.9% pulse / 0% DFCO)")
    ax_e.annotate(
        "High-load pulse jumps\ninto η = 35.9% island",
        xy=(float(t_pg[5]), 35.9),
        xytext=(505.0, 32.5),
        fontsize=8.0, fontweight="bold", color="#0F766E",
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.1, connectionstyle="arc3,rad=0.1"),
        bbox=dict(boxstyle="round,pad=0.28", fc="#F0FDFA", ec="#99F6E4", lw=0.8),
    )
    ax_e.set_title("E. Engine Thermal Efficiency, η(t)", loc="left", pad=8)
    ax_e.set_xlabel("Elapsed Time, t (s)")
    ax_e.set_ylabel("Thermal Efficiency, η (%)")
    ax_e.set_xlim(0, t_max)
    ax_e.set_ylim(-1.5, 42.0)
    ax_e.legend(frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.8, loc="lower right")
    style_axis(ax_e)

    # --- Panel F: Step & Cumulative Fuel m_f(t) ---
    shade_coasts(ax_f)
    ax_f.plot(t_b50, base_50["fuel_cum_kg"], color=C_MUTED, lw=1.9, ls=":", label="Cum. Steady 50 (0.2421 kg)")
    ax_f.plot(t_c90, c90["fuel_cum_kg"], color=C_ORANGE, lw=2.2, ls="--", label="Cum. Comfort v₀=90 (0.2219 kg)")
    ax_f.plot(t_pg, pg["fuel_cum_kg"], color=C_BLUE, lw=2.5, label="Cum. SciPy P&G (0.2246 kg)")
    ax_f.set_title("F. Step & Cumulative Fuel Mass, m_f(t)", loc="left", pad=8)
    ax_f.set_xlabel("Elapsed Time, t (s)")
    ax_f.set_ylabel("Cumulative Fuel (kg)", color="#1E293B")
    ax_f.set_xlim(0, t_max)
    ax_f.set_ylim(0, 0.345)
    style_axis(ax_f)

    ax_f2 = ax_f.twinx()
    t_mids = 0.5 * (t_pg[:-1] + t_pg[1:])
    t_widths = np.diff(t_pg) * 0.72
    step_g = pg["fuel_step_kg"][1:] * 1000.0
    ax_f2.bar(t_mids, step_g, width=t_widths, color="#93C5FD", edgecolor=C_BLUE, alpha=0.42, lw=0.7, label="P&G step fuel (g)")
    ax_f2.set_ylabel("P&G Step Fuel (g / 500 m)", color=C_BLUE)
    ax_f2.tick_params(axis="y", labelcolor=C_BLUE)
    ax_f2.set_ylim(0, 74.0)
    ax_f2.spines["top"].set_visible(False)

    h1, l1 = ax_f.get_legend_handles_labels()
    h2, l2 = ax_f2.get_legend_handles_labels()
    ax_f.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.5, loc="upper left", ncol=2)

    # Title + Embedded Physics-Audit PASS Badge
    fig.suptitle(
        "SciPy Physical Sanity & Anti-Cheat Telemetry Verification (10 km Route vs. Time)",
        fontsize=14.0, fontweight="bold", color="#0F172A", y=0.985,
    )
    ek_val = 0.0 if abs(pg_audit["delta_Ek_kJ"]) < 1e-6 else pg_audit["delta_Ek_kJ"]
    badge_text = (
        f"PHYSICS AUDIT: {'PASS' if pg_audit['passed'] else 'FAIL'}   |   "
        f"Energy Conservation Residual: {pg_audit['energy_residual_J']:.2e} J (< 10⁻⁶ J)   |   "
        f"Fake Zero-Fuel Steps: {pg_audit['positive_power_zero_fuel_steps']}/20   |   "
        f"P&G ΔEₖ: {ek_val:.1f} kJ (v₀ = v_end = 50 km/h)   |   "
        f"Coast Steps: {pg_audit['coast_steps']}/20 (all a < 0)"
    )
    fig.text(
        0.5, 0.946, badge_text,
        ha="center", va="center", fontsize=8.8, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.45", fc="#ECFDF5", ec="#10B981", lw=1.2),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.922], h_pad=2.1, w_pad=2.3)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_scipy_pulse_and_pareto(
    out_path: Path,
    opt_90: dict,
    pg_run: dict,
    comfort90_run: dict,
    pareto_front: list[dict],
):
    """
    2-panel flagship SciPy figure:
      Panel A: Distance-domain Speed & Pulse/Glide phases (GCMMA vs SciPy P&G vs Comfort)
      Panel B: Fuel Consumption vs. Travel-Time Pareto Front (Steady Cruise vs GCMMA vs SciPy)
    """
    pg = pg_run["telemetry"]
    c90 = comfort90_run["telemetry"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.45), gridspec_kw={"width_ratios": [1.05, 1.05]})

    # --- Panel A: Distance-Domain Speed & Pulse/Glide Phases ---
    d = pg["distance_km"]
    pulse_labeled = False
    glide_labeled = False
    for i in range(1, len(d)):
        d0, d1 = float(d[i - 1]), float(d[i])
        if pg["Pi_kW"][i] > 10.0:
            ax1.axvspan(d0, d1, color="#FEF3C7", alpha=0.65, zorder=0, label="Pulse phase (η = 35.9%)" if not pulse_labeled else None)
            pulse_labeled = True
        elif pg["Pi_kW"][i] <= 1e-3:
            ax1.axvspan(d0, d1, color="#CCFBF1", alpha=0.55, zorder=0, label="DFCO Glide (Pᵢ ≤ 0, 0 g)" if not glide_labeled else None)
            glide_labeled = True

    ax1.axhline(50.0, color=C_MUTED, lw=1.2, ls=":", label="Steady 50 km/h (0.2421 kg)")
    ax1.plot(opt_90["distance_km"], opt_90["velocity_kmh"], color=C_PURPLE, lw=2.2, ls="-.", label=f"GCMMA v₀=90 ({opt_90['total_fuel_kg']:.4f} kg)")
    ax1.plot(c90["distance_km"], c90["velocity_kmh"], color=C_ORANGE, lw=2.2, ls="--", label=f"Comfort v₀=90 ({c90['total_fuel_kg']:.4f} kg)")
    ax1.plot(d, pg["velocity_kmh"], color=C_BLUE, lw=2.5, marker="o", ms=4.0, label=f"SciPy P&G v₀=50 ({pg['total_fuel_kg']:.4f} kg)")

    ax1.annotate(
        "5 periodic 2 km cycles\n(50 ↔ 109.3 km/h, ΔEₖ = 0)",
        xy=(4.5, 109.3),
        xytext=(5.15, 117.5),
        fontsize=8.2, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1, connectionstyle="arc3,rad=0.12"),
        bbox=dict(boxstyle="round,pad=0.28", fc="#EFF6FF", ec="#93C5FD", lw=0.8),
    )

    ax1.set_title("A. Distance-Domain Speed & Pulse-and-Glide Phases", loc="left", pad=11)
    ax1.set_xlabel("Route Distance, s (km)")
    ax1.set_ylabel("Vehicle Speed, v (km/h)")
    ax1.set_xlim(0, 10.1)
    ax1.set_ylim(24, 129)
    ax1.legend(frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.8, loc="lower center", ncol=2)
    style_axis(ax1)

    # --- Panel B: Fuel vs. Travel-Time Pareto Front ---
    cruise_speeds = [50, 60, 70, 80, 90, 100, 110, 120]
    c_times, c_fuels = [], []
    for vk in cruise_speeds:
        sc = simulate_detailed(np.zeros(N_STEPS), v0_ms=vk / 3.6, smooth=True, k=0.5)
        c_times.append(sc["total_time_s"])
        c_fuels.append(sc["total_fuel_kg"])

    ax2.plot(c_times, c_fuels, color=C_SLATE, lw=2.0, ls="--", marker="o", ms=4.2, label="Steady Cruise (50–120 km/h)")
    for vk, tc, fc, dx, dy in [
        (50, c_times[0], c_fuels[0], -16, 0.014),
        (70, c_times[2], c_fuels[2], 8, 0.012),
        (90, c_times[4], c_fuels[4], 10, 0.010),
        (120, c_times[-1], c_fuels[-1], 14, -0.002),
    ]:
        ax2.text(tc + dx, fc + dy, f"{vk} km/h", fontsize=8.0, color=C_SLATE, fontweight="bold")

    p_times = [pt["total_time_s"] for pt in pareto_front]
    p_fuels = [pt["total_fuel_kg"] for pt in pareto_front]
    ax2.plot(p_times, p_fuels, color=C_BLUE, lw=2.6, marker="o", ms=5.8, markeredgecolor="white", markeredgewidth=0.9, zorder=5, label="SciPy Pareto Front (v₀=90)")

    # Highlight key individual strategies
    ax2.scatter(
        [pg["total_time_s"]], [pg["total_fuel_kg"]],
        color=C_TEAL, marker="*", s=180, edgecolors="#0F172A", linewidths=0.8, zorder=7,
        label="SciPy P&G (v₀=50, ΔEₖ=0)",
    )
    ax2.scatter(
        [opt_90["total_time_s"]], [opt_90["total_fuel_kg"]],
        color=C_PURPLE, marker="s", s=68, edgecolors="white", linewidths=0.9, zorder=6,
        label="GCMMA (v₀=90)",
    )
    ax2.scatter(
        [c90["total_time_s"]], [c90["total_fuel_kg"]],
        color=C_ORANGE, marker="^", s=74, edgecolors="white", linewidths=0.9, zorder=6,
        label="Comfort-Constrained (v₀=90)",
    )

    # Callout showing P&G dominates Steady 50 in BOTH fuel and time (placed in open bottom-right space)
    ax2.annotate(
        "P&G dominates Steady 50\n(−7.2% fuel & −32.2% time)",
        xy=(pg["total_time_s"] + 4.0, pg["total_fuel_kg"] - 0.002),
        xytext=(548.0, 0.172),
        fontsize=8.1, fontweight="bold", color="#0F766E",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.30", fc="#F0FDFA", ec="#5EEAD4", lw=0.9),
    )

    ax2.annotate(
        "Eco anchor\n(w=1.0: 0.208 kg)",
        xy=(p_times[0] - 4.0, p_fuels[0] - 0.002),
        xytext=(338.0, 0.172),
        fontsize=7.9, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0, connectionstyle="arc3,rad=0.10"),
    )

    ax2.set_title("B. Fuel Consumption vs. Travel-Time Pareto Front", loc="left", pad=11)
    ax2.set_xlabel("Total Travel Time for 10 km, T (s)")
    ax2.set_ylabel("Total Fuel Mass, m_f (kg)")
    ax2.set_xlim(280, 755)
    ax2.set_ylim(0.155, 0.495)
    ax2.legend(frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.8, loc="upper right")
    style_axis(ax2)

    # Secondary y-axis in L/100 km
    ax2_r = ax2.twinx()
    y0, y1 = ax2.get_ylim()
    ax2_r.set_ylim((y0 / 0.745) * 10.0, (y1 / 0.745) * 10.0)
    ax2_r.set_ylabel("Fuel Economy (L / 100 km)", color=C_MUTED)
    ax2_r.tick_params(axis="y", labelcolor=C_MUTED)
    ax2_r.spines["top"].set_visible(False)

    fig.tight_layout(w_pad=2.8)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_scipy_convergence(
    out_path: Path,
    pg50_run: dict,
    slsqp90_run: dict,
    tc90_run: dict,
    gcmma90_hist: dict,
):
    """
    2-panel Okabe-Ito publication figure comparing solver convergence:
      Panel A: Objective Fuel Mass f(x) vs. Iteration
      Panel B: Constraint Violation (log scale) vs. Iteration with 10^-3 tolerance line
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    def _prep_series(hist_f, hist_v, start_idx=0):
        it = np.arange(start_idx, start_idx + len(hist_f), dtype=float)
        f_arr = np.array([np.nan if (v is None or v >= 1e9) else float(v) for v in hist_f], dtype=float)
        v_arr = np.maximum(np.array([float(v) for v in hist_v], dtype=float), 1e-11)
        return it, f_arr, v_arr

    it_pg, f_pg, v_pg = _prep_series(pg50_run["history_f"], pg50_run["history_viol"], start_idx=0)
    it_s90, f_s90, v_s90 = _prep_series(slsqp90_run["history_f"], slsqp90_run["history_viol"], start_idx=0)
    it_tc, f_tc, v_tc = _prep_series(tc90_run["history_f"], tc90_run["history_viol"], start_idx=0)
    it_gc, f_gc, v_gc = _prep_series(gcmma90_hist["f"], gcmma90_hist["violacao"], start_idx=1)

    # Display window: 0..60 iterations so SLSQP (18-19 iters) and GCMMA (45 iters) are crisp,
    # while showing trust-constr's slow interior-point crawl (continues to iter 300).
    x_cap = 60
    tc_mask = it_tc <= x_cap

    # --- Panel A: Objective Fuel Mass f(x) vs. Iteration ---
    ax1.plot(it_gc, f_gc, color=C_PURPLE, lw=1.9, ls="-.", marker="^", ms=3.4, markevery=3,
             alpha=0.88, label=f"Custom GCMMA (v₀=90, {len(it_gc)} iters)")
    ax1.plot(it_tc[tc_mask], f_tc[tc_mask], color=C_AMBER, lw=2.0, ls=":",
             label=f"SciPy trust-constr (v₀=90, {tc90_run['n_iter']} iters)")
    ax1.plot(it_s90, f_s90, color=C_ORANGE, lw=2.4, ls="--", marker="s", ms=4.2,
             label=f"SciPy SLSQP Coast-Down (v₀=90, {slsqp90_run['n_iter']} iters)")
    ax1.plot(it_pg, f_pg, color=C_BLUE, lw=2.6, marker="o", ms=4.5, zorder=5,
             label=f"SciPy SLSQP Pulse-and-Glide (v₀=50, {pg50_run['n_iter']} iters)")

    # Mark SLSQP convergence endpoints
    ax1.scatter([it_pg[-1]], [f_pg[-1]], color=C_BLUE, s=68, edgecolors="white", linewidths=1.0, zorder=6)
    ax1.scatter([it_s90[-1]], [f_s90[-1]], color=C_ORANGE, s=62, marker="s", edgecolors="white", linewidths=1.0, zorder=6)

    ax1.annotate(
        f"SLSQP converges cleanly\nin 18–19 iters\n(0.2219 / 0.2246 kg)",
        xy=(it_s90[-1], f_s90[-1]),
        xytext=(24.5, 0.168),
        fontsize=8.1, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.30", fc="#EFF6FF", ec="#93C5FD", lw=0.85),
    )

    ax1.annotate(
        f"trust-constr continues\nto iter {tc90_run['n_iter']} ({tc90_run['telemetry']['total_fuel_kg']:.4f} kg) →",
        xy=(x_cap, f_tc[tc_mask][-1]),
        xytext=(38.5, 0.365),
        fontsize=7.8, fontweight="bold", color="#B45309",
        arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.1, connectionstyle="arc3,rad=0.12"),
        bbox=dict(boxstyle="round,pad=0.26", fc="#FFFBEB", ec="#FCD34D", lw=0.8),
    )

    ax1.set_title("A. Objective Fuel Mass Convergence, f(x)", loc="left", pad=10)
    ax1.set_xlabel("Optimization Iteration, k")
    ax1.set_ylabel("Total Fuel Mass, f(x) (kg)")
    ax1.set_xlim(0, x_cap + 2)
    ax1.set_ylim(0.145, 0.56)
    ax1.legend(frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.9, loc="upper right")
    style_axis(ax1)

    # --- Panel B: Constraint Violation (log scale) vs. Iteration ---
    ax2.semilogy(it_gc, v_gc, color=C_PURPLE, lw=1.9, ls="-.", marker="^", ms=3.4, markevery=3,
                 alpha=0.88, label="Custom GCMMA (v₀=90)")
    ax2.semilogy(it_tc[tc_mask], v_tc[tc_mask], color=C_AMBER, lw=2.0, ls=":",
                 label="SciPy trust-constr (v₀=90)")
    ax2.semilogy(it_s90, v_s90, color=C_ORANGE, lw=2.4, ls="--", marker="s", ms=4.2,
                 label="SciPy SLSQP Coast-Down (v₀=90)")
    ax2.semilogy(it_pg, v_pg, color=C_BLUE, lw=2.6, marker="o", ms=4.5, zorder=5,
                 label="SciPy SLSQP Pulse-and-Glide (v₀=50)")

    ax2.axhline(1e-3, color=C_TEAL, lw=1.35, ls=":", label="Feasibility tolerance (10⁻³)")
    ax2.text(x_cap + 1.0, 1.5e-3, "tol = 10⁻³", ha="right", va="bottom",
             fontsize=8.0, fontweight="bold", color=C_TEAL)

    ax2.annotate(
        "SLSQP drives violation\nto ~0 (≤ 10⁻¹¹ floor)",
        xy=(it_pg[-1], v_pg[-1]),
        xytext=(44.5, 2.2e-8),
        fontsize=7.9, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.28", fc="#EFF6FF", ec="#93C5FD", lw=0.85),
    )

    ax2.set_title("B. Normalized Constraint Violation (Log Scale)", loc="left", pad=10)
    ax2.set_xlabel("Optimization Iteration, k")
    ax2.set_ylabel("Sum of Constraint Violations (log scale)")
    ax2.set_xlim(0, x_cap + 2)
    ax2.set_ylim(3e-12, 1e3)
    ax2.legend(frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.9, loc="upper right")
    style_axis(ax2)

    fig.suptitle(
        "Solver Convergence Comparison: SciPy SLSQP & trust-constr vs. Custom GCMMA",
        fontsize=13.2, fontweight="bold", color="#0F172A", y=1.01,
    )
    fig.tight_layout(w_pad=2.4)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    configure_matplotlib()
    assets_dir = REPO_ROOT / "assets"
    docs_data_dir = REPO_ROOT / "docs" / "data"
    assets_dir.mkdir(parents=True, exist_ok=True)
    docs_data_dir.mkdir(parents=True, exist_ok=True)

    print("1/5 Running GCMMA (v0 = 50 km/h, urban entry)...")
    t0 = time.perf_counter()
    opt_solver_50 = Otimizador(make_gcmma_problem(50.0 / 3.6, a_bound=0.5), move=0.1, max_iter=45, verbose=False)
    x_opt_50 = opt_solver_50.otimizar()
    gcmma_50_runtime = time.perf_counter() - t0
    sim_opt_50 = simulate_detailed(x_opt_50, v0_ms=50.0 / 3.6, smooth=True, k=0.5)
    audit_gcmma_50 = audit_simulation(sim_opt_50, a_bound=0.5)

    print("2/5 Running GCMMA (v0 = 90 km/h, highway-to-optimal deceleration)...")
    t0 = time.perf_counter()
    opt_solver_90 = Otimizador(make_gcmma_problem(90.0 / 3.6, a_bound=0.5), move=0.1, max_iter=45, verbose=False)
    x_opt_90 = opt_solver_90.otimizar()
    gcmma_90_runtime = time.perf_counter() - t0
    sim_opt_90 = simulate_detailed(x_opt_90, v0_ms=90.0 / 3.6, smooth=True, k=0.5)
    audit_gcmma_90 = audit_simulation(sim_opt_90, a_bound=0.5)

    print("3/5 Evaluating constant-speed cruise baselines (50, 70, 90, 110, 120 km/h)...")
    baselines = {}
    for v_kmh in [50, 70, 90, 110, 120]:
        baselines[str(v_kmh)] = simulate_detailed(np.zeros(N_STEPS), v0_ms=v_kmh / 3.6, smooth=True, k=0.5)

    print("4/5 Running SciPy unconstrained optimization & verification benchmark...")
    scipy_studies = run_all_scipy_studies(verbose=True)

    print("\n--- Verified GCMMA Summary (10 km Route) ---")
    for label, sim in [
        ("Baseline 120 km/h", baselines["120"]),
        ("Baseline  90 km/h", baselines["90"]),
        ("Baseline  70 km/h", baselines["70"]),
        ("Baseline  50 km/h", baselines["50"]),
        ("GCMMA (v0=50 km/h)", sim_opt_50),
        ("GCMMA (v0=90 km/h)", sim_opt_90),
    ]:
        print(
            f"  {label:<20} | Fuel: {sim['total_fuel_kg']:.4f} kg "
            f"({sim['l_per_100km']:.2f} L/100km) | Time: {sim['total_time_s']:.1f} s | "
            f"v_end: {sim['velocity_kmh'][-1]:.1f} km/h"
        )
    print(f"  GCMMA (v0=50) iters: {opt_solver_50.n_iter}, runtime: {gcmma_50_runtime:.3f}s, max violation: {opt_solver_50.violacao:.2e}, audit pass: {audit_gcmma_50['passed']}")
    print(f"  GCMMA (v0=90) iters: {opt_solver_90.n_iter}, runtime: {gcmma_90_runtime:.3f}s, max violation: {opt_solver_90.violacao:.2e}, audit pass: {audit_gcmma_90['passed']}")

    print("\n5/5 Rendering figures and exporting docs/data/simulation_results.{json,js}...")
    build_hero_banner_svg(assets_dir / "hero_banner.svg", sim_opt_90, baselines["90"])
    plot_gear_smoothing_and_efficiency_map(
        assets_dir / "gear_smoothing_and_efficiency_map.png",
        sim_opt_90,
        scipy_studies["scipy_pulse_glide_50"]["telemetry"],
    )
    plot_vehicle_dynamics_dashboard(assets_dir / "vehicle_dynamics_dashboard.png", sim_opt_50, sim_opt_90, baselines)
    plot_gcmma_convergence(assets_dir / "gcmma_convergence.png", opt_solver_90.historico, opt_solver_50.historico)
    plot_scipy_verification_dashboard(
        assets_dir / "scipy_verification_dashboard.png",
        scipy_studies["scipy_pulse_glide_50"],
        scipy_studies["scipy_comfort_90"],
        baselines["50"],
    )
    plot_scipy_pulse_and_pareto(
        assets_dir / "scipy_pulse_and_pareto.png",
        sim_opt_90,
        scipy_studies["scipy_pulse_glide_50"],
        scipy_studies["scipy_comfort_90"],
        scipy_studies["pareto_front"],
    )
    plot_scipy_convergence(
        assets_dir / "scipy_convergence.png",
        scipy_studies["scipy_pulse_glide_50"],
        scipy_studies["scipy_slsqp_90"],
        scipy_studies["scipy_trust_constr_90"],
        opt_solver_90.historico,
    )

    def to_json_safe(sim):
        return {
            k: ([round(float(x), 5) for x in v] if isinstance(v, np.ndarray) else round(float(v), 5))
            for k, v in sim.items()
        }

    def serialize_scipy_run(run: dict) -> dict:
        out = {}
        for k, v in run.items():
            if k == "telemetry":
                out[k] = to_json_safe(v)
            elif k == "audit":
                out[k] = {ak: (bool(av) if isinstance(av, (bool, np.bool_)) else int(av) if isinstance(av, (int, np.integer)) else float(av)) for ak, av in v.items()}
            elif isinstance(v, (np.floating, float)):
                out[k] = round(float(v), 6)
            elif isinstance(v, (np.integer, int)):
                out[k] = int(v)
            else:
                out[k] = v
        return out

    def serialize_pareto(pts: list[dict]) -> list[dict]:
        serialized = []
        for pt in pts:
            item = {}
            for k, v in pt.items():
                if k == "audit":
                    item[k] = {ak: (bool(av) if isinstance(av, (bool, np.bool_)) else int(av) if isinstance(av, (int, np.integer)) else float(av)) for ak, av in v.items()}
                elif isinstance(v, (np.floating, float)):
                    item[k] = round(float(v), 5)
                else:
                    item[k] = v
            serialized.append(item)
        return serialized

    export_payload = {
        "vehicle": "Toyota Yaris (2013 benchmark params)",
        "route_km": TOTAL_DIST / 1000.0,
        "n_steps": N_STEPS,
        "delta_s_m": DELTA_S,
        "params": PARAMS,
        "gcmma_v0_50": {
            "telemetry": to_json_safe(sim_opt_50),
            "n_iter": int(opt_solver_50.n_iter),
            "runtime_s": round(float(gcmma_50_runtime), 4),
            "avg_speed_kmh": round(float((TOTAL_DIST / sim_opt_50["total_time_s"]) * 3.6), 3),
            "max_violation": float(opt_solver_50.violacao),
            "audit": audit_gcmma_50,
            "history_f": [None if val >= 1e9 else round(float(val), 6) for val in opt_solver_50.historico["f"]],
            "history_viol": [round(float(val), 8) for val in opt_solver_50.historico["violacao"]],
        },
        "gcmma_v0_90": {
            "telemetry": to_json_safe(sim_opt_90),
            "n_iter": int(opt_solver_90.n_iter),
            "runtime_s": round(float(gcmma_90_runtime), 4),
            "avg_speed_kmh": round(float((TOTAL_DIST / sim_opt_90["total_time_s"]) * 3.6), 3),
            "max_violation": float(opt_solver_90.violacao),
            "audit": audit_gcmma_90,
            "history_f": [None if val >= 1e9 else round(float(val), 6) for val in opt_solver_90.historico["f"]],
            "history_viol": [round(float(val), 8) for val in opt_solver_90.historico["violacao"]],
        },
        "baselines": {k: to_json_safe(v) for k, v in baselines.items()},
        "scipy_pulse_glide_50": serialize_scipy_run(scipy_studies["scipy_pulse_glide_50"]),
        "scipy_comfort_50": serialize_scipy_run(scipy_studies["scipy_comfort_50"]),
        "scipy_comfort_90": serialize_scipy_run(scipy_studies["scipy_comfort_90"]),
        "scipy_slsqp_90": serialize_scipy_run(scipy_studies["scipy_slsqp_90"]),
        "scipy_trust_constr_90": serialize_scipy_run(scipy_studies["scipy_trust_constr_90"]),
        "pareto_front": serialize_pareto(scipy_studies["pareto_front"]),
    }
    if "scipy_slsqp_90_multistart" in scipy_studies:
        export_payload["scipy_slsqp_90_multistart"] = serialize_scipy_run(scipy_studies["scipy_slsqp_90_multistart"])

    json_str = json.dumps(export_payload, indent=2)
    (docs_data_dir / "simulation_results.json").write_text(json_str, encoding="utf-8")
    (docs_data_dir / "simulation_results.js").write_text(f"window.SIM_DATA = {json_str};\n", encoding="utf-8")
    print("Done! All assets generated cleanly.")


if __name__ == "__main__":
    main()
