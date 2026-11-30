"""
Generate publication-grade figures and verified simulation JSON for the
Oleng_trabalho portfolio README and GitHub Pages showcase.

Uses the repository's custom GCMMA optimizer (gcmma_simples.py) and the
physically corrected Toyota Yaris analytical model (Ben-Chaim et al., 2013).
"""

import json
import os
import sys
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


def plot_gear_smoothing_and_efficiency_map(out_path: Path, opt_90: dict):
    """2-panel figure: (A) Discrete vs tanh smooth gear ratios, (B) 2D Engine Efficiency Map."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1), gridspec_kw={"width_ratios": [1.0, 1.15]})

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
    rp_grid = np.linspace(0.05, 1.0, 220)
    RN, RP = np.meshgrid(rn_grid, rp_grid)
    MU_P = 0.5968 - 0.1666 * RP + 2.4968 * (RP ** 2) - 2.1128 * (RP ** 3)
    MU_N = 0.7107 + 0.9963 * RN - 1.0582 * (RN ** 2) + 0.3124 * (RN ** 3)
    ETA = np.clip(PARAMS["eta_o"] * MU_P * MU_N, 0.0, None) * 100.0  # in %

    levels = np.linspace(12, 38, 14)
    cf = ax2.contourf(RN * PARAMS["nP"], RP * 100.0, ETA, levels=levels, cmap="viridis", extend="both")
    cs = ax2.contour(RN * PARAMS["nP"], RP * 100.0, ETA, levels=[18, 22, 26, 30, 34, 37], colors="white", linewidths=0.75, alpha=0.8)
    ax2.clabel(cs, fmt="%.0f%%", fontsize=8, inline=True)

    # Steady-state cruise curve (50 to 120 km/h)
    cruise_v = np.linspace(50, 120, 40)
    cruise_rpm, cruise_rp = [], []
    for vk in cruise_v:
        sim_c = simulate_detailed(np.zeros(1), v0_ms=vk / 3.6, smooth=True, k=0.5)
        cruise_rpm.append(sim_c["rpm"][1])
        cruise_rp.append(sim_c["r_P"][1] * 100.0)
    ax2.plot(cruise_rpm, cruise_rp, color="#F8FAFC", lw=2.2, ls="--", label="Steady cruise (50→120 km/h)")

    # Overlay GCMMA trajectory (v0 = 90 km/h)
    valid = opt_90["r_P"][1:] > 0.01
    ax2.scatter(
        opt_90["rpm"][1:][valid],
        opt_90["r_P"][1:][valid] * 100.0,
        c=C_ORANGE, s=44, edgecolors="white", linewidths=0.9, zorder=5,
        label="GCMMA trajectory (v₀ = 90 km/h)",
    )
    # Mark optimal peak efficiency island
    max_idx = np.unravel_index(np.argmax(ETA), ETA.shape)
    ax2.plot(RN[max_idx] * PARAMS["nP"], RP[max_idx] * 100.0, marker="*", markersize=12, color="#FDE047", markeredgecolor="#1E293B", zorder=6)
    ax2.annotate(
        f"Peak η ≈ {ETA[max_idx]:.1f}%",
        xy=(RN[max_idx] * PARAMS["nP"], RP[max_idx] * 100.0),
        xytext=(RN[max_idx] * PARAMS["nP"] + 650, RP[max_idx] * 100.0 - 9),
        color="white", fontsize=8.5, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#FDE047", lw=1.1),
    )

    cbar = fig.colorbar(cf, ax=ax2, pad=0.02)
    cbar.set_label("Engine Thermal Efficiency, η (%)", fontsize=9.5, color="#1E293B")
    cbar.outline.set_visible(False)

    ax2.set_title("B. Engine Efficiency Map η(RPM, Load Ratio)", pad=12, loc="left")
    ax2.set_xlabel("Engine Speed, nᵢ (RPM)")
    ax2.set_ylabel("Engine Load Ratio, Pᵢ / Pₑ (%)")
    ax2.set_xlim(1000, 6000)
    ax2.set_ylim(5, 100)
    ax2.legend(frameon=True, facecolor="#0F172A", framealpha=0.78, edgecolor="none", labelcolor="white", fontsize=8.2, loc="upper left")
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


def main():
    configure_matplotlib()
    assets_dir = REPO_ROOT / "assets"
    docs_data_dir = REPO_ROOT / "docs" / "data"
    assets_dir.mkdir(parents=True, exist_ok=True)
    docs_data_dir.mkdir(parents=True, exist_ok=True)

    print("1/4 Running GCMMA (v0 = 50 km/h, urban entry)...")
    opt_solver_50 = Otimizador(make_gcmma_problem(50.0 / 3.6, a_bound=0.5), move=0.1, max_iter=45, verbose=False)
    x_opt_50 = opt_solver_50.otimizar()
    sim_opt_50 = simulate_detailed(x_opt_50, v0_ms=50.0 / 3.6, smooth=True, k=0.5)

    print("2/4 Running GCMMA (v0 = 90 km/h, highway-to-optimal deceleration)...")
    opt_solver_90 = Otimizador(make_gcmma_problem(90.0 / 3.6, a_bound=0.5), move=0.1, max_iter=45, verbose=False)
    x_opt_90 = opt_solver_90.otimizar()
    sim_opt_90 = simulate_detailed(x_opt_90, v0_ms=90.0 / 3.6, smooth=True, k=0.5)

    print("3/4 Evaluating constant-speed cruise baselines (50, 70, 90, 110, 120 km/h)...")
    baselines = {}
    for v_kmh in [50, 70, 90, 110, 120]:
        baselines[str(v_kmh)] = simulate_detailed(np.zeros(N_STEPS), v0_ms=v_kmh / 3.6, smooth=True, k=0.5)

    print("\n--- Verified Optimization Summary (10 km Route) ---")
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
    print(f"  GCMMA (v0=50) iters: {opt_solver_50.n_iter}, max violation: {opt_solver_50.violacao:.2e}")
    print(f"  GCMMA (v0=90) iters: {opt_solver_90.n_iter}, max violation: {opt_solver_90.violacao:.2e}")

    print("\n4/4 Rendering figures and exporting docs/data/simulation_results.json...")
    build_hero_banner_svg(assets_dir / "hero_banner.svg", sim_opt_90, baselines["90"])
    plot_gear_smoothing_and_efficiency_map(assets_dir / "gear_smoothing_and_efficiency_map.png", sim_opt_90)
    plot_vehicle_dynamics_dashboard(assets_dir / "vehicle_dynamics_dashboard.png", sim_opt_50, sim_opt_90, baselines)
    plot_gcmma_convergence(assets_dir / "gcmma_convergence.png", opt_solver_90.historico, opt_solver_50.historico)

    def to_json_safe(sim):
        return {
            k: ([round(float(x), 5) for x in v] if isinstance(v, np.ndarray) else round(float(v), 5))
            for k, v in sim.items()
        }

    export_payload = {
        "vehicle": "Toyota Yaris (2013 benchmark params)",
        "route_km": TOTAL_DIST / 1000.0,
        "n_steps": N_STEPS,
        "delta_s_m": DELTA_S,
        "params": PARAMS,
        "gcmma_v0_50": {
            "telemetry": to_json_safe(sim_opt_50),
            "n_iter": int(opt_solver_50.n_iter),
            "max_violation": float(opt_solver_50.violacao),
            "history_f": [None if val >= 1e9 else round(float(val), 6) for val in opt_solver_50.historico["f"]],
            "history_viol": [round(float(val), 8) for val in opt_solver_50.historico["violacao"]],
        },
        "gcmma_v0_90": {
            "telemetry": to_json_safe(sim_opt_90),
            "n_iter": int(opt_solver_90.n_iter),
            "max_violation": float(opt_solver_90.violacao),
            "history_f": [None if val >= 1e9 else round(float(val), 6) for val in opt_solver_90.historico["f"]],
            "history_viol": [round(float(val), 8) for val in opt_solver_90.historico["violacao"]],
        },
        "baselines": {k: to_json_safe(v) for k, v in baselines.items()},
    }
    json_str = json.dumps(export_payload, indent=2)
    (docs_data_dir / "simulation_results.json").write_text(json_str, encoding="utf-8")
    (docs_data_dir / "simulation_results.js").write_text(f"window.SIM_DATA = {json_str};\n", encoding="utf-8")
    print("Done! All assets generated cleanly.")


if __name__ == "__main__":
    main()
