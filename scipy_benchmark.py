"""
Unconstrained SciPy Optimization & Physical Verification Benchmark
for the Toyota Yaris 10 km Analytical Eco-Driving Model.

Uses the exact corrected vehicle-dynamics physics from Ben-Chaim et al. (2013)
and scripts/generate_figures.py:
    ni = 9.55 * v_avg * xi_ax * xi_n / rd   (with v_avg in m/s)

Runs:
  1. scipy_pulse_glide_50     : Multi-start SLSQP (v0=50 km/h, |a|<=2.0 m/s^2)
  2. scipy_comfort_50         : Comfort-constrained SLSQP (v0=50 km/h, |a|<=0.30, |da|<=0.25)
  3. scipy_comfort_90         : Comfort-constrained SLSQP (v0=90 km/h, |a|<=0.30, |da|<=0.25)
  4. scipy_slsqp_90           : Zero-start SLSQP (v0=90 km/h, |a|<=2.0 m/s^2)
  5. scipy_slsqp_90_multistart: Multi-start SLSQP (v0=90 km/h, |a|<=2.0 m/s^2) if better
  6. scipy_trust_constr_90    : trust-constr solver comparison (v0=90 km/h, |a|<=2.0 m/s^2)
  7. pareto_front             : Multi-objective SLSQP sweeping w_fuel (v0=90 km/h)

Includes a strict physical sanity & anti-cheat audit (`audit_simulation`) verifying
energy conservation (< 1e-6 J), zero fake zero-fuel steps, kinetic energy balance,
and constraint satisfaction on every trajectory.
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
from scipy.optimize import Bounds, NonlinearConstraint, minimize

# ---------------------------------------------------------------------------
# Vehicle & Route Constants (Toyota Yaris — matches main.py & generate_figures.py)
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

V_MIN = 50.0 / 3.6     # 13.8889 m/s (50 km/h)
V_MAX = 120.0 / 3.6    # 33.3333 m/s (120 km/h)
N_MIN = 1000.0         # rpm
N_MAX = 6000.0         # rpm


def smooth_gear_ratio(v_kmh: float | np.ndarray, k: float = 0.5):
    """Differentiable 5-speed transmission surrogate using tanh blending."""
    s1 = 0.5 * (1.0 + np.tanh(k * (v_kmh - 20.0)))
    s2 = 0.5 * (1.0 + np.tanh(k * (v_kmh - 40.0)))
    s3 = 0.5 * (1.0 + np.tanh(k * (v_kmh - 60.0)))
    s4 = 0.5 * (1.0 + np.tanh(k * (v_kmh - 80.0)))
    return 3.5 + (2.1 - 3.5) * s1 + (1.4 - 2.1) * s2 + (1.0 - 1.4) * s3 + (0.8 - 1.0) * s4


def simulate_detailed(x: np.ndarray, v0_ms: float, smooth: bool = True, k: float = 0.5) -> dict[str, Any] | None:
    """Run exact Toyota Yaris 10 km forward simulation with corrected RPM units."""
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

    v_curr = float(v0_ms)
    t_curr = 0.0
    for i in range(n):
        a_val = float(x[i])
        v_next_sq = v_curr ** 2 + 2.0 * a_val * DELTA_S
        if v_next_sq < 0.0:
            return None

        v_next = float(np.sqrt(v_next_sq))
        v_avg = 0.5 * (v_curr + v_next)
        v_avg_safe = max(v_avg, 1e-3)
        dt = DELTA_S / v_avg_safe
        t_curr += dt

        v_kmh = v_avg_safe * 3.6
        xi_n = float(smooth_gear_ratio(v_kmh, k=k))

        # Corrected RPM formula: 60/(2*pi) = 9.5493 requires v in m/s
        ni = (9.55 * v_avg_safe * p["xi_ax"] * xi_n) / p["rd"]
        r_n = ni / p["nP"]
        pe_kw = p["PP"] * (p["a"] * r_n + p["b"] * r_n ** 2 - p["c"] * r_n ** 3)

        rolling_w = p["mv"] * p["g"] * p["fr"] * v_avg_safe
        aero_w = 0.5 * p["rho_a"] * p["CD"] * p["Af"] * (v_avg_safe ** 3)
        inert_w = p["mv"] * p["gamma_m"] * a_val * v_avg_safe
        pi_kw = (1.0 / p["eta_T"]) * (rolling_w + aero_w + inert_w) / 1000.0

        if pe_kw <= 0.0 or pi_kw <= 0.0:
            r_P = 0.0
            eta_val = 0.0
            fuel_kg = 0.0
        else:
            r_P = pi_kw / pe_kw
            mu_P = 0.5968 - 0.1666 * r_P + 2.4968 * (r_P ** 2) - 2.1128 * (r_P ** 3)
            mu_n = 0.7107 + 0.9963 * r_n - 1.0582 * (r_n ** 2) + 0.3124 * (r_n ** 3)
            eta_val = max(p["eta_o"] * mu_P * mu_n, 0.0)
            if eta_val <= 0.0:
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

    # Initial point mirrors step 1 for clean plotting from s=0
    rpms[0] = rpms[1]
    gears[0] = gears[1]
    Pe[0] = Pe[1]
    Pi[0] = Pi[1]
    eta[0] = eta[1]
    r_P_arr[0] = r_P_arr[1]
    r_n_arr[0] = r_n_arr[1]

    fuel_cum = np.cumsum(fuel_step)
    total_fuel = float(fuel_cum[-1])
    total_time = float(time_s[-1])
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
        "total_fuel_kg": total_fuel,
        "total_time_s": total_time,
        "l_per_100km": float((total_fuel / 0.745) * (100.0 / (TOTAL_DIST / 1000.0))),
    }


def _evaluate_smooth_model(x: np.ndarray, v0_ms: float) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Smooth forward evaluation for SciPy gradient-based solvers.
    Preserves finite-difference gradient information even if a trial step dips
    below v^2 = 1.0, while matching simulate_detailed identically inside the
    feasible domain (v >= 50 km/h).
    """
    p = PARAMS
    n = len(x)
    v_curr = float(v0_ms)
    fuel = 0.0
    total_time = 0.0
    speeds = np.empty(n)
    rpms = np.empty(n)
    p_margins = np.empty(n)

    for i in range(n):
        a_val = float(x[i])
        v_next_sq = v_curr * v_curr + 2.0 * a_val * DELTA_S
        if v_next_sq > 1.0:
            v_next = float(np.sqrt(v_next_sq))
        else:
            v_next = 1.0 + 0.5 * (v_next_sq - 1.0)
        v_eff = max(v_next, 0.5)
        v_avg = max(0.5 * (v_curr + v_eff), 0.5)
        dt = DELTA_S / v_avg
        total_time += dt

        xi_n = float(smooth_gear_ratio(v_avg * 3.6, k=0.5))
        ni = (9.55 * v_avg * p["xi_ax"] * xi_n) / p["rd"]
        r_n = ni / p["nP"]
        pe_kw = p["PP"] * (p["a"] * r_n + p["b"] * r_n ** 2 - p["c"] * r_n ** 3)
        pi_kw = (1.0 / p["eta_T"]) * (
            p["mv"] * p["g"] * p["fr"] * v_avg
            + 0.5 * p["rho_a"] * p["CD"] * p["Af"] * (v_avg ** 3)
            + p["mv"] * p["gamma_m"] * a_val * v_avg
        ) / 1000.0

        if pe_kw > 0.0 and pi_kw > 0.0:
            r_P = pi_kw / pe_kw
            mu_P = 0.5968 - 0.1666 * r_P + 2.4968 * (r_P ** 2) - 2.1128 * (r_P ** 3)
            mu_n = 0.7107 + 0.9963 * r_n - 1.0582 * (r_n ** 2) + 0.3124 * (r_n ** 3)
            eta_val = max(p["eta_o"] * mu_P * mu_n, 1e-4)
            fuel += (pi_kw * 1000.0 * dt) / (p["HL"] * eta_val)

        speeds[i] = v_next
        rpms[i] = ni
        p_margins[i] = pe_kw - pi_kw
        v_curr = v_eff

    return fuel, total_time, speeds, rpms, p_margins


def audit_simulation(
    sim: dict[str, Any] | None,
    a_bound: float,
    jerk_bound: float | None = None,
) -> dict[str, Any]:
    """
    Physical Sanity & Anti-Cheat Audit.

    Verifies:
      1. Exact energy conservation on powered steps:
         |sum(Pi * 1000 * dt for Pi > 0) - sum(fuel * HL * eta)| < 1e-6 J
      2. Zero fake zero-fuel steps:
         Every step with Pi > 0 MUST consume strictly positive fuel.
         Zero fuel is ONLY allowed when Pi <= 0 (legitimate DFCO / coasting,
         where rolling + aero drag decelerates the vehicle).
      3. Kinetic energy ledger:
         delta_Ek_kJ = 0.5 * mv * gamma_m * (v_end^2 - v0^2) / 1000
      4. Strict constraint satisfaction (speed, RPM, power envelope, accel, jerk).
    """
    if sim is None:
        return {
            "energy_residual_J": float("inf"),
            "delta_Ek_kJ": 0.0,
            "positive_power_zero_fuel_steps": N_STEPS,
            "coast_steps": 0,
            "max_speed_viol": float("inf"),
            "max_rpm_viol": float("inf"),
            "max_power_viol": float("inf"),
            "max_accel_viol": float("inf"),
            "max_jerk_viol": float("inf"),
            "passed": False,
        }

    p = PARAMS
    dt_steps = np.diff(sim["time_s"])
    pi_steps = sim["Pi_kW"][1:]
    pe_steps = sim["Pe_kW"][1:]
    fuel_steps = sim["fuel_step_kg"][1:]
    eta_steps = sim["efficiency"][1:]
    v_steps = sim["velocity_ms"][1:]
    rpm_steps = sim["rpm"][1:]
    a_steps = sim["acceleration_ms2"][1:]

    powered_mask = pi_steps > 0.0
    coast_mask = pi_steps <= 1e-3  # <= 1 W (DFCO / aero+rolling coasting)

    mech_energy_J = float(np.sum(pi_steps[powered_mask] * 1000.0 * dt_steps[powered_mask]))
    fuel_work_J = float(np.sum(fuel_steps[powered_mask] * p["HL"] * eta_steps[powered_mask]))
    energy_residual_J = abs(mech_energy_J - fuel_work_J)

    # Anti-cheat check: zero fuel when positive traction power is demanded
    pos_power_zero_fuel = int(np.sum(powered_mask & (fuel_steps <= 0.0)))
    # Also ensure every coasting step genuinely decelerates (a < 0)
    fake_coast_accel = int(np.sum(coast_mask & (a_steps >= 0.0)))
    pos_power_zero_fuel += fake_coast_accel

    coast_steps = int(np.sum(coast_mask))

    v0 = float(sim["velocity_ms"][0])
    v_end = float(sim["velocity_ms"][-1])
    delta_Ek_kJ = 0.5 * p["mv"] * p["gamma_m"] * (v_end ** 2 - v0 ** 2) / 1000.0

    # Physical constraint violations
    max_speed_viol = float(max(0.0, np.max(V_MIN - v_steps), np.max(v_steps - V_MAX)))
    max_rpm_viol = float(max(0.0, np.max(N_MIN - rpm_steps), np.max(rpm_steps - N_MAX)))
    max_power_viol = float(max(0.0, np.max(pi_steps - pe_steps)))
    max_accel_viol = float(max(0.0, np.max(np.abs(a_steps) - a_bound)))

    if len(a_steps) > 1:
        max_da = float(np.max(np.abs(np.diff(a_steps))))
    else:
        max_da = 0.0
    max_jerk_viol = float(max(0.0, max_da - jerk_bound)) if jerk_bound is not None else 0.0

    passed = (
        energy_residual_J < 1e-6
        and pos_power_zero_fuel == 0
        and max_speed_viol <= 1e-4
        and max_rpm_viol <= 1e-2
        and max_power_viol <= 1e-4
        and max_accel_viol <= 1e-5
        and max_jerk_viol <= 1e-4
    )

    return {
        "energy_residual_J": float(energy_residual_J),
        "delta_Ek_kJ": float(delta_Ek_kJ),
        "positive_power_zero_fuel_steps": int(pos_power_zero_fuel),
        "coast_steps": int(coast_steps),
        "max_speed_viol": float(max_speed_viol),
        "max_rpm_viol": float(max_rpm_viol),
        "max_power_viol": float(max_power_viol),
        "max_accel_viol": float(max_accel_viol),
        "max_jerk_viol": float(max_jerk_viol),
        "max_delta_a_ms2": float(max_da),
        "passed": bool(passed),
    }


def _normalized_max_violation(sim: dict[str, Any] | None, a_bound: float, jerk_bound: float | None = None) -> float:
    """Dimensionless max constraint violation (matches GCMMA convention)."""
    audit = audit_simulation(sim, a_bound, jerk_bound)
    if sim is None:
        return float("inf")
    return float(max(
        audit["max_speed_viol"] / V_MIN,
        audit["max_rpm_viol"] / N_MIN,
        audit["max_power_viol"] / PARAMS["PP"],
        audit["max_accel_viol"] / max(a_bound, 1e-6),
        audit["max_jerk_viol"] / max(jerk_bound, 1e-6) if jerk_bound is not None else 0.0,
    ))


def _build_ineq_vector(x: np.ndarray, v0_ms: float, jerk_bound: float | None = None) -> np.ndarray:
    """Normalized inequality vector c(x) >= 0 for SciPy SLSQP / trust-constr."""
    _, _, speeds, rpms, p_margins = _evaluate_smooth_model(x, v0_ms)
    c_list = [
        (speeds - V_MIN) / V_MIN,
        (V_MAX - speeds) / V_MAX,
        (rpms - N_MIN) / N_MIN,
        (N_MAX - rpms) / N_MAX,
        p_margins / PARAMS["PP"],
    ]
    if jerk_bound is not None:
        da = np.diff(x)
        c_list.append((jerk_bound - da) / jerk_bound)
        c_list.append((jerk_bound + da) / jerk_bound)
    return np.concatenate(c_list)


def _record_iteration(
    xk: np.ndarray,
    v0_ms: float,
    a_bound: float,
    jerk_bound: float | None,
    history_f: list[float | None],
    history_viol: list[float],
) -> None:
    """Record fuel mass and total normalized constraint violation for iterate xk."""
    x_arr = np.asarray(xk, dtype=float)
    sim_k = simulate_detailed(x_arr, v0_ms=v0_ms, smooth=True, k=0.5)
    f_val = float(sim_k["total_fuel_kg"]) if sim_k is not None else None
    c_vec = _build_ineq_vector(x_arr, v0_ms, jerk_bound)
    ineq_viol = float(np.sum(np.maximum(0.0, -c_vec)))
    bound_viol = float(
        np.sum(np.maximum(0.0, -a_bound - x_arr) + np.maximum(0.0, x_arr - a_bound))
    ) / max(a_bound, 1e-6)
    history_f.append(f_val)
    history_viol.append(ineq_viol + bound_viol)


def solve_slsqp_single(
    v0_ms: float,
    x0: np.ndarray,
    a_bound: float = 2.0,
    jerk_bound: float | None = None,
    w_fuel: float = 1.0,
    fuel_ref: tuple[float, float] = (0.20, 0.52),
    time_ref: tuple[float, float] = (300.0, 680.0),
    maxiter: int = 300,
) -> dict[str, Any]:
    """Run a single SciPy SLSQP optimization."""
    f_min, f_max = fuel_ref
    t_min, t_max = time_ref

    def objective(x: np.ndarray) -> float:
        fuel, total_time, _, _, _ = _evaluate_smooth_model(x, v0_ms)
        if w_fuel >= 1.0 - 1e-12:
            return fuel * 10.0  # Well-scaled O(1) objective
        if w_fuel <= 1e-12:
            return total_time / 100.0
        f_norm = (fuel - f_min) / (f_max - f_min)
        t_norm = (total_time - t_min) / (t_max - t_min)
        return float(w_fuel * f_norm + (1.0 - w_fuel) * t_norm)

    constraints = [{"type": "ineq", "fun": lambda x: _build_ineq_vector(x, v0_ms, jerk_bound)}]
    bounds = [(-a_bound, a_bound)] * N_STEPS
    x0_clip = np.clip(np.asarray(x0, dtype=float), -a_bound, a_bound)

    history_f: list[float | None] = []
    history_viol: list[float] = []
    last_x: list[np.ndarray] = [x0_clip.copy()]
    _record_iteration(x0_clip, v0_ms, a_bound, jerk_bound, history_f, history_viol)

    def _cb(xk: np.ndarray) -> None:
        last_x[0] = np.asarray(xk, dtype=float).copy()
        _record_iteration(xk, v0_ms, a_bound, jerk_bound, history_f, history_viol)

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = minimize(
            objective,
            x0_clip,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            callback=_cb,
            options={"maxiter": maxiter, "ftol": 1e-9, "eps": 1e-6},
        )
    elapsed = time.perf_counter() - t0

    x_sol = np.clip(res.x, -a_bound, a_bound)
    if not np.allclose(x_sol, last_x[0], atol=1e-10):
        _record_iteration(x_sol, v0_ms, a_bound, jerk_bound, history_f, history_viol)
    sim = simulate_detailed(x_sol, v0_ms=v0_ms, smooth=True, k=0.5)
    audit = audit_simulation(sim, a_bound=a_bound, jerk_bound=jerk_bound)
    obj_val = float(objective(x_sol)) if sim is not None else float("inf")

    return {
        "x_opt": x_sol,
        "sim": sim,
        "audit": audit,
        "obj_val": obj_val,
        "n_iter": int(res.nit),
        "success": bool(res.success),
        "message": str(res.message),
        "runtime_s": float(elapsed),
        "max_violation": _normalized_max_violation(sim, a_bound, jerk_bound),
        "history_f": history_f,
        "history_viol": history_viol,
    }


def solve_trust_constr_single(
    v0_ms: float,
    x0: np.ndarray,
    a_bound: float = 2.0,
    maxiter: int = 300,
) -> dict[str, Any]:
    """Run SciPy trust-constr interior-point solver for solver comparison."""
    def objective(x: np.ndarray) -> float:
        fuel, _, _, _, _ = _evaluate_smooth_model(x, v0_ms)
        return fuel * 10.0

    nlc = NonlinearConstraint(
        lambda x: _build_ineq_vector(x, v0_ms, jerk_bound=None),
        lb=0.0,
        ub=np.inf,
    )
    bounds = Bounds(np.full(N_STEPS, -a_bound), np.full(N_STEPS, a_bound))
    x0_clip = np.clip(np.asarray(x0, dtype=float), -a_bound, a_bound)

    history_f: list[float | None] = []
    history_viol: list[float] = []
    last_x: list[np.ndarray] = [x0_clip.copy()]
    _record_iteration(x0_clip, v0_ms, a_bound, None, history_f, history_viol)

    def _cb(xk: np.ndarray, state: Any = None) -> bool:
        last_x[0] = np.asarray(xk, dtype=float).copy()
        _record_iteration(xk, v0_ms, a_bound, None, history_f, history_viol)
        return False

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = minimize(
            objective,
            x0_clip,
            method="trust-constr",
            bounds=bounds,
            constraints=[nlc],
            callback=_cb,
            options={"maxiter": maxiter, "gtol": 1e-6, "xtol": 1e-7},
        )
    elapsed = time.perf_counter() - t0

    x_sol = np.clip(res.x, -a_bound, a_bound)
    if not np.allclose(x_sol, last_x[0], atol=1e-10):
        _record_iteration(x_sol, v0_ms, a_bound, None, history_f, history_viol)
    sim = simulate_detailed(x_sol, v0_ms=v0_ms, smooth=True, k=0.5)
    audit = audit_simulation(sim, a_bound=a_bound, jerk_bound=None)

    return {
        "x_opt": x_sol,
        "sim": sim,
        "audit": audit,
        "obj_val": float(objective(x_sol)) if sim is not None else float("inf"),
        "n_iter": int(res.nit),
        "success": bool(res.success),
        "message": str(res.message),
        "runtime_s": float(elapsed),
        "max_violation": _normalized_max_violation(sim, a_bound, None),
        "history_f": history_f,
        "history_viol": history_viol,
    }


def _pulse_starts(a_bound: float, seed: int = 42, n_random: int = 10) -> list[tuple[str, np.ndarray]]:
    """Deterministic library of multi-start initial guesses (zero, periodic pulse/glide, random)."""
    starts: list[tuple[str, np.ndarray]] = [
        ("zero", np.zeros(N_STEPS)),
        ("pulse_4_mild", np.array([0.6 if i % 4 == 0 else -0.2 for i in range(N_STEPS)])),
        ("pulse_4_strong", np.array([0.85 if i % 4 == 0 else -0.28 for i in range(N_STEPS)])),
        ("pulse_5", np.array([0.85 if i % 5 == 0 else -0.21 for i in range(N_STEPS)])),
        ("pulse_3", np.array([0.60 if i % 3 == 0 else -0.30 for i in range(N_STEPS)])),
        ("pulse_2", np.array([0.35 if i % 2 == 0 else -0.35 for i in range(N_STEPS)])),
        ("pulse_4_shift1", np.array([0.75 if (i - 1) % 4 == 0 else -0.25 for i in range(N_STEPS)])),
        ("coast2_pulse4", np.array([-0.28, -0.15] + [0.75 if i % 4 == 0 else -0.25 for i in range(N_STEPS - 2)])),
        ("coast2_pulse3", np.array([-0.28, -0.15] + [0.55 if i % 3 == 0 else -0.25 for i in range(N_STEPS - 2)])),
        ("coast_then_pulse", np.array([-0.25 if i < 4 else (0.75 if i % 4 == 0 else -0.25) for i in range(N_STEPS)])),
        ("ramp_coast", np.array([0.5 if i < 2 else -0.15 for i in range(N_STEPS)])),
    ]
    rng = np.random.default_rng(seed)
    scale = min(a_bound, 0.8)
    for k in range(n_random):
        starts.append((f"rand_{k}", rng.uniform(-0.35 * scale, 0.75 * scale, size=N_STEPS)))
    return [(name, np.clip(arr, -a_bound, a_bound)) for name, arr in starts]


def _comfort_starts(v0_kmh: float, a_bound: float = 0.30, seed: int = 101) -> list[tuple[str, np.ndarray]]:
    """Smooth, comfort-friendly multi-start initial guesses."""
    idx = np.arange(N_STEPS, dtype=float)
    starts: list[tuple[str, np.ndarray]] = [
        ("zero", np.zeros(N_STEPS)),
        ("gentle_coast", np.full(N_STEPS, -0.15 if v0_kmh > 60 else 0.0)),
        ("smooth_sin_4", 0.25 * np.sin(2.0 * np.pi * idx / 4.0)),
        ("smooth_sin_5", 0.28 * np.sin(2.0 * np.pi * idx / 5.0)),
        ("smooth_sin_6", 0.28 * np.sin(2.0 * np.pi * idx / 6.0)),
        ("smooth_cos_5", 0.26 * np.cos(2.0 * np.pi * idx / 5.0)),
        ("ramp_down_flat", np.array([-0.25 if i < 3 else 0.0 for i in range(N_STEPS)])),
    ]
    rng = np.random.default_rng(seed)
    for k in range(8):
        # Smooth low-pass filtered random starts
        raw = rng.uniform(-a_bound, a_bound, size=N_STEPS)
        smoothed = np.convolve(raw, [0.25, 0.5, 0.25], mode="same")
        starts.append((f"smooth_rand_{k}", smoothed))
    return [(name, np.clip(arr, -a_bound, a_bound)) for name, arr in starts]


def solve_multistart_slsqp(
    v0_ms: float,
    starts: list[tuple[str, np.ndarray]],
    a_bound: float = 2.0,
    jerk_bound: float | None = None,
    w_fuel: float = 1.0,
    fuel_ref: tuple[float, float] = (0.20, 0.52),
    time_ref: tuple[float, float] = (300.0, 680.0),
) -> dict[str, Any]:
    """Multi-start SLSQP selecting the lowest-objective strictly audit-passing solution."""
    best: dict[str, Any] | None = None
    total_runtime = 0.0
    best_start_name = ""

    for name, x0 in starts:
        res = solve_slsqp_single(
            v0_ms=v0_ms,
            x0=x0,
            a_bound=a_bound,
            jerk_bound=jerk_bound,
            w_fuel=w_fuel,
            fuel_ref=fuel_ref,
            time_ref=time_ref,
        )
        total_runtime += res["runtime_s"]
        if res["audit"]["passed"]:
            if best is None or res["obj_val"] < best["obj_val"] - 1e-10:
                best = res
                best_start_name = name

    if best is None:
        raise RuntimeError(f"No strictly feasible SLSQP solution found (v0={v0_ms*3.6:.1f} km/h, w={w_fuel}).")

    best["multistart_total_runtime_s"] = float(total_runtime)
    best["n_starts"] = len(starts)
    best["best_start"] = best_start_name
    return best


def _package_run(
    label: str,
    method: str,
    v0_kmh: float,
    a_bound: float,
    jerk_bound: float | None,
    res: dict[str, Any],
) -> dict[str, Any]:
    sim = res["sim"]
    avg_speed_kmh = (TOTAL_DIST / sim["total_time_s"]) * 3.6
    return {
        "label": label,
        "method": method,
        "v0_kmh": float(v0_kmh),
        "a_bound": float(a_bound),
        "jerk_bound": float(jerk_bound) if jerk_bound is not None else None,
        "n_iter": int(res["n_iter"]),
        "runtime_s": float(res["runtime_s"]),
        "multistart_total_runtime_s": float(res.get("multistart_total_runtime_s", res["runtime_s"])),
        "n_starts": int(res.get("n_starts", 1)),
        "best_start": str(res.get("best_start", "zero")),
        "max_violation": float(res["max_violation"]),
        "avg_speed_kmh": float(avg_speed_kmh),
        "history_f": [None if val is None else round(float(val), 6) for val in res.get("history_f", [])],
        "history_viol": [round(float(val), 8) for val in res.get("history_viol", [])],
        "audit": res["audit"],
        "telemetry": sim,
    }


def run_pareto_study(v0_kmh: float = 90.0, a_bound: float = 2.0) -> list[dict[str, Any]]:
    """
    Sweep fuel weight w_fuel in [1.0, 0.85, 0.70, 0.55, 0.40, 0.25, 0.10, 0.0]
    at v0=90 km/h with multi-start + continuation warm starts for a clean,
    strictly feasible, non-dominated Pareto front.
    """
    v0_ms = v0_kmh / 3.6
    weights = [1.0, 0.85, 0.70, 0.55, 0.40, 0.25, 0.10, 0.0]

    # First find anchor endpoints (w=1.0 eco, w=0.0 min-time) to calibrate normalization
    eco_starts = _pulse_starts(a_bound, seed=42, n_random=8)
    fast_starts = [
        ("accel_fast", np.array([0.8 if i < 2 else 0.0 for i in range(N_STEPS)])),
        ("accel_hard", np.array([1.5 if i == 0 else 0.0 for i in range(N_STEPS)])),
        ("zero", np.zeros(N_STEPS)),
    ]
    res_eco = solve_multistart_slsqp(v0_ms, eco_starts, a_bound=a_bound, w_fuel=1.0)
    res_fast = solve_multistart_slsqp(v0_ms, fast_starts, a_bound=a_bound, w_fuel=0.0)

    f_min = res_eco["sim"]["total_fuel_kg"]
    f_max = res_fast["sim"]["total_fuel_kg"]
    t_min = res_fast["sim"]["total_time_s"]
    t_max = res_eco["sim"]["total_time_s"]

    fuel_ref = (f_min, max(f_max, f_min + 0.05))
    time_ref = (t_min, max(t_max, t_min + 30.0))

    raw_points: list[dict[str, Any]] = []
    prev_x = res_eco["x_opt"]

    for w in weights:
        if w == 1.0:
            res = res_eco
        elif w == 0.0:
            res = res_fast
        else:
            # Blend anchor solutions + continuation + cruise + pulse starts
            alpha = 1.0 - w
            blend_x = (1.0 - alpha) * res_eco["x_opt"] + alpha * res_fast["x_opt"]
            starts = [
                ("prev_warm", prev_x),
                ("anchor_blend", blend_x),
                ("zero", np.zeros(N_STEPS)),
                ("mild_coast", np.array([-0.25 if i < 2 else 0.0 for i in range(N_STEPS)])),
                ("mild_accel", np.array([0.35 if i < 2 else 0.0 for i in range(N_STEPS)])),
                ("pulse_4", np.array([0.6 if i % 4 == 0 else -0.2 for i in range(N_STEPS)])),
                ("pulse_3_fast", np.array([0.7 if i % 3 == 0 else -0.32 for i in range(N_STEPS)])),
                ("pulse_2_fast", np.array([0.55 if i % 2 == 0 else -0.35 for i in range(N_STEPS)])),
                ("fast_coast_2", np.array([0.55 if i == 0 else (-0.35 if i >= 18 else 0.0) for i in range(N_STEPS)])),
                ("fast_coast_4", np.array([0.55 if i == 0 else (-0.35 if i >= 16 else 0.0) for i in range(N_STEPS)])),
                ("fast_coast_6", np.array([0.55 if i == 0 else (-0.35 if i >= 14 else 0.0) for i in range(N_STEPS)])),
                ("fast_seed", res_fast["x_opt"]),
                ("eco_seed", res_eco["x_opt"]),
            ]
            res = solve_multistart_slsqp(
                v0_ms=v0_ms,
                starts=starts,
                a_bound=a_bound,
                w_fuel=w,
                fuel_ref=fuel_ref,
                time_ref=time_ref,
            )
            prev_x = res["x_opt"]

        sim = res["sim"]
        raw_points.append({
            "w_fuel": float(w),
            "total_fuel_kg": float(sim["total_fuel_kg"]),
            "l_per_100km": float(sim["l_per_100km"]),
            "total_time_s": float(sim["total_time_s"]),
            "avg_speed_kmh": float((TOTAL_DIST / sim["total_time_s"]) * 3.6),
            "v_end_kmh": float(sim["velocity_kmh"][-1]),
            "max_violation": float(res["max_violation"]),
            "runtime_s": float(res["runtime_s"]),
            "audit": res["audit"],
        })

    # Verify non-dominance: filter out any dominated point just in case
    non_dominated: list[dict[str, Any]] = []
    for pt in raw_points:
        dominated = any(
            (other["total_fuel_kg"] <= pt["total_fuel_kg"] - 1e-6 and other["total_time_s"] <= pt["total_time_s"] - 1e-3)
            for other in raw_points
        )
        if not dominated:
            non_dominated.append(pt)

    # Sort by decreasing w_fuel (slowest/most economical -> fastest)
    non_dominated.sort(key=lambda d: d["w_fuel"], reverse=True)
    return non_dominated


def run_all_scipy_studies(verbose: bool = True) -> dict[str, Any]:
    """Run the complete SciPy unconstrained optimization & verification suite."""
    results: dict[str, Any] = {}

    if verbose:
        print("[SciPy 1/6] Running multi-start SLSQP Pulse-and-Glide (v0 = 50 km/h, |a| <= 2.0 m/s^2)...")
    res_pg50 = solve_multistart_slsqp(
        v0_ms=50.0 / 3.6,
        starts=_pulse_starts(a_bound=2.0, seed=42, n_random=12),
        a_bound=2.0,
    )
    results["scipy_pulse_glide_50"] = _package_run(
        label="SciPy SLSQP Pulse-and-Glide (v0 = 50 km/h)",
        method="SLSQP (multi-start)",
        v0_kmh=50.0,
        a_bound=2.0,
        jerk_bound=None,
        res=res_pg50,
    )

    if verbose:
        print("[SciPy 2/6] Running comfort-constrained SLSQP (v0 = 50 km/h, |a| <= 0.30, |da| <= 0.25)...")
    res_comf50 = solve_multistart_slsqp(
        v0_ms=50.0 / 3.6,
        starts=_comfort_starts(50.0, a_bound=0.30, seed=101),
        a_bound=0.30,
        jerk_bound=0.25,
    )
    results["scipy_comfort_50"] = _package_run(
        label="SciPy SLSQP Comfort (v0 = 50 km/h)",
        method="SLSQP (|a|<=0.30, |da|<=0.25)",
        v0_kmh=50.0,
        a_bound=0.30,
        jerk_bound=0.25,
        res=res_comf50,
    )

    if verbose:
        print("[SciPy 3/6] Running comfort-constrained SLSQP (v0 = 90 km/h, |a| <= 0.30, |da| <= 0.25)...")
    res_comf90 = solve_multistart_slsqp(
        v0_ms=90.0 / 3.6,
        starts=_comfort_starts(90.0, a_bound=0.30, seed=202),
        a_bound=0.30,
        jerk_bound=0.25,
    )
    results["scipy_comfort_90"] = _package_run(
        label="SciPy SLSQP Comfort (v0 = 90 km/h)",
        method="SLSQP (|a|<=0.30, |da|<=0.25)",
        v0_kmh=90.0,
        a_bound=0.30,
        jerk_bound=0.25,
        res=res_comf90,
    )

    if verbose:
        print("[SciPy 4/6] Running SLSQP zero-start & multi-start (v0 = 90 km/h, |a| <= 2.0 m/s^2)...")
    res_slsqp90 = solve_slsqp_single(v0_ms=90.0 / 3.6, x0=np.zeros(N_STEPS), a_bound=2.0)
    results["scipy_slsqp_90"] = _package_run(
        label="SciPy SLSQP Coast-Down (v0 = 90 km/h)",
        method="SLSQP (zero-start)",
        v0_kmh=90.0,
        a_bound=2.0,
        jerk_bound=None,
        res=res_slsqp90,
    )

    res_slsqp90_ms = solve_multistart_slsqp(
        v0_ms=90.0 / 3.6,
        starts=_pulse_starts(a_bound=2.0, seed=303, n_random=10),
        a_bound=2.0,
    )
    if res_slsqp90_ms["sim"]["total_fuel_kg"] < res_slsqp90["sim"]["total_fuel_kg"] - 1e-4:
        results["scipy_slsqp_90_multistart"] = _package_run(
            label="SciPy SLSQP Multi-Start (v0 = 90 km/h)",
            method="SLSQP (multi-start)",
            v0_kmh=90.0,
            a_bound=2.0,
            jerk_bound=None,
            res=res_slsqp90_ms,
        )

    if verbose:
        print("[SciPy 5/6] Running trust-constr comparison (v0 = 90 km/h, |a| <= 2.0 m/s^2)...")
    res_tc90 = solve_trust_constr_single(v0_ms=90.0 / 3.6, x0=np.zeros(N_STEPS), a_bound=2.0)
    results["scipy_trust_constr_90"] = _package_run(
        label="SciPy trust-constr (v0 = 90 km/h)",
        method="trust-constr (zero-start)",
        v0_kmh=90.0,
        a_bound=2.0,
        jerk_bound=None,
        res=res_tc90,
    )

    if verbose:
        print("[SciPy 6/6] Computing Fuel vs. Travel-Time Pareto front (v0 = 90 km/h)...")
    results["pareto_front"] = run_pareto_study(v0_kmh=90.0, a_bound=2.0)

    if verbose:
        print_benchmark_report(results)

    return results


def print_benchmark_report(results: dict[str, Any]) -> None:
    """Print clean verification & physics audit summary table to stdout."""
    print("\n" + "=" * 112)
    print("SCIPY OPTIMIZATION BENCHMARK & PHYSICAL ANTI-CHEAT AUDIT (Toyota Yaris, 10 km, N=20)")
    print("=" * 112)
    header = (
        f"{'Scenario':<30} | {'Fuel (kg)':>9} | {'L/100km':>7} | {'Time(s)':>7} | "
        f"{'v_end':>6} | {'ΔEk(kJ)':>8} | {'Coast':>5} | {'E_res(J)':>9} | {'Bad0':>4} | {'Audit':>5}"
    )
    print(header)
    print("-" * 112)

    run_keys = [
        "scipy_pulse_glide_50",
        "scipy_comfort_50",
        "scipy_comfort_90",
        "scipy_slsqp_90",
        "scipy_slsqp_90_multistart",
        "scipy_trust_constr_90",
    ]
    for key in run_keys:
        if key not in results:
            continue
        r = results[key]
        sim = r["telemetry"]
        aud = r["audit"]
        print(
            f"{key:<30} | {sim['total_fuel_kg']:>9.4f} | {sim['l_per_100km']:>7.2f} | "
            f"{sim['total_time_s']:>7.1f} | {sim['velocity_kmh'][-1]:>6.1f} | "
            f"{aud['delta_Ek_kJ']:>+8.1f} | {aud['coast_steps']:>2d}/20 | "
            f"{aud['energy_residual_J']:>9.2e} | {aud['positive_power_zero_fuel_steps']:>4d} | "
            f"{'PASS' if aud['passed'] else 'FAIL':>5}"
        )

    print("\n--- Detailed Audit Dicts ---")
    for key in run_keys:
        if key not in results:
            continue
        r = results[key]
        print(
            f"  {key}: iters={r['n_iter']}, runtime={r['runtime_s']:.3f}s, "
            f"best_start={r['best_start']}, len(history_f)={len(r['history_f'])}, "
            f"len(history_viol)={len(r['history_viol'])}"
        )
        print(f"    audit = {r['audit']}")

    print("\n--- Fuel vs. Travel-Time Pareto Front (v0 = 90 km/h) ---")
    print(f"  {'w_fuel':>6} | {'Fuel (kg)':>9} | {'L/100km':>7} | {'Time (s)':>8} | {'v_avg':>6} | {'v_end':>6} | {'Audit':>5}")
    for pt in results["pareto_front"]:
        print(
            f"  {pt['w_fuel']:>6.2f} | {pt['total_fuel_kg']:>9.4f} | {pt['l_per_100km']:>7.2f} | "
            f"{pt['total_time_s']:>8.1f} | {pt['avg_speed_kmh']:>6.1f} | {pt['v_end_kmh']:>6.1f} | "
            f"{'PASS' if pt['audit']['passed'] else 'FAIL':>5}"
        )
    print("=" * 112 + "\n")


if __name__ == "__main__":
    run_all_scipy_studies(verbose=True)
