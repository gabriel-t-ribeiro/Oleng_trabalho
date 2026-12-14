<div align="center">

![Vehicle Fuel Consumption Optimization with Custom GCMMA](assets/hero_banner.svg)

[![Interactive Showcase](https://img.shields.io/badge/Live_Demo-Interactive_Showcase-0B57D0?style=for-the-badge&logo=googlechrome&logoColor=white)](https://gabriel-t-ribeiro.github.io/Oleng_trabalho/)
[![Published Report](https://img.shields.io/badge/DOI-10.48528%2F48c3--x460_(pp._79%E2%80%9387)-059669?style=for-the-badge&logo=doi&logoColor=white)](https://doi.org/10.48528/48c3-x460)
[![Full Paper PDF](https://img.shields.io/badge/Report-Download_PDF-DC2626?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](docs/ONLE_2026_GCMMA_Report.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge)](LICENSE)

</div>

---

## Overview

This repository presents an end-to-end **Nonlinear Engineering Optimization** study minimizing the fuel consumption of a **5-speed Toyota Yaris** over a discretized **10 km** route ($\Delta s = 500\text{ m}$, $N = 20$ acceleration controls, $100$ nonlinear constraints). Rather than relying on black-box solvers, the optimization loop is driven by a **from-scratch GCMMA (Globally Convergent Method of Moving Asymptotes)** implementation (`gcmma_simples.py`) paired with a unit-verified analytical powertrain model (`analytic_formulation.py`).

> **Explore interactively:** Open the **[Live Interactive Showcase](https://gabriel-t-ribeiro.github.io/Oleng_trabalho/)** (or open [`docs/index.html`](docs/index.html) locally in any browser) to test real-time powertrain efficiency maps, `tanh` gear smoothing, an interactive SCP/GCMMA line-search sandbox, and full-resolution animations.

### Engineering Highlights

- **From-Scratch GCMMA Engine:** Implements Svanberg (1987) / Zillober (1993) adaptive moving asymptotes, convex separable dual subproblems, and artificial-variable constraint relaxation—modular enough to solve three distinct engineering problems in the [published report](docs/ONLE_2026_GCMMA_Report.pdf) (`DOI: 10.48528/48c3-x460`, **pp. 79–87**: vehicle fuel consumption, dental prosthesis lifespan, and 2D truss topology optimization).
- **Dimensional-Analysis Bug Fix in the Literature:** Identified and corrected a missing velocity multiplier in Equation (12) of Ben-Chaim, Shmerling & Kuperman (*Energies*, 2013), where the inertial term summed Force ($\text{N}$) directly with Power ($\text{W}$), verified via `pint` physical-unit enforcement.
- **Differentiable Gearbox Surrogate:** Replaced discrete 5-speed step ratios with smooth hyperbolic-tangent (`tanh`) blending functions so finite-difference gradients remain continuous across shift thresholds.
- **Honest Solver Diagnostics & SciPy Verification:** Documents the empirical failure of GCMMA on discrete ICE gearboxes and then lifts the coursework constraints in [`scipy_benchmark.py`](scipy_benchmark.py) using SciPy `SLSQP` and `trust-constr`—proving energy-conserving Pulse-and-Glide discovery, comfort-constrained bounds, and the full fuel-vs-time Pareto frontier.

---

## Visual Showcase & Verified Results

### 1. Vehicle Dynamics & 10 km Fuel Telemetry

![Toyota Yaris 10 km Route — GCMMA Optimization Telemetry](assets/vehicle_dynamics_dashboard.png)

| Driving Strategy (10 km Route) | Total Fuel (kg) | Consumption (L/100 km) | Travel Time (s) | Final Speed (km/h) | vs. 90 km/h Cruise |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline Cruise — 120 km/h | 0.4448 | 5.97 | 300.0 | 120.0 | +25.2% |
| Baseline Cruise — 90 km/h *(ref.)* | 0.3552 | 4.77 | 400.0 | 90.0 | 0.0% |
| Baseline Cruise — 70 km/h | 0.2999 | 4.02 | 514.3 | 70.0 | −15.6% |
| **GCMMA Optimal ($v_0 = 90\text{ km/h}$)** | **0.2810** | **3.77** | **525.0** | **62.8** | **−20.9%** |
| **GCMMA Optimal ($v_0 = 50\text{ km/h}$)** | **0.2552** | **3.42** | **659.6** | **50.9** | **−28.2%** |
| Baseline Cruise — 50 km/h *(lower bound)* | 0.2421 | 3.25 | 720.0 | 50.0 | −31.8% |

*All GCMMA runs satisfy all 100 speed, RPM, and available-power constraints with **0.00 maximum violation** (`scripts/generate_figures.py`).*

---

### 2. Smooth Gearbox Surrogate & 2D Engine Efficiency Map

Discrete 5-speed shift thresholds introduce jump discontinuities in engine speed $n_i$ and available power $P_e(n_i)$. Blending gear ratios with smooth `tanh` sigmoids restores differentiability while exposing where each driving strategy operates on the $\eta(\text{RPM}, P_i/P_e)$ thermal-efficiency surface:

![Gearbox Surrogate and 2D Engine Efficiency Map](assets/gear_smoothing_and_efficiency_map.png)

*How to read Panel B:*
- **White dashed curve — Steady cruise ($a = 0$, 50 → 120 km/h):** Reference road-load locus across constant speeds. Its **zig-zags** mark upshifts (3rd → 4th → 5th gear), where each higher gear drops engine RPM while raising the load ratio $P_i / P_e$.
- **Orange circles — Custom GCMMA ($v_0 = 90\text{ km/h}$):** Powered steps remain clustered along the low-load cruise region ($\sim 12\text{–}21\%$ load, $\eta \approx 22\%$).
- **Red-pink diamonds — SciPy Pulse-and-Glide ($v_0 = 50\text{ km/h}$):** High-load acceleration pulses leap straight up into the bright-yellow efficiency island (**69.3% load, $\eta = 35.9\%$**, just below the $37.3\%$ peak), paired with zero-fuel coasting segments between pulses.

---

### 3. How GCMMA Works — Visual Intuition

The animations below (available in full HD inside [`docs/index.html`](docs/index.html)) illustrate the progression from local convex asymptote approximation to Zillober's globally convergent line-search safeguard:

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/media/approximation_asymptote.gif" alt="Moving asymptotes convex approximation" width="100%" /><br/>
      <strong>1. Moving Asymptote Approximation</strong><br/>
      <sub>Adaptive vertical asymptotes <em>L<sub>j</sub></em>, <em>U<sub>j</sub></em> shape the convex local surrogate.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/media/mma_method.gif" alt="Standard MMA iterations" width="100%" /><br/>
      <strong>2. Standard MMA Iterations</strong><br/>
      <sub>Sequential dual subproblems update design variables <em>x</em> and multipliers <em>λ</em>.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/media/mma_skipping_local_minimum.gif" alt="MMA skipping a local minimum" width="100%" /><br/>
      <strong>3. Failure Mode: Overshooting a Minimum</strong><br/>
      <sub>Underestimated local curvature causes pure MMA to skip past a valley.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/media/gcmma_method.gif" alt="GCMMA line search safeguard" width="100%" /><br/>
      <strong>4. GCMMA Line-Search Safeguard</strong><br/>
      <sub>Augmented-Lagrange merit checks prevent overshoot and enforce convergence.</sub>
    </td>
  </tr>
</table>

### 4. Solver Convergence & Feasibility History

![Custom GCMMA Convergence and Constraint Violation History](assets/gcmma_convergence.png)

---

## Mathematical Formulation & Eq. 12 Fix

### Constrained Nonlinear Program

Given fixed distance segments $\Delta s = 500\text{ m}$ ($N = 20$) and decision vector $\mathbf{x} = [a_1, a_2, \dots, a_N]^T$, velocities evolve deterministically via $v_i = \sqrt{v_{i-1}^2 + 2 a_i \Delta s}$, eliminating redundant state variables:

$$
\begin{aligned}
\min_{\mathbf{x}} \quad & f(\mathbf{x}) = \sum_{i=1}^{N} \frac{P_i(v_{\text{avg},i}, a_i)\,\Delta t_i}{H_L\,\eta_i(r_{P,i}, r_{n,i})} \\
\text{subject to} \quad & v_{\min} \le v_i \le v_{\max} \quad (50\text{–}120\text{ km/h}) \\
& n_{\min} \le n_i \le n_{\max} \quad (1000\text{–}6000\text{ rpm}) \\
& P_i(v_{\text{avg},i}, a_i) - P_e(n_i) \le 0 \\
& a_{\min} \le a_i \le a_{\max}
\end{aligned}
$$

### Equation (12) Dimensional-Analysis Correction

In Equation (12) of Ben-Chaim, Shmerling & Kuperman (2013), the inertial resistance term omits the velocity factor $v(t)$, inadvertently summing **Force [N]** with **Power [W]**:

$$
P_i^{\text{(paper)}} = \frac{1}{\eta_T} \left( m_v g f_r \frac{v(t)}{3.6} + \frac{1}{2}\rho_a C_D A_f \left(\frac{v(t)}{3.6}\right)^3 + \underbrace{m_v \gamma_m a(t)}_{\text{Units: N (Force!)}} \right)
$$

Implementing the equations with strict `pint` unit verification in [`analytic_formulation.py`](analytic_formulation.py) caught the mismatch and established the dimensionally consistent SI power equation:

$$
P_i = \frac{1}{\eta_T} \left( m_v g f_r + \frac{1}{2}\rho_a C_D A_f v^2 + m_v \gamma_m a \right)\cdot v \qquad [\text{W}]
$$

---

## Solver Architecture

```mermaid
flowchart LR
    A["Vehicle & Route Setup<br/>Toyota Yaris · 10 km · N = 20"] --> B["Otimizador (GCMMA)<br/>gcmma_simples.py"]
    B --> C["Finite-Diff Sensitivities<br/>fast_simulate (pure NumPy)"]
    C --> D["Dual Subproblem Solver<br/>Artificial Vars + Move Limits"]
    D -->|Update x, λ, L, U| B
    B -->|Converged x*| E["OlengEquationsSmooth<br/>Pint Unit-Verified Telemetry"]
    E --> F["Publication Figures & JSON<br/>scripts/generate_figures.py"]
```

---

## Key Engineering Findings

1. **Aerodynamic drag dominates unconstrained fuel minimization:** Because aerodynamic power scales with $v^3$, minimizing pure fuel mass without a travel-time penalty pushes the optimal trajectory toward the lower speed bound ($50\text{ km/h}$). Adding a weighted travel-time objective (explored in [`experiments/driving_time_optimisation.py`](experiments/driving_time_optimisation.py)) recovers realistic highway cruise trade-offs.
2. **Smooth NLP has structural limits on discrete ICE gearboxes:** Even after replacing step gear shifts with `tanh` transitions, the shift zones remain non-convex ridges. As seen in the convergence plot and $v_0 = 50\text{ km/h}$ trajectory, gradient-based GCMMA oscillates across shift boundaries and can settle in sub-optimal local basins.
3. **Matching solver to problem physics:** Smooth GCMMA shines on continuous engineering problems—such as **single-gear EV longitudinal control**, **dental prosthesis design** (9.33-year optimal service life), and **2D truss topology optimization** (compliance reduced from 1119.8 J to 653.37 J), all solved with the exact same `gcmma_simples.py` engine in the [published report](docs/ONLE_2026_GCMMA_Report.pdf) (`DOI: 10.48528/48c3-x460`, **pp. 79–87**). Co-optimizing discrete ICE gear schedules is better suited to Dynamic Programming or Mixed-Integer Nonlinear Programming (MINLP).

### Historical GCMMA Failure Evidence (Discrete ICE Gearbox)

Before applying smooth `tanh` gear blending and conservative move limits, our original coursework runs tested GCMMA directly on the discrete 5-speed gearbox formulation. The two original convergence logs below capture the exact empirical failure mode—repeated **`1e10` objective penalty spikes** coupled with **`10⁵–10⁷` constraint-violation oscillations**—that proved GCMMA is structurally mismatched to non-continuous ICE gearboxes:

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/historical_gcmma_failure_1.png" alt="Historical GCMMA failure run 1: 1e10 penalty spikes and 1e7 constraint violations" width="100%" /><br/>
      <strong>Historical Run 1 (100 Iterations)</strong><br/>
      <sub>Early <code>1e10</code> objective penalty spikes and <code>10⁷</code> constraint-violation bursts, followed by late-stage re-oscillations across discrete shift boundaries.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/historical_gcmma_failure_2.png" alt="Historical GCMMA failure run 2: persistent 1e10 spikes and 1e5 constraint oscillations" width="100%" /><br/>
      <strong>Historical Run 2 (50 Iterations)</strong><br/>
      <sub>Persistent <code>1e10</code> objective spikes throughout the entire run with sustained <code>10⁴–10⁵</code> constraint-violation oscillations and no feasible stabilization.</sub>
    </td>
  </tr>
</table>

This empirical wall raised a natural follow-up question: *once we lift the coursework's custom-GCMMA and acceleration-limit constraints, what is the true global optimum of this exact Toyota Yaris powertrain model?*

---

## Beyond Course Constraints: Unconstrained SciPy `SLSQP`, Verification & Pareto Analysis

The course deliverable required building a custom GCMMA solver from scratch with conservative acceleration limits ($|a| \le 0.5\text{ m/s}^2$). To probe the true thermodynamic optimum of the exact same Toyota Yaris 10 km analytical model, [`scipy_benchmark.py`](scipy_benchmark.py) lifts that restriction and benchmarks SciPy's `SLSQP` (zero-start, multi-start, comfort-constrained, and multi-objective) alongside `trust-constr`—paired with a strict physics audit on every run.

### SciPy Convergence vs. Custom GCMMA

![SciPy SLSQP and trust-constr Convergence vs Custom GCMMA](assets/scipy_convergence.png)

Comparing iteration histories on the identical smooth powertrain model highlights why second-order SQP methods excel once the gearbox is smoothed:
- **SciPy `SLSQP` ($v_0 = 50\text{ km/h}$ Pulse-and-Glide & $v_0 = 90\text{ km/h}$ Coast-Down):** Converges crisply in **20–21 iterations** to **0.00 constraint violation** (`0.2246 kg` and `0.2219 kg`, respectively).
- **SciPy `trust-constr` ($v_0 = 90\text{ km/h}$):** Requires **301 iterations** to reach feasibility (`0.2317 kg`), taking nearly $30\times$ longer than `SLSQP`.
- **Custom GCMMA ($v_0 = 90\text{ km/h}$):** Stabilizes after **45 iterations** at `0.2810 kg`—feasible, but unable to escape the conservative move-limit basin.

### Pulse-and-Glide Discovery & Fuel–Time Pareto Front

![SciPy Pulse-and-Glide vs Comfort-Constrained and Fuel-Time Pareto Front](assets/scipy_pulse_and_pareto.png)

- **Periodic Pulse-and-Glide ($v_0 = 50\text{ km/h}$):** Multi-start `SLSQP` discovers **5 identical 2 km cycles** ($50.0 \to 109.3 \to 85.4 \to 62.2 \to 50.0\text{ km/h}$) with zero net kinetic-energy change ($\Delta E_k = 0.0\text{ kJ}$). Each 500 m acceleration pulse demands $P_i = 26.47\text{ kW}$ (69.3% load, $\eta = 35.9\%$), followed by zero-fuel coasting ($a = -0.359,\,-0.264\text{ m/s}^2$). Remarkably, this **strictly dominates steady 50 km/h cruise** in both objectives: **−7.2% fuel** (`0.2246 kg` vs. `0.2421 kg`) and **−32.2% travel time** (`487.9 s` vs. `720.0 s`).
- **Fuel vs. Travel-Time Pareto Front ($v_0 = 90\text{ km/h}$):** Sweeping $w_{\text{fuel}} \in [0, 1]$ yields 8 non-dominated feasible solutions spanning from the eco anchor (`0.2079 kg` / `2.79 L/100 km` in `516.2 s`) to the minimum-time anchor (`0.4555 kg` / `6.11 L/100 km` in `302.1 s`). At $w_{\text{fuel}} = 0.70$, the trajectory uses `0.2387 kg` (`3.20 L/100 km`) in `408.9 s`—cutting fuel by **32.8%** relative to steady 90 km/h cruise (`0.3552 kg`, `400.0 s`) for only **+8.9 s** (+2.2%) of travel time.

### Anti-Cheat Physical Sanity & Telemetry Verification

Whenever an optimizer beats a steady lower-bound baseline, the first question is whether it exploited a numerical loophole (fake zero-fuel steps, violated power limits, or drained initial kinetic energy). The 3×2 telemetry audit below verifies every vehicle state over elapsed time $t$:

![SciPy Physical Sanity and Car Conditions Verification Dashboard](assets/scipy_verification_dashboard.png)

Every run in `scipy_benchmark.py` passes `audit_simulation()` with **100% physical fidelity**:
- **Exact Energy Conservation:** Maximum residual $|\sum_{P_i>0} P_i \cdot 1000\,\Delta t - \sum m_f H_L \eta|$ is **$9.31 \times 10^{-10}\text{ J}$** across all scenarios (well below the $10^{-6}\text{ J}$ threshold).
- **Zero Fake Zero-Fuel Glitches:** `positive_power_zero_fuel_steps = 0` on every run—zero fuel occurs strictly during legitimate Deceleration Fuel Cut-Off (DFCO) coast segments where $P_i \le 0$ and $a < 0$ (10/20 steps in Pulse-and-Glide).
- **Zero Stolen Kinetic Energy on Periodic Run:** `scipy_pulse_glide_50` starts and finishes at exactly $v_0 = v_{\text{end}} = 50.0\text{ km/h}$ ($\Delta E_k = -1.18 \times 10^{-10}\text{ kJ}$), whereas $v_0 = 90\text{ km/h}$ runs legitimately harvest $\Delta E_k = -234.5\text{ kJ}$ of initial kinetic energy while decelerating to $50\text{ km/h}$.
- **Strict Feasibility:** Speed ($50\text{–}120\text{ km/h}$), RPM ($1000\text{–}6000\text{ rpm}$), available engine power ($P_i \le P_e$), and acceleration/jerk limits hold with $\le 5.6 \times 10^{-13}$ maximum violation.

### GCMMA vs. SciPy Solver Showdown

All benchmarks use the identical 10 km Toyota Yaris model ($N = 20$, $\Delta s = 500\text{ m}$):

| Scenario & Solver | Fuel (kg) | Consumption (L/100 km) | Travel Time (s) | Avg Speed (km/h) | $\Delta E_k$ (kJ) | Max Viol. | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Steady Cruise — 90 km/h *(ref.)* | 0.3552 | 4.77 | 400.0 | 90.0 | 0.0 | 0.00 | — |
| Baseline Steady Cruise — 50 km/h *(lower bound)* | 0.2421 | 3.25 | 720.0 | 50.0 | 0.0 | 0.00 | — |
| **Custom GCMMA** ($v_0 = 90$, $\lvert a \rvert \le 0.5$) | 0.2810 | 3.77 | 525.0 | 68.6 | −175.0 | 0.00 | 3.861 |
| **Custom GCMMA** ($v_0 = 50$, $\lvert a \rvert \le 0.5$) | 0.2552 | 3.42 | 659.6 | 54.6 | +3.7 | 0.00 | 3.968 |
| **SciPy `trust-constr`** ($v_0 = 90$, zero-start) | 0.2317 | 3.11 | 583.4 | 61.7 | −229.0 | 0.00 | 0.894 |
| **SciPy `SLSQP` Comfort** ($v_0 = 50$, $\lvert a \rvert \le 0.30, \lvert \Delta a \rvert \le 0.25$) | 0.2421 | 3.25 | 720.0 | 50.0 | 0.0 | 0.00 | 0.002 |
| **SciPy `SLSQP` Comfort** ($v_0 = 90$, $\lvert a \rvert \le 0.30, \lvert \Delta a \rvert \le 0.25$) | 0.2219 | 2.98 | 701.8 | 51.3 | −234.5 | 0.00 | 0.037 |
| **SciPy `SLSQP` Coast-Down** ($v_0 = 90$, zero-start, $\lvert a \rvert \le 2.0$) | 0.2219 | 2.98 | 701.8 | 51.3 | −234.5 | 0.00 | 0.032 |
| **SciPy `SLSQP` Pulse-and-Glide** ($v_0 = 50$, multi-start) | **0.2246** | **3.01** | **487.9** | **73.8** | **0.0** | $5.6 \times 10^{-13}$ | **0.030** |
| **SciPy `SLSQP` Multi-Start** ($v_0 = 90$, $\lvert a \rvert \le 2.0$) | **0.2079** | **2.79** | **516.2** | **69.7** | **−234.5** | $3.8 \times 10^{-13}$ | **0.092** |

### Thermodynamic & Real-World Conclusions

1. **Why zero-start gradient solvers stay trapped at 50 km/h ($\eta \approx 22\%$):** At steady 50 km/h, the engine runs at only ~9% load and ~22% thermal efficiency. Because small local acceleration perturbations increase aerodynamic drag ($P_{\text{aero}} \propto v^3$) faster than they raise efficiency, zero-initialized gradient methods settle in the steady-cruise local minimum.
2. **How multi-start `SLSQP` unlocks the 36% efficiency island:** Seeding periodic pulse/sawtooth guesses lets `SLSQP` cross the non-convex barrier into the 5×2 km Pulse-and-Glide basin—operating the engine at 69.3% load ($\eta = 35.9\%$) during short bursts and cutting fuel completely during DFCO glides, saving both fuel (−7.2%) and time (−32.2%) over steady 50 km/h.
3. **What happens under realistic comfort limits:** Enforcing smooth passenger comfort ($|a| \le 0.30\text{ m/s}^2$, $|\Delta a| \le 0.25\text{ m/s}^2$) caps engine load below 26%, preventing the ICE from reaching the 36% island. Consequently, `comfort_50` stays at steady 50 km/h (`0.2421 kg`), while `comfort_90` achieves a smooth, practical coast-down to `0.2219 kg` (`2.98 L/100 km`, −37.5% vs. 90 km/h cruise, with $\max |a| = 0.281\text{ m/s}^2$ and $\max |\Delta a| = 0.151\text{ m/s}^2$).
4. **Honest real-world caveats:** Oscillating between 50 and 109.3 km/h every 2 km is impractical in traffic and uncomfortable for passengers. Furthermore, the analytical model idealizes DFCO/neutral gliding as zero fuel without accounting for clutch disengagement, engine-braking pumping losses, or accessory loads.
5. **Direct bridge to Hybrid e-CVT powertrains:** Pulse-and-Glide reveals *why* series-parallel hybrids (such as Toyota's Hybrid Synergy Drive with an e-CVT) achieve dramatic real-world efficiency gains: instead of oscillating vehicle speed to move the ICE into its ~36% island, the hybrid decouples engine speed and load from the wheels using an electric buffer—cycling the engine near peak thermal efficiency while holding smooth, constant road speed.

---

## Repository Structure

```text
Oleng_trabalho/
├── main.py                              # Main GCMMA fuel optimization runner (Toyota Yaris)
├── gcmma_simples.py                     # Custom from-scratch GCMMA optimizer (Svanberg / Zillober)
├── analytic_formulation.py              # Pint unit-verified analytical powertrain physics
├── scipy_benchmark.py                   # Unconstrained SciPy (SLSQP / trust-constr), Pareto & physics audit
├── requirements.txt                     # Python dependencies
├── scripts/
│   └── generate_figures.py              # Reproducible figure & telemetry JSON/JS generator
├── assets/
│   ├── hero_banner.svg                  # README vector hero banner
│   ├── vehicle_dynamics_dashboard.png   # 2×2 telemetry & baseline comparison dashboard
│   ├── gear_smoothing_and_efficiency_map.png
│   ├── gcmma_convergence.png            # Objective & constraint-violation convergence
│   ├── historical_gcmma_failure_1.png   # Original discrete-gear GCMMA failure log (100 iters)
│   ├── historical_gcmma_failure_2.png   # Original discrete-gear GCMMA failure log (50 iters)
│   ├── scipy_convergence.png            # SciPy SLSQP / trust-constr vs GCMMA convergence
│   ├── scipy_pulse_and_pareto.png       # Pulse-and-Glide vs Comfort & Fuel–Time Pareto front
│   ├── scipy_verification_dashboard.png # 3×2 physical sanity & anti-cheat verification dashboard
│   └── media/*.gif                      # Lightweight inline animations for README
├── docs/                                # GitHub Pages root (serve directly from /docs)
│   ├── index.html                       # Self-contained interactive portfolio showcase
│   ├── ONLE_2026_GCMMA_Report.pdf       # Full published report (DOI: 10.48528/48c3-x460, pp. 79–87)
│   ├── data/simulation_results.{json,js}# Verified telemetry exported by generate_figures.py
│   └── media/*.mp4                      # Web-optimized H.264 optimization animations
└── experiments/                         # Earlier SciPy (SLSQP / trust-constr) & multi-objective trials
    ├── driving_optimisation.py
    ├── driving_time_optimisation.py
    └── gsp_main.py
```

---

## Quick Start

```bash
# 1. Clone and install dependencies
git clone https://github.com/gabriel-t-ribeiro/Oleng_trabalho.git
cd Oleng_trabalho
pip install -r requirements.txt

# 2. Run the main Toyota Yaris GCMMA optimization
python main.py

# 3. Run the unconstrained SciPy (SLSQP / trust-constr), Pareto & physics audit benchmark
python scipy_benchmark.py

# 4. Regenerate all publication-grade figures and interactive showcase data
python scripts/generate_figures.py

# 5. (Optional) Run earlier SciPy / travel-time experiments from the repo root
PYTHONPATH=. python experiments/driving_time_optimisation.py
```

To host the interactive showcase on **GitHub Pages**: go to **Settings → Pages → Build and deployment**, choose **Deploy from a branch**, select `main` and folder `/docs`, and click **Save**. Your live site will publish to `https://gabriel-t-ribeiro.github.io/Oleng_trabalho/`.

---

## References & Publication

1. **Baldaia, D., & Ribeiro, G. (2026).** *Problem Optimisation using the GCMMA method: Optimisation of a vehicle's fuel consumption and maximisation of dental prosthesis lifespan.* Nonlinear Optimization in Engineering (MEM 2026), University of Aveiro, **pp. 79–87**. DOI: [`10.48528/48c3-x460`](https://doi.org/10.48528/48c3-x460) (pp. 79–87) · [Local PDF](docs/ONLE_2026_GCMMA_Report.pdf)
2. **Ben-Chaim, M., Shmerling, E., & Kuperman, A. (2013).** *Analytic Modeling of Vehicle Fuel Consumption.* Energies, 6(1), 117–127. DOI: [`10.3390/en6010117`](https://doi.org/10.3390/en6010117)
3. **Svanberg, K. (1987).** *The method of moving asymptotes—a new method for structural optimization.* Int. J. Numer. Meth. Engng., 24(2), 359–373. DOI: [`10.1002/nme.1620240207`](https://doi.org/10.1002/nme.1620240207)
4. **Zillober, C. (1993).** *A globally convergent version of the method of moving asymptotes.* Structural Optimization, 6(3), 166–174. DOI: [`10.1007/BF01743509`](https://doi.org/10.1007/BF01743509)
