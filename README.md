<div align="center">

![Vehicle Fuel Consumption Optimization with Custom GCMMA](assets/hero_banner.svg)

[![Interactive Showcase](https://img.shields.io/badge/Live_Demo-Interactive_Showcase-0B57D0?style=for-the-badge&logo=googlechrome&logoColor=white)](https://gabriel-t-ribeiro.github.io/Oleng_trabalho/)
[![Published Report](https://img.shields.io/badge/DOI-10.48528%2F48c3--x460-059669?style=for-the-badge&logo=doi&logoColor=white)](https://doi.org/10.48528/48c3-x460)
[![Full Paper PDF](https://img.shields.io/badge/Report-Download_PDF-DC2626?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](docs/ONLE_2026_GCMMA_Report.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](#quick-start)

</div>

---

## Overview

This repository presents an end-to-end **Nonlinear Engineering Optimization** study minimizing the fuel consumption of a **5-speed Toyota Yaris** over a discretized **10 km** route ($\Delta s = 500\text{ m}$, $N = 20$ acceleration controls, $100$ nonlinear constraints). Rather than relying on black-box solvers, the optimization loop is driven by a **from-scratch GCMMA (Globally Convergent Method of Moving Asymptotes)** implementation (`gcmma_simples.py`) paired with a unit-verified analytical powertrain model (`analytic_formulation.py`).

> **Explore interactively:** Open the **[Live Interactive Showcase](https://gabriel-t-ribeiro.github.io/Oleng_trabalho/)** (or open [`docs/index.html`](docs/index.html) locally in any browser) to test real-time powertrain efficiency maps, `tanh` gear smoothing, an interactive SCP/GCMMA line-search sandbox, and full-resolution animations.

### Engineering Highlights

- **From-Scratch GCMMA Engine:** Implements Svanberg (1987) / Zillober (1993) adaptive moving asymptotes, convex separable dual subproblems, and artificial-variable constraint relaxation—modular enough to solve three distinct engineering problems in the [published report](docs/ONLE_2026_GCMMA_Report.pdf) (vehicle fuel consumption, dental prosthesis lifespan, and 2D truss topology optimization).
- **Dimensional-Analysis Bug Fix in the Literature:** Identified and corrected a missing velocity multiplier in Equation (12) of Ben-Chaim, Shmerling & Kuperman (*Energies*, 2013), where the inertial term summed Force ($\text{N}$) directly with Power ($\text{W}$), verified via `pint` physical-unit enforcement.
- **Differentiable Gearbox Surrogate:** Replaced discrete 5-speed step ratios with smooth hyperbolic-tangent (`tanh`) blending functions so finite-difference gradients remain continuous across shift thresholds.
- **Honest Solver Diagnostics:** Quantifies why smooth gradient-based NLP still struggles on piecewise non-convex ICE gearboxes—and when smooth GCMMA is vs. isn't the right engineering tool.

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

Discrete 5-speed shift thresholds introduce jump discontinuities in engine speed $n_i$ and available power $P_e(n_i)$. Blending gear ratios with smooth `tanh` sigmoids restores differentiability while exposing the engine's actual operating trajectory across the $\eta(\text{RPM}, P_i/P_e)$ thermal-efficiency surface:

![Gearbox Surrogate and 2D Engine Efficiency Map](assets/gear_smoothing_and_efficiency_map.png)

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

## Mathematical Formulation & Literature Bug Fix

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
3. **Matching solver to problem physics:** Smooth GCMMA shines on continuous engineering problems—such as **single-gear EV longitudinal control**, **dental prosthesis design** (9.33-year optimal service life), and **2D truss topology optimization** (compliance reduced from 1119.8 J to 653.37 J), all solved with the exact same `gcmma_simples.py` engine in the [published report](docs/ONLE_2026_GCMMA_Report.pdf). Co-optimizing discrete ICE gear schedules is better suited to Dynamic Programming or Mixed-Integer Nonlinear Programming (MINLP).

---

## Repository Structure

```text
Oleng_trabalho/
├── main.py                              # Main GCMMA fuel optimization runner (Toyota Yaris)
├── gcmma_simples.py                     # Custom from-scratch GCMMA optimizer (Svanberg / Zillober)
├── analytic_formulation.py              # Pint unit-verified analytical powertrain physics
├── requirements.txt                     # Python dependencies
├── scripts/
│   └── generate_figures.py              # Reproducible figure & telemetry JSON/JS generator
├── assets/
│   ├── hero_banner.svg                  # README vector hero banner
│   ├── vehicle_dynamics_dashboard.png   # 2×2 telemetry & baseline comparison dashboard
│   ├── gear_smoothing_and_efficiency_map.png
│   ├── gcmma_convergence.png            # Objective & constraint-violation convergence
│   └── media/*.gif                      # Lightweight inline animations for README
├── docs/                                # GitHub Pages root (serve directly from /docs)
│   ├── index.html                       # Self-contained interactive portfolio showcase
│   ├── ONLE_2026_GCMMA_Report.pdf       # Full published report (DOI: 10.48528/48c3-x460)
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

# 3. Regenerate all publication-grade figures and interactive showcase data
python scripts/generate_figures.py
```

To host the interactive showcase on **GitHub Pages**: go to **Settings → Pages → Build and deployment**, choose **Deploy from a branch**, select `main` and folder `/docs`, and click **Save**. Your live site will publish to `https://gabriel-t-ribeiro.github.io/Oleng_trabalho/`.

---

## References & Publication

1. **Baldaia, D., & Ribeiro, G. (2026).** *Problem Optimisation using the GCMMA method: Optimisation of a vehicle's fuel consumption and maximisation of dental prosthesis lifespan.* Nonlinear Optimization in Engineering (MEM 2026), University of Aveiro. DOI: [`10.48528/48c3-x460`](https://doi.org/10.48528/48c3-x460) · [Local PDF](docs/ONLE_2026_GCMMA_Report.pdf)
2. **Ben-Chaim, M., Shmerling, E., & Kuperman, A. (2013).** *Analytic Modeling of Vehicle Fuel Consumption.* Energies, 6(1), 117–127. DOI: [`10.3390/en6010117`](https://doi.org/10.3390/en6010117)
3. **Svanberg, K. (1987).** *The method of moving asymptotes—a new method for structural optimization.* Int. J. Numer. Meth. Engng., 24(2), 359–373. DOI: [`10.1002/nme.1620240207`](https://doi.org/10.1002/nme.1620240207)
4. **Zillober, C. (1993).** *A globally convergent version of the method of moving asymptotes.* Structural Optimization, 6(3), 166–174. DOI: [`10.1007/BF01743509`](https://doi.org/10.1007/BF01743509)
