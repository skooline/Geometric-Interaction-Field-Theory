# Geometric Interaction Field Theory (GIFT)

## Interactive Manifold Laboratory

**Research software by Chewin Pinmook**

![assets/diagram.png](https://raw.githubusercontent.com/skooline/Geometric-Interaction-Field-Theory/refs/heads/main/GIFT_Manifold.png)

A Python-based numerical laboratory for exploring the coupled evolution of interaction geometry, information, reinforcement, and stochastic behavioral trajectories under the Geometric Interaction Field Theory (GIFT) framework.

The application implements a two-dimensional specialization of the metric evolution equation in GIFT Paper V, with a Gibbs covariance-contrast reinforcement source inspired by Paper II. It provides interactive animation, adjustable utility functions, and real-time visualization of the full metric tensor.

> **Research status:** This is an illustrative numerical model, not empirical validation of human behavior, a geodesic solver, or a proof of nonlinear well-posedness.

## Features

- Animated 3D metric-volume diagnostic surface and two-dimensional curvature map.
- Real-time stochastic trajectories driven by a separate Gibbs/Softmax decision policy.
- Full symmetric metric tensor evolution, including off-diagonal components.
- Eleven live controls for utility, reinforcement, information and simulation parameters.
- Interactive belief reports that reweight the information measure.
- Metric histories, Gaussian curvature, determinant, tensor norms, action probabilities and positive-definiteness diagnostics.
- Reproducible seeded simulations, built-in numerical tests and headless PNG export.

## Quick start

### Requirements

- Python 3.10 or newer
- NumPy and Matplotlib
- A graphical Matplotlib backend (for interactive animation)

### Installation

Clone the repository and enter its directory:

~~~bash
git clone https://github.com/skooline/Geometric-Interaction-Field-Theory.git
cd Geometric-Interaction-Field-Theory
~~~

Create an optional virtual environment (recommended):

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy matplotlib
~~~

On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` to activate the environment and `python` instead of `python3` where appropriate.

### Launch the laboratory

~~~bash
python3 GIFT_Interactive_Manifold.py
~~~

For a slower computer, reduce the spatial resolution:

~~~bash
python3 GIFT_Interactive_Manifold.py --grid 24
~~~

Run numerical checks or generate a static preview without a GUI:

~~~bash
python3 GIFT_Interactive_Manifold.py --self-test
python3 GIFT_Interactive_Manifold.py --snapshot preview.png
~~~

| Command-line option | Default | Description |
|---|---:|---|
| `--grid N` | 40 | Periodic grid size per spatial axis; accepted range 24–80 |
| `--seed N` | 8 | Random seed for stochastic action selection |
| `--self-test` | Off | Run built-in numerical checks and exit |
| `--snapshot FILE` | Off | Evolve to model time 3 under default parameters and render a PNG, subject to solver safety limits |

## Mathematical framework

### 1. Interaction manifold and metric tensor

The computational domain is a periodic two-torus with coordinates $x=I_P$ and $z=I_S$, represented in the interval $[-\pi,\pi)$ on each axis. This choice is a numerical modeling assumption, not a claim that human interaction variables are periodic.

$$
g(x,z,t)=
\begin{pmatrix}
g_{PP} & g_{PS}\\
g_{PS} & g_{SS}
\end{pmatrix},
\qquad g(x,z,0)=\mathbf{I}_2.
$$

The solver evolves all three independent metric components. The local squared length of a tangent vector $v$ is $v^{\mathsf T}gv$.

### 2. GIFT metric evolution equation

The implemented specialization sets the transport vector field $V=0$:

$$
\boxed{
\partial_t g_{\mu\nu}
=-2D_*R_{\mu\nu}
+2D_*(1-\eta)Q_{\mu\nu}
+\kappa\mathcal{T}^{(R)}_{\mu\nu}
}
$$

Equivalently, writing $R^{\mathrm{eff}}_ {\mu\nu} = R_{\mu\nu} - (1-\eta)Q_{\mu\nu}$,

$$
\partial_t g_{\mu\nu}
=-2D_*R^{\mathrm{eff}}_{\mu\nu}
+\kappa\mathcal{T}^{(R)}_{\mu\nu}.
$$

In two dimensions the Ricci tensor satisfies $R_{\mu\nu}=Kg_{\mu\nu}$, where $K$ is Gaussian curvature. The effective tensor above is a model-defined combination, not necessarily the Ricci tensor of another metric.

### 3. Information tensor

With normalized belief measure $dm=e^{-f}d\mu_g$, and $m_{\mathrm{coord}}$ denoting its coordinate density,

$$
f=\log\sqrt{\det g}-\log m_{\mathrm{coord}},
\qquad
Q=df\otimes df+
\left(\Delta_g f-|\nabla_g f|_g^2\right)g.
$$

The initial density is proportional to $\exp(0.3(\cos x+\cos z))$. The measure is held fixed between reports. Pressing **Apply belief report** updates it at the current state $(x_t,z_t)$:

$$
m_{\mathrm{new}}\propto
m_{\mathrm{old}}\exp\left\{\omega[
\cos(x-x_t)+\cos(z-z_t)]\right\}.
$$

The density is renormalized; the metric remains continuous at the report event. This is an illustrative reweighting rule, not a fitted model of information credibility.

### 4. Utility and Gibbs reinforcement tensor

For the four actions $a=(i,j)\in\{0,1\}^2$, the baseline and reinforced utility functions are

$$
u_0(x,z;a)=U_P i\sin x+U_S j\sin z,
$$

$$
u_R(x,z;a)=u_0(x,z;a)+[d+c\cos(x-z)]ij.
$$

The source uses Gibbs distributions with common inverse temperature $\beta$:

$$
p_s(a)=\frac{\exp(\beta u_s(a))}
{\sum_b\exp(\beta u_s(b))},
\quad s\in\{0,R\}.
$$

For the identity interaction map, the reinforcement source is

$$
\mathcal{T}^{(R)}
=\operatorname{Cov}_{p_R}(du_R)
-\operatorname{Cov}_{p_0}(du_0).
$$

The covariance contrast is symmetric but need not be positive semidefinite. The periodic utility is an adaptation of the Paper II four-action construction; its curvature properties must be evaluated separately.

### 5. Stochastic trajectory

A metric evolution equation does not determine a unique behavioral trajectory by itself. The program introduces a separate local observation policy. At intervals of 0.1 model-time units, it samples an action with

$$
\Pr(a\mid x,z,g)\propto
\exp\left\{\beta\left[u_R(x,z;a)
-\alpha\,\delta_a^{\mathsf T}g(x,z,t)\delta_a\right]\right\},
$$

$$
\delta_a=\frac{0.22}{\sqrt{2}}(2i-1,2j-1).
$$

The state advances by $\delta_a$, with periodic wrapping. The quadratic metric penalty locally approximates squared geodesic distance; the sampled trajectory is **not** necessarily a geodesic. Source probabilities do not include this additional distance penalty. The two channels are deliberately distinct.

## Live parameters

All default values and allowed slider ranges below correspond to `Params` and the UI settings in the Python source.

| UI label | Symbol / Python field | Default | Range | Interpretation |
|---|---|---:|---:|---|
| beta (choice) | $\beta$ / `beta` | 1.4 | 0.1–5 | Inverse temperature; larger values favor higher logits |
| U: input | $U_P$ / `u_p` | 1.3 | 0–3 | Utility amplitude for the first coordinate |
| U: response | $U_S$ / `u_s` | 1.0 | 0–3 | Utility amplitude for the second coordinate |
| joint reward | $d$ / `reward` | 0.9 | −3–3 | Joint-action utility offset |
| reward spatial | $c$ / `reward_wave` | 0.15 | −1.5–1.5 | Spatial modulation of joint reinforcement |
| D* | $D_*$ / `nu` | 0.05 | 0–0.4 | Scales Ricci and information terms |
| eta | $\eta$ / `eta` | 0.65 | 0–1.45 | Controls the information coefficient $1-\eta$ |
| kappa | $\kappa$ / `kappa` | 0.15 | −1.5–1.5 | Signed reinforcement-source coupling |
| distance cost | $\alpha$ / `alpha` | 4.0 | 0–40 | Local metric penalty in the decision policy |
| report weight | $\omega$ / `report` | 0.45 | 0–1.5 | Strength of the next belief report |
| speed | `speed` | 1.0 | 0.25–2 | Model-time advance per animation frame |

To change persistent defaults, edit the `Params` dataclass in the script, keeping values inside the supported ranges.

### Buttons

- **Pause / Resume:** Stop or resume integration while retaining the current field.
- **Reset field:** Restore the identity metric, initial belief density, initial state, model clock and random seed. Current slider values are retained.
- **Apply belief report:** Reweight the belief measure around the current state; subsequent integration evolves the geometry.

## Reading the visualization

| Panel | What it shows |
|---|---|
| 3D geometry | Surface height is $\log\sqrt{\det g}$; surface color encodes computed Gaussian curvature $K$ |
| Gaussian curvature | Signed curvature map and stochastic state trajectory; line gaps denote periodic boundary wrapping |
| Metric tensor field | Heatmaps of $g_{PP},g_{PS},g_{SS}$, using a common color scale within each frame |
| Metric history | Components sampled along the state trajectory at their recorded times |
| Numerical diagnostics | Local metric matrix, determinant, curvature, intrinsic norms of information and reinforcement tensors, global minimum eigenvalue, and action probabilities |

The 3D view is a **volume-distortion diagnostic, not an isometric embedding**. The historical path is redrawn on the current surface, whereas the time-series panel records actual sampled historical values. Plot color scales adapt to the data; compare numerical values and colorbars across experiments.

The running model time is dimensionless and should not be interpreted as seconds of human behavior.

## Reproducible experiments

For each comparison, pause, configure the sliders, reset the field and let the simulation evolve. Use the same seed and compare at the same model time. Keep unspecified parameters at their default values.

| Experiment | Settings | Expected observation |
|---|---|---|
| Flat-metric control | $\eta=1,\ \kappa=0$ | The initially flat metric remains flat; trajectories may still move stochastically |
| Reinforcement alone | $\eta=1,\ \kappa=0.15,\ d=0.9,\ c=0.15$ | Observe whether the covariance source generates curvature |
| Information alone | $\eta=0.3,\ \kappa=0,\ \omega=0.8$; apply a report | Compare metric evolution with and without the report at a matched time |
| Joint sources | $\eta=0.65,\ \kappa=0.15$ | Both information and reinforcement affect the field |
| Zero covariance contrast | $d=c=0$ | Reinforcement source vanishes because $u_R=u_0$ |
| Geometry memory | Generate a nonflat metric with $\eta=1,\ \kappa=0.15$; then set $\kappa=0$ without resetting | Study whether geometry persists or relaxes under Ricci flow and affects the policy |
| Metric-sensitive choice | Set $\eta=1,\ \kappa=0.15$; compare $\alpha=0$ with $\alpha=20$ | Examine how metric-dependent costs alter choice probabilities when directional costs differ |

These experiments demonstrate properties of the specified numerical system. They do not establish causal explanations of actual rumor adoption, learning, bias or social behavior.

## Numerical method and verification

The solver uses centered periodic finite differences, analytic utility gradients, Christoffel-symbol curvature calculations and adaptive explicit Euler time stepping. Metric interpolation is bilinear. Candidate steps are rejected when eigenvalues approach configured safety limits; the solver pauses instead of clipping eigenvalues.

The built-in self-test checks:

- Flat metric with uniform belief density.
- A periodic analytical information-tensor example.
- Second-order numerical curvature convergence on a known conformal metric.
- Vanishing covariance contrast when both reinforcement amplitudes are zero.
- Belief normalization and metric continuity at a report.
- Positive-definite metric evolution and nontrivial curvature over a short default simulation.

Run:

~~~bash
python3 GIFT_Interactive_Manifold.py --self-test
~~~

### Troubleshooting

| Symptom | Suggested action |
|---|---|
| `ModuleNotFoundError` | Install NumPy and Matplotlib in the Python environment used to run the program |
| No interactive window | Run locally in a graphical session with a supported Matplotlib GUI backend |
| Slow animation | Reduce grid size to 24 and lower the speed slider |
| Metric safety limit / step budget reached | Reduce forcing or report strength, and reset the field; a stalled solver is not evidence of a physical singularity |
| Need a reproducible screenshot | Run with `--snapshot preview.png` and record the seed and grid size |

## Scope and limitations

- The model is a two-dimensional periodic, zero-transport specialization of the GIFT equation, not its most general formulation.
- The explicit solver has heuristic time-step safeguards, not a proven nonlinear stability guarantee. The upper bound $\eta=1.45$ stays below the flat-torus linear high-frequency obstruction at $\eta=1.5$ discussed in Paper V; this does not guarantee stability.
- The trajectory policy and belief-report update are additional modeling assumptions. A metric field alone does not identify a behavioral law.
- The simulation does not fit empirical data, infer utility from observations, or validate predictive accuracy against competing behavioral models.
- Headless rendering and numerical checks have been performed; live GUI performance depends on the user's system and backend.

## Research directions

Potential next steps include grid/time-step sensitivity analysis, empirical calibration of utility and report parameters, held-out prediction using observed interaction trajectories, comparisons with static-metric and reinforcement-learning baselines, and investigation of coordinate-invariant diagnostics.

## Attribution and citation

**Chewin Pinmook** — Geometric Interaction Field Theory (GIFT).

The mathematical background is the author's GIFT Paper II (Gibbs/Softmax reinforcement geometry) and Paper V (information tensor and effective curvature). Cite the relevant manuscript and the software repository when using this implementation in research. Record the Git commit, grid size, random seed, model-time endpoint, parameter settings and report events for reproducibility.

Repository: https://github.com/skooline/Geometric-Interaction-Field-Theory
