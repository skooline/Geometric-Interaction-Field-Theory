# GIFT Interactive Manifold Laboratory — Revised

A separate revision of [GIFT_Interactive_Manifold.py](GIFT_Interactive_Manifold.py), based on Chewin Pinmook's five GIFT manuscripts. The original program and README remain unchanged. The revision is a computational laboratory, not a validated psychological model, a geodesic solver, or a nonlinear PDE well-posedness result.

## Install and run

Python 3.10+; NumPy and Matplotlib (3.5+). No SciPy is needed.

```bash
python3 -m pip install numpy "matplotlib>=3.5"
python3 GIFT_Interactive_Manifold_Revised.py
```

For slower machines, use `--grid 24`. For a non-trigonometric utility profile, use `--utility bump` or choose **bump** in the live controls.

```bash
python3 GIFT_Interactive_Manifold_Revised.py --self-test
python3 GIFT_Interactive_Manifold_Revised.py --grid 32 --utility bump --snapshot preview.png --duration 1.2 --report-time 0.5
python3 GIFT_Interactive_Manifold_Revised.py --grid 40 --csv experiment.csv --duration 3 --report-time 1
```

CSV includes the field trajectory, local metric and curvature, global maximum absolute curvature, entropy and spatial Fisher information, numerical diagnostics, last belief-event rate contrast, linear comparator, current policy probabilities, all parameters, seed and resolution. A report at time t produces two rows at the same t (before/after, different report counts). The CSV and snapshot are created locally, not automatically committed.

| CLI option | Default | Purpose |
| --- | --- | --- |
| `--grid` | 40 | 24–80 points per periodic axis |
| `--seed` | 8 | Reproducible Gibbs sampling |
| `--utility` | wave | `wave` or `bump` |
| `--eta` | 0.65 | Weight ratio, restricted to [0, 1.5) |
| `--nu` | 0.05 | D*, nonnegative |
| `--kappa` | 0.15 | Reinforcement coupling |
| `--reward` | 0.9 | Joint-action reward (spatial reward is a separate GUI slider) |
| `--gamma-gain` | 0.35 | Optional periodic Gamma guidance; 0 disables it |
| `--vx`, `--vz` | 0, 0 | Prescribed constant transport vector field |
| `--max-dt` | 0.012 | Maximum explicit time step |
| `--duration` | 3 | Headless model time |
| `--report-time` | none | Exact headless belief event time |
| `--self-test` | off | Run analytic and numerical checks |

## What is simulated?

### Paper I: independent linear-system comparator

The phase plane, spectral radius, strict Jury region and Lyapunov ellipse concern the Euclidean recurrence

$$x_{n+1}=\Gamma x_n,\qquad \Gamma=\begin{pmatrix}r_1&c_{AB}\\ c_{BA}&r_2\end{pmatrix}.$$

When Schur stable and numerically well-conditioned, the code solves $\Gamma^\top P\Gamma-P=-I$ and verifies its residual. The comparator has no noise or saturation; it stops if its magnitude exceeds the display safety bound, explicitly indicating this rather than changing the recurrence. The Jury result describes the instantaneous frozen matrix; it does not establish stability when sliders vary in time. The Lyapunov ellipse belongs to this separate reference system, not to the evolving interaction metric.

### Paper II: choice and reinforcement

The four binary action labels have smooth periodic utilities, with either a harmonic profile or a smooth compactly supported periodic bump. The latter uses

$$B(s)=s\exp\left(1-\frac{1}{1-(s/r)^2}\right),\quad |s|<r,\quad B(s)=0\ \text{otherwise},\quad r=2.6<\pi,$$

where s is wrapped into the torus chart. Both profiles return analytical utility differentials. The common-scale Gibbs covariance contrast, with identity pullback, is

$$T=\operatorname{Cov}_{p_R}(dU_R)-\operatorname{Cov}_{p_0}(dU_0).$$

No Fisher metric positivity is asserted for this signed difference. A common identity pullback and prescribed utility family are modeling choices. The evolving metric does not directly re-estimate source utility.

### Papers III and V: full metric field

The solver evolves all three independent entries of a symmetric metric on the square two-torus:

$$\partial_tg=\mathcal L_Vg -2D_*\operatorname{Ric}(g)+2D_*(1-\eta)Q+\kappa T,$$

$$Q=df\otimes df+(\Delta_g f-|df|_g^2)g,\qquad f=\log(\sqrt{\det g}/m_{\mathrm{coord}}).$$

Ricci is computed from finite differences of the full metric and uses the two-dimensional identity Ric=Kg. Spatial derivatives are centered; prescribed constant V uses first-order upwind transport with the sign matching the displayed equation. V is not inferred from Gamma. Time stepping uses explicit Heun with an embedded Euler discrepancy estimate, a conservative step bound, exact action-clock alignment and positive-definite predictor/corrector rejection. No eigenvalue clipping is performed. Safety limits may stop the solver; they are not an existence theorem. The operational restriction eta<1.5 follows caution from the flat two-torus linearization, not a guarantee of nonlinear stability.

### Paper V: belief reports

Click **Apply belief report** to multiply the coordinate density by exp(phi), normalize the measure, and hold it fixed until the next event. The chosen smooth periodic evidence potential is phi=omega[cos(x-x0)+cos(z-z0)]. The metric and trajectory state remain continuous at the event. The measured rate jump is lambda(Q_after-Q_before), with lambda=2D*(1-eta). The program reports its maximum coordinate Frobenius norm and approximates the maximum curvature-rate jump by a centered directional derivative of the discrete Gaussian curvature; it does **not** substitute the special flat Gaussian example unconditionally. At eta=1 the channel cancels.

### Paper IV: entropy and diagnostics

Using the coordinate probability mass and geometric density, the code computes H=E_m[f] and I=E_m[|df|²_g]. Between reports the generalized entropy balance is

$$\dot H=E_m[\operatorname{div}_gV-D_*R+\tfrac\kappa2\operatorname{tr}_g T]+D_*(1-\eta)I.$$

The dashboard compares this budget with half the integrated trace of the discrete metric rate; the residual is a discretization diagnostic. It also reports the Gauss–Bonnet residual integral K dV (zero for the smooth torus), while CSV records the trace-Q identity residual E_m[tr_g Q]-I and normalized mass. Report events change the measure, so the fixed-measure entropy-rate identity does not describe an instantaneous entropy jump there.

### Geometry-dependent trajectory (additional hypothesis)

The field path is a local stochastic choice policy with displacement candidates STEP × [(0,0),(0,-1),(-1,0),(1,1)] assigned in action-label order 00,01,10,11. The stay, axial and diagonal moves avoid cancellation of the metric diagonals in relative costs, unlike the original equal-length diagonal candidates. Candidate scores use utility minus alpha times the local approximation delta^T g delta. They may also include a penalty with Gamma gain chi: -chi times the squared difference between the dimensionless candidate direction and (Gamma-I) sin(pos). This last term is an **optional periodic local bridge** to the Paper I matrix, approximating linear drift near the origin, not an exact global linear map on the torus and not derived from the five papers. Set the Gamma guidance slider to zero to remove it. The source-only Gibbs law and the policy are distinct.

The path is wrapped at chart boundaries; lines split there. Arc length uses midpoint metric quadrature and is approximate. The 3D surface height is log sqrt(det g) and color is intrinsic K; it is a diagnostic surface, not an isometric embedding. The rendered trail is lifted slightly for visibility. No geodesic claim follows from Gibbs selection.

## Validation

Run `--self-test`. The executable checks flat geometry, the analytic conformal curvature example and spatial refinement, Paper II's exact four-action covariance, utility derivatives and periodicity, zero contrast, Paper I's Jury/Stein computation, sensitivity to each independent metric component, optional Gamma guidance, belief normalization and continuity, equal-weight cancellation, transport sign via a manufactured field, time refinement, action scheduling, positive definiteness, entropy, integrated trace of Q and torus Gauss–Bonnet residual.

Observed in the development run (NumPy 2.3.5, Matplotlib 3.10.8):

| Check | Result |
| --- | --- |
| Conformal curvature max error, N=32 | 6.9684e-4 |
| Conformal curvature max error, N=64 | 1.7470e-4 |
| Temporal test, dt=0.025 vs 0.003125 | 4.1051e-8 |
| Temporal test, dt=0.0125 vs 0.003125 | 9.6909e-9 |
| Default t=3 minimum metric eigenvalue | 0.874441 |
| Default t=3 max absolute K | 0.124017 |
| Default t=3 field-path samples | 31 |
| Entropy-budget residual | +2.01e-5 |
| Integrated trace-Q minus I | +1.15e-3 |
| Discrete integral K dV | +1.78e-4 |

The refinement examples check specific smooth test cases; they do not prove convergence or stability for arbitrary parameters. Headless CSV and PNG export with a non-grid-aligned report event were also exercised. For scientific applications use multiple grid/time resolutions, independently calibrated utilities and evidence weights, and matched held-out behavioral baselines. The solver does not identify parameters or validate individual human behavior.

## Source manuscripts

- [Paper I — Mathematical Foundations](1_GIFT_Mathematical_Foundations.pdf)
- [Paper II — From Gibbs Choice to the Reinforcement Tensor](2_GIFT_Gibbs_Reinforcement.pdf)
- [Paper III — Variational Principle](3_GIFT_Variational_Principle.pdf)
- [Paper IV — Information and Geometry](4_GIFT_Information_and_Geometry_paper.pdf)
- [Paper V — Information Tensor / Effective Ricci Tensor](5_GIFT_Paper_V_Information_Tensor_Reff_corrected.pdf)
