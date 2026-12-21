# GIFT interactive manifold laboratory

A Python/Matplotlib laboratory based on GIFT Papers II and V. Model time is
dimensionless. It is a numerical demonstration of a specified model, not
empirical validation or a proof of nonlinear existence.

## Installation and launch

Requires Python 3.10+ with NumPy and Matplotlib.

```bash
python3 -m pip install numpy matplotlib
python3 GIFT_Interactive_Manifold.py
```

Run locally in a graphical desktop session; interactive Matplotlib widgets
require a GUI backend (MacOSX or TkAgg, for example). If using a virtual
environment, install the packages into that environment. On a slow computer:
```bash
python3 GIFT_Interactive_Manifold.py --grid 24
```

Headless checks and a rendered preview:

```bash
python3 GIFT_Interactive_Manifold.py --self-test
python3 GIFT_Interactive_Manifold.py --snapshot preview.png
```

## Mathematical model

We use chart coordinates x=I_P, z=I_S on a 2-torus, with periodic boundaries
at +/- pi. This is an illustrative computational domain, not a claim
that human interaction coordinates are periodic. The baseline metric is I,
and the initial belief measure is the normalized density proportional to
exp(0.3(cos x+cos z)) dx dz.

The full symmetric 2-by-2 metric is evolved, not just a conformal factor.
The specialization of the Paper V equation uses V=0:

    g_t = -2 D* Ric(g) + 2 D*(1-eta) Q(g,m) + kappa T
    Ric(g) = K g (in dimension two)
    f = log(sqrt(det g)) - log(m_coordinate_density)
    Q = df tensor df + (Delta_g f - |df|_g^2) g

Covariance source, using Paper II with F=id, common beta, four actions (i,j)
in {0,1}^2:

    u0 = U_P sin(x) i + U_S sin(z) j
    uR = u0 + [d + c cos(x-z)] i j
    p_s = softmax(beta u_s)
    T = Cov_pR(duR) - Cov_p0(du0)

The trigonometric utility is a periodic adaptation of the affine four-action
example, and does NOT inherit its exact curvature formula. Utility gradients
are computed analytically. Ricci and Q use centered spatial finite differences.

The stochastic trajectory adds a separate Paper V-inspired observation policy.
Every 0.1 model-time units, sample an action with

    prob(i,j) proportional to exp(beta*[uR(x,z;i,j)-alpha delta^T g delta])
    delta = 0.22*(2i-1,2j-1)/sqrt(2)

The state advances by delta modulo 2*pi. The quadratic expression is a LOCAL
approximation to squared geodesic distance, not an exact geodesic solver.
The source logits use uR/u0 without the observation-policy distance penalty;
that is an explicit separation of the source and response channels.
This is a stochastic trajectory, not a geodesic or a solution inferred from
the metric equation alone. The feedback from the trajectory to the field is
through the location of user-triggered reports; there is no estimated
behavioral learning law.

## Controls

| Slider | Meaning |
|---|---|
| beta | Inverse temperature in source and decision distributions |
| U: input, U: response | Utility amplitudes U_P and U_S |
| joint reward | d (nonadditive utility offset for joint action) |
| reward spatial | c (state-dependent utility reinforcement) |
| D* | Ricci coefficient nu, also scales information term |
| eta | Weight ratio b/a; eta=1 switches off the Q term |
| kappa | Reinforcement coupling |
| distance cost | alpha, local metric penalty for choice |
| report weight | omega of the next report, nonnegative |
| speed | model time advanced per animation frame |

Apply belief report multiplies m by exp(omega*(cos(x-x_current)+cos(z-z_current)))
and normalizes it. It leaves g unchanged at the event. The new measure is
then held fixed between reports. Reset field restores the initial metric,
belief, trajectory, clock and random seed, while retaining slider values.

## How to read the screen

- Surface height = log(sqrt(det(g))), a volume-density diagnostic, not an
  isometric embedding. Color = actual computed Gaussian curvature K.
  The historical path is drawn on the CURRENT surface; the bottom time-series
  stores the metric actually sampled at each recorded state/time.
- Curvature heatmap shows the 2D chart and sampled path. Gaps indicate wrapping.
- Lower heatmaps show the three independent metric components.
- The numerical panel shows the symmetric local matrix, det, K, intrinsic
  tensor norms for Q and T, global minimum eigenvalue of g, and current
  action probabilities of the separate decision policy.
- Pause/Resume allows adjusting parameters without integrating time.

## Suggested experiments

1. Reset field; set eta=1 and kappa=0. Initially flat g should stay flat.
2. Reset; set kappa=0 and eta<1. Apply a belief report; observe the Q channel.
3. Reset; set eta=1, kappa nonzero; change joint reward, watch the T channel.
4. Set both joint reward and reward spatial to 0: source T vanishes, but the
   information channel may still act.
5. Try alpha=0 versus a larger alpha to examine the local distance cost
   in the response rule; use the same seed for reproducibility.

## Numerical limitations

The solver uses adaptive explicit Euler on a periodic finite-difference grid,
with a conservative heuristic step cap. The eta slider stops at 1.45 to avoid
the linear high-frequency obstruction at 1.5 identified on the flat two-torus
in Paper V. This is NOT a guarantee of nonlinear stability. Large forcing,
sharp density changes or long runs can approach loss of positive definiteness.
The solver rejects unsafe steps and pauses at safety limits without clipping
metric eigenvalues. Reset or reduce forcing. Frame speed depends on hardware.

The self-test checks the flat solution, Paper V periodic Q, second-order
convergence against an exact conformal curvature, zero source under zero
reward, normalization and continuity at a report, and a short default run.
A headless snapshot has been rendered; live GUI performance depends on the
local graphics backend and has not been tested in a graphical desktop here.
