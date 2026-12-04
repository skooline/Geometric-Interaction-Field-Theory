# Geometric Interaction Field Theory (GIFT)

## Interaction-field trajectories and reinforcement–geometry feedback

![images/screenshot.png](https://github.com/skooline/Geometric-Interaction-Field-Theory/blob/main/Figure_1.png)


This repository contains the research manuscript **“Interaction-Field Trajectories in Geometric Interaction Field Theory: A Probabilistically Driven Reinforcement–Geometry Feedback Model”** by Chewin Pinmook (1 December 2026).

The manuscript formulates GIFT as an episode-based model in which reinforcement-response moments affect a choice distribution, the expected behavioral shift updates an interaction field, and the updated field determines subsequent received interactions and an induced metric.

## Model overview

At episode $(k)$, the model follows this causal sequence:

1. The current expressed interaction $(X_k)$ is mapped to a received interaction $(Z_k = \Gamma_{\Theta_k}(X_k)X_k)$.
2. A within-episode response diffusion produces first- and raw-second-moment contrasts, $(\Delta m_k)$ and $(\Delta T_k)$, against a matched no-reinforcement context.
3. Exponential-recency memory variables $(u_{k+1})$ and $(S_{k+1})$ are updated from those contrasts.
4. A Gibbs/softmax choice rule converts the updated memory into action probabilities. The resulting expected interaction shift $(\delta_k)$ drives a regularized update of the field parameters $(\Theta_k)$.
5. An action is sampled to produce $(X_{k+1})$, and the reinforcement context follows its specified transition law.

The interaction geometry is induced by the graph of the field map. On a fixed episode slice, its spatial metric is $(G_k(x)=I+J_k(x)^\top J_k(x))$, where $(J_k=D_x[\Gamma_{\Theta_k}(x)x])$. The paper distinguishes a change in choice probabilities, a change in the field, and a change in the induced metric: one does not automatically imply the next.

## What the manuscript establishes

Under its stated assumptions, the manuscript gives well-posedness results for the response diffusion and choice readout, derives a regularized field update, and proves existence of finite-path laws and at least one invariant probability measure on a compact state space.

These results do **not** establish uniqueness of the invariant measure, mixing, convergence of individual paths, or a psychological mechanism. The paper treats GIFT as a mathematically specified, testable model; its behavioral and constitutive assumptions require independent empirical assessment.

## Repository contents

- [GIFT_Interaction_Field_Trajectories_Revised_v2.pdf](GIFT_Interaction_Field_Trajectories_Revised_v2.pdf) — research manuscript.

The repository currently contains the manuscript PDF. The standalone Python visualization script described below is not currently tracked in this repository.

## Simulation configuration

The following settings document the companion script `gift_eq51_reinforcement_geometry.py`. To use different settings, edit the values in its `Config` class. These are illustrative, nondimensional demo parameters; they are not empirically estimated values.

| Parameter | Default | Meaning and valid setting |
|---|---:|---|
| `episodes` | `100` | Number of episodes; positive integer. Increase this to observe a longer run. |
| `seed` | `8` | Random-number seed; any integer. Change it to generate a different sampled path while keeping the same model settings. |
| `beta` | `2.4` | Softmax inverse-noise scale; must be positive. Larger values concentrate choices more strongly on higher-utility actions. |
| `theta` | `0.24` | Reinforcement-memory update rate; $(0<\theta\le1)$. Smaller values smooth and slow memory updates; larger values track recent moments faster. |
| `alpha` | `0.55` | Relaxation step for the field update; $(0<\alpha\le1)$. Larger values update the field more quickly. |
| `lam` | `0.9` | Regularization $(\lambda)$ in the field update; must be positive. Larger values shrink each field increment. |
| `epsilon` | `0.8` | Weight of the first-moment contrast $(\Delta m)$ in action utility. Any real value is accepted; nonnegative values preserve the usual orientation of this demo term. |
| `eta` | `0.8` | Weight of the raw-second-moment contrast $(\Delta T)$. Any real value is accepted; its effect depends on the stored contrast and each action footprint. |
| `tau` | `0.7` | Within-episode response-diffusion horizon; finite and positive. Changing it changes the response moments and is not guaranteed to have a monotone effect. |
| `field_radius` | `4.0` | Positive radius of the parameter projection ball. Smaller values constrain field adaptation more strongly. With the script's current initial field, a radius above approximately \(0.49\) avoids immediately projecting that initial parameter vector. |

### Example settings

For a slower, smoother demonstration, try `theta=0.10`, `alpha=0.25`, and `beta=1.5`. For more concentrated choices and faster field adaptation, try `beta=4.0`, `theta=0.40`, and `alpha=0.75`. Keep `lam` positive; if field updates become too small or the projection is frequently active, adjust `lam` or `field_radius` and inspect the resulting run.

Parameters interact: `beta`, `epsilon`, and `eta` jointly determine choice probabilities, while `theta` controls how quickly moment contrasts enter utility. Change one or two values at a time when comparing runs. These example ranges are for visualization, not universal recommendations.

## Read the paper

Open the [PDF manuscript](GIFT_Interaction_Field_Trajectories_Revised_v2.pdf) for the full definitions, assumptions, derivations, and proofs.
