# Geometric Interaction Field Theory (GIFT)

## Interaction-field trajectories and reinforcement–geometry feedback

This repository contains the research manuscript **“Interaction-Field Trajectories in Geometric Interaction Field Theory: A Probabilistically Driven Reinforcement–Geometry Feedback Model”** by Chewin Pinmook (1 December 2026).

The manuscript formulates GIFT as an episode-based model in which reinforcement-response moments affect a choice distribution, the expected behavioral shift updates an interaction field, and the updated field determines subsequent received interactions and an induced metric.

## Model overview

At episode $(k)$, the model follows this causal sequence:

1. The current expressed interaction \(X_k\) is mapped to a received interaction \(Z_k = \Gamma_{\Theta_k}(X_k)X_k\).
2. A within-episode response diffusion produces first- and raw-second-moment contrasts, \(\Delta m_k\) and \(\Delta T_k\), against a matched no-reinforcement context.
3. Exponential-recency memory variables \(u_{k+1}\) and \(S_{k+1}\) are updated from those contrasts.
4. A Gibbs/softmax choice rule converts the updated memory into action probabilities. The resulting expected interaction shift \(\delta_k\) drives a regularized update of the field parameters \(\Theta_k\).
5. An action is sampled to produce \(X_{k+1}\), and the reinforcement context follows its specified transition law.

The interaction geometry is induced by the graph of the field map. On a fixed episode slice, its spatial metric is \(G_k(x)=I+J_k(x)^\top J_k(x)\), where \(J_k=D_x[\Gamma_{\Theta_k}(x)x]\). The paper distinguishes a change in choice probabilities, a change in the field, and a change in the induced metric: one does not automatically imply the next.

## What the manuscript establishes

Under its stated assumptions, the manuscript gives well-posedness results for the response diffusion and choice readout, derives a regularized field update, and proves existence of finite-path laws and at least one invariant probability measure on a compact state space.

These results do **not** establish uniqueness of the invariant measure, mixing, convergence of individual paths, or a psychological mechanism. The paper treats GIFT as a mathematically specified, testable model; its behavioral and constitutive assumptions require independent empirical assessment.

## Repository contents

- [GIFT_Interaction_Field_Trajectories_Revised_v2.pdf](GIFT_Interaction_Field_Trajectories_Revised_v2.pdf) — research manuscript.

The repository currently contains the manuscript PDF. A Python simulation script is not included here.

## Read the paper

Open the [PDF manuscript](GIFT_Interaction_Field_Trajectories_Revised_v2.pdf) for the full definitions, assumptions, derivations, and proofs.

## Citation

~~~bibtex
@misc{pinmook2026interactionfieldtrajectories,
  author       = {Pinmook, Chewin},
  title        = {Interaction-Field Trajectories in Geometric Interaction Field Theory:
                  A Probabilistically Driven Reinforcement--Geometry Feedback Model},
  year         = {2026},
  date         = {2026-12-01},
  howpublished = {Research manuscript},
  url          = {https://github.com/skooline/Geometric-Interaction-Field-Theory}
}
~~~
