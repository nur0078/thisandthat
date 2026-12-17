# Manuscript status

[Current review copy](paper/main.pdf) · [LaTeX source](paper/main.tex)

The manuscript contains an analytical proof of Theorem 1 for ordered particles, including the derivative estimate in Lemma 1. Corollary 1 proves the short-lag reversal for each fixed non-rigid equilibrium-preserving diffeomorphism smooth up to the walls. The [CPU diagnostics](evaluation/short_lag.py) check the limiting energy and six finite lags for one flow. The PDF contains four pages of theory and two pages of numerical results. [Reproduction instructions](evaluation/) cover the flow, finite-volume checks, 90 neural fits and controls. [Checks](evaluation/check.py) cover analytic gradients, data integrity, empirical matching, controls and grid refinement. Independent review and novelty assessment remain open.

## Formal verification

The [Lean workflow](../../.github/workflows/lean-ci.yml) builds the earlier Lean project. For example, [HelmholtzCurl.lean](lean/ContactJEPA/HelmholtzCurl.lean) proves positivity of a specified two-mode expression and a descent implication under a Taylor bound. Those statements do not establish the diffusion identity, wall derivative estimate or measure-preserving flow in the current manuscript.

## Earlier manuscript

The [previous revision](https://github.com/nur0078/thisandthat/tree/e666527a2506477940eddc3ad3618cc7f415eb5d/research/01-contact-jepa-identifiability/) preserves the original report, source, PDF and experimental results. The current proof uses no benchmark results.
