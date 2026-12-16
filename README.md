# thisandthat

[![Lean 4 Proof Check (Project 01)](https://github.com/nur0078/thisandthat/actions/workflows/lean-ci.yml/badge.svg)](https://github.com/nur0078/thisandthat/actions/workflows/lean-ci.yml)

Multi-project research monorepo for foundational ML theory, Lean 4 formalizations, and controlled experiments.

## Research Projects

| ID | Project | Status | Report | Lean 4 | Paper |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `01` | [Contact-Boundary Obstructions & Action-Isometric Rigidity in JEPA World Models](research/01-contact-jepa-identifiability/) | Active (Theorems 1–4 verified in Lean 4 + numerical verification) | [REPORT.md](research/01-contact-jepa-identifiability/REPORT.md) | [lean/](research/01-contact-jepa-identifiability/lean/) | [main.tex](research/01-contact-jepa-identifiability/paper/main.tex) |

## Repository Conventions

- Each research line lives in `research/<NN>-<slug>/` with `README.md`, `REPORT.md`, `STATUS.md`, `paper/`, `lean/`, and `experiments/`.
- Lean 4 proofs are automatically verified on push and pull request via GitHub Actions ([`.github/workflows/lean-ci.yml`](.github/workflows/lean-ci.yml)).
