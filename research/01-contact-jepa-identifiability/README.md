# Contact-Boundary Obstructions & Action-Isometric Rigidity in JEPA World Models

[![Lean 4 Proof Check](https://github.com/nur0078/thisandthat/actions/workflows/lean-ci.yml/badge.svg)](https://github.com/nur0078/thisandthat/actions/workflows/lean-ci.yml)

Four-theorem study of Joint-Embedding Predictive Architectures (JEPAs) on bounded physical contact domains, with Lean 4 (`v4.28.0`, `0` `sorry`, `1` named Sturm–Liouville axiom) formalization, numerical verification, and compiled publication manuscript (`paper/main.pdf`).

## Main Results

1. **Theorem 1 (Neumann Boundary Wall):** Whitened passive alignment strictly fails on bounded reflecting domains—even for an exact truncated Gaussian—and crushes boundary sensitivity to zero ($\phi_1'(\pm L) = 0$).
2. **Theorem 2 (Helmholtz–Curl Obstruction):** Even exact oracle non-Gaussian distribution matching ($h_\# p = p$) fails on coupled contact domains whenever $\operatorname{curl}(T_t \mathrm{id}) \not\equiv 0$, proven via an explicit area-preserving diffeomorphism on the two-particle contact triangle.
3. **Theorem 3 (Action-Isometric JEPA / Koszul Rigidity):** Removing global marginal regularizers and anchoring local geometry to orthogonal action responses $B(h) \in O(d)$ under a Huber velocity loss recovers exact unit-scale global rigid isometry $h(z, u) = Qz + b$ on arbitrary connected convex or non-convex contact domains.
4. **Theorem 4 (Finite-Step Stability):** Centered action excitation + Friesecke–James–Müller geometric rigidity + Poincaré–Wirtinger yields an explicit finite-step $L^2$ stability bound.

## Directory Layout

| Path | Description |
| :--- | :--- |
| [REPORT.md](REPORT.md) | Full technical report with proof summaries, Lean 4 inventory, and tables |
| [STATUS.md](STATUS.md) | Review ledger, axiom inventory, and remaining milestones |
| [lean/](lean/) | Lean 4 (`v4.28.0`) + Mathlib (`v4.28.0`) formalization (`ContactJEPA`) |
| [experiments/](experiments/) | Deterministic, neural, raw-pixel, and second-order scripts (`verify_theorems.py`, `train_aijepa.py`, `pixel_benchmark/train_pixel.py`, `second_order_ablation.py`, `make_figures.py`, and `results/`) |
| [paper/](paper/) | Publication manuscript ([main.tex](paper/main.tex), compiled [main.pdf](paper/main.pdf), and [figures/](paper/figures/) `fig1..fig4.{pdf,png}`) |

## Quickstart

Run all commands below from `research/01-contact-jepa-identifiability/`.

### Verify Lean 4 Proofs Locally

```bash
cd lean
lake exe cache get
lake build
```

### Reproduce Experiments & Figures

```bash
cd experiments
pip install -r requirements.txt
python verify_theorems.py                                       # Theorems 1 & 2 (FEM + Duffy quadrature)
python train_aijepa.py --seeds 0 1 2 --steps 1200 --ablations  # Theorems 3 & 4 (PyTorch benchmark + FJM trace)
python pixel_benchmark/train_pixel.py --seeds 0 1 2 --steps 800 # Raw-pixel 64x64 RGB contact benchmark (CUDA)
python second_order_ablation.py --seeds 0 1 2 --steps 1500     # Second-order double-integrator velocity lifting
python make_figures.py                                          # Generates paper/figures/fig1..fig4.{pdf,png}
```

### Compile the Manuscript

```bash
cd paper
pdflatex main.tex
pdflatex main.tex
```
