# Contact-Boundary Obstructions & Action-Isometric Rigidity in JEPA World Models

Four-theorem study of Joint-Embedding Predictive Architectures (JEPAs) on bounded physical contact domains:

1. **Theorem 1 (Neumann Boundary Wall):** Whitened passive alignment strictly fails on bounded reflecting domains—even for an exact truncated Gaussian—and crushes boundary sensitivity to zero.
2. **Theorem 2 (Helmholtz-Curl Obstruction):** Even exact oracle non-Gaussian distribution matching ($h_\# p = p$) fails on coupled contact domains whenever $\operatorname{curl}(T_t \mathrm{id}) \not\equiv 0$, proven via an explicit area-preserving diffeomorphism on the two-particle contact triangle.
3. **Theorem 3 (Action-Isometric JEPA / Koszul Rigidity):** Removing global marginal regularizers and anchoring local geometry to orthogonal action responses $B(h) \in O(d)$ under a Huber velocity loss recovers exact unit-scale global rigid isometry $h(z, u) = Qz + b$ on arbitrary connected convex or non-convex contact domains.
4. **Theorem 4 (Finite-Step Stability):** Centered action excitation + Friesecke-James-Muller geometric rigidity + Poincare-Wirtinger yields an explicit $L^2$ stability bound.

## Quickstart

### Verify Lean 4 Proofs Locally

    cd lean
    lake exe cache get
    lake build

### Reproduce Theorems 1 & 2 Numerically

    cd experiments
    pip install -r requirements.txt
    python verify_theorems.py

### Compile the Manuscript

    cd paper
    pdflatex main.tex
    pdflatex main.tex

See [REPORT.md](REPORT.md) for the full technical report and [STATUS.md](STATUS.md) for the review ledger and remaining milestones.