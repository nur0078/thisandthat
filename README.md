
# thisandthat



Multi-project research monorepo for foundational ML theory, Lean 4 formalizations, and controlled experiments.



## Research Projects



| ID | Project | Status | Lean 4 | Paper |

| :--- | :--- | :--- | :--- | :--- |

| `01` | [Contact-Boundary Obstructions & Action-Isometric Rigidity in JEPA World Models](research/01-contact-jepa-identifiability/) | Active (Theorems 1-4 + synthetic verification) | [lean/](research/01-contact-jepa-identifiability/lean/) | [main.tex](research/01-contact-jepa-identifiability/paper/main.tex) |



## Repository Conventions



- Each research line lives in `research/<NN>-<slug>/` with `README.md`, `STATUS.md`, `paper/`, `lean/`, and `experiments/`.

- Lean 4 proofs are automatically checked on push via GitHub Actions (`.github/workflows/lean-ci.yml`).
