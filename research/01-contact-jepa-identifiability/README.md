# Temporal alignment distorts the geometry of ordered particles under exact distribution matching

**Anurodh Pandey** · Independent Researcher · [anurodhp7@gmail.com](mailto:anurodhp7@gmail.com)

[Manuscript](paper/main.pdf) · [Source](paper/main.tex) · [Technical summary](REPORT.md) · [Verification status](STATUS.md)

The proof asks how the expected leftmost position changes when another particle moves. At the reflecting wall this sensitivity is strictly positive, while the reverse sensitivity vanishes. The asymmetry gives a smooth change of coordinates that lowers the alignment loss and preserves the equilibrium distribution.

## Evaluation

![Effect of the flow on alignment](evaluation/geometry.png)

[Methods and plots](evaluation/) · [All seed results](evaluation/learned.csv) · [Numerical checks](evaluation/check.py) · [Technical interpretation](REPORT.md)

## Build the paper

From the repository root, run the following with a standard LaTeX installation.

```sh
cd research/01-contact-jepa-identifiability/paper
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

The source includes the bibliography. Keep the adjacent `evaluation/` directory with its four PNG figures. The committed figures let you build without training or installing Lean.

## Earlier work

The [previous manuscript and supporting files](https://github.com/nur0078/thisandthat/tree/e666527a2506477940eddc3ad3618cc7f415eb5d/research/01-contact-jepa-identifiability/) contain the two-particle spectral calculation, action-conditioned models and planning experiments. The [Lean modules](lean/), [experiments](experiments/) and [figures](paper/figures/) in this directory retain the earlier study’s numbering. The current paper has one theorem, one lemma and one corollary. Corollary 1 shows why a fixed non-rigid smooth equilibrium-preserving diffeomorphism must lose to identity at sufficiently short lags.
