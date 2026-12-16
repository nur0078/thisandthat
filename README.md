# Temporal alignment distorts the geometry of ordered particles under exact distribution matching

**Anurodh Pandey** · Independent Researcher · [anurodhp7@gmail.com](mailto:anurodhp7@gmail.com)

**[Read the three-page paper](research/01-contact-jepa-identifiability/paper/main.pdf)** · [LaTeX source](research/01-contact-jepa-identifiability/paper/main.tex) · [Proof guide](research/01-contact-jepa-identifiability/REPORT.md)

Can a model recover physical coordinates by keeping nearby observations close while matching the full distribution of states?

For two or more ordered particles on a reflecting interval, **an invertible distortion scores strictly better than the true coordinates**. It preserves the entire joint distribution and can be arbitrarily close to the identity. The loss rewards a change in distances even though no information is lost.

The result holds for every probability mixture of positive time lags. On any fixed closed interval of lags bounded away from zero and infinity, one distortion improves every lag in that interval.

## Scope

The paper studies squared temporal alignment for identical reflected diffusions in equilibrium. A model with a separately trained predictor has a different objective.

This is a manuscript for review. [Build instructions and project files](research/01-contact-jepa-identifiability/) include the proof status and a link to the [earlier action-conditioned study](https://github.com/nur0078/thisandthat/tree/e666527a2506477940eddc3ad3618cc7f415eb5d/research/01-contact-jepa-identifiability/). The earlier Lean checks cover selected lemmas from that study.
