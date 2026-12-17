# Technical summary

**Anurodh Pandey** · Independent Researcher · [anurodhp7@gmail.com](mailto:anurodhp7@gmail.com)

[Theorem 1 and full proof](paper/main.pdf) · [Source](paper/main.tex)

## What the loss rewards

Let $Z_t$ be the sorted positions of $n\ge 2$ independent, identical reflecting diffusions on $[0,1]$ with generator $Lf=f''-V'f'$ for a smooth common potential $V$. Start in equilibrium with ordered law $\mu$. For any probability law $\nu$ on positive lags, consider

$$
\mathcal L_\nu(h)=\int \mathbb E\|h(Z_t)-h(Z_0)\|^2\,d\nu(t),
\qquad h_\#\mu=\mu .
$$

The identity has a strictly negative directional derivative along a smooth flow that preserves $\mu$ and fixes a neighborhood of the boundary. Every feasible rigid motion has the identity’s loss, so none minimizes the objective.

## Why the derivative has a sign

1. **At the wall.** Write $F_t(x)=\mathbb E[Z_t\mid Z_0=x]$. On the open face $x_1=0$, reflection gives $\partial_1 F_{t,2}=0$. The expected minimum increases strictly with the second starting position. The killed diffusion formula in Lemma 1 gives $\partial_2 F_{t,1}>0$.
2. **After averaging.** The difference $\partial_1 F_{t,2}-\partial_2 F_{t,1}$ is negative there for every positive lag. Uniform derivative bounds justify averaging even if lags approach zero. Continuity gives an interior ball on which the averaged difference stays negative.
3. **Inside the domain.** Choose a nonzero, nonpositive smooth bump $\psi$ supported in the ball. With equilibrium density $\rho$, the velocity $\rho^{-1}(\partial_2\psi,-\partial_1\psi,0,\ldots,0)$ preserves the law because its weighted divergence vanishes. Reversibility and integration by parts give the negative loss derivative on page 3.

## Which perturbation works?

For each lag distribution the proof gives a perturbation that improves the averaged objective. For any $0<a\le b<\infty$, compactness gives a single perturbation improving every lag in $[a,b]$. Corollary 1 rules out improvement at all positive lags by any fixed smooth equilibrium-preserving diffeomorphism of the closed chamber, smooth up to its walls. Each non-rigid map loses for every sufficiently small positive lag, with a threshold depending on the map. Rigid maps tie. The corollary leaves nonsmooth maps open.

Sorting gives Lipschitz observables on the cube. The product Neumann form yields

$$
\lim_{t\downarrow0}\frac{\mathcal L_{\delta_t}(h)-\mathcal L_{\delta_t}(\mathrm{id})}{2t}
=\int_D\|Dh\|_F^2\,d\mu-n .
$$

Preservation of the law makes the mean log absolute Jacobian determinant zero. The right side therefore integrates the sum of $\sigma^2-1-2\log\sigma$ over singular values. Equality requires orthogonal derivatives everywhere. Applying segment length bounds to both the map and its inverse gives distance preservation.

The argument concerns the population loss. It makes no prediction about neural network optimization, planning performance or objectives with a learned predictor.

## Evidence and its limits

[Methods and data](evaluation/) · [Numerical appendix](paper/main.pdf)

![Wall derivative for 2, 3, 5 and 10 ordered particles](evaluation/wall-check.png)

The signed wall derivative was negative in 40 configurations. For the 20 cases without drift, the maximum difference from the independent spectral reference decreased approximately fourfold on each grid doubling. Separately, one smooth two-particle flow beat the identity at the five moderate lags from 0.01 to 0.2. At lag $10^{-5}$ the same map had 30.98 ppm higher loss on the finest midpoint grid, consistent with a numerically estimated limiting excess of 42.88 ppm. These diagnostics do not locate a crossover. Its small gains do not establish a practically large effect.

![Comparison of training objectives on particles and weather](evaluation/benchmarks.png)

The particle example illustrates two distinct mechanisms. A law-preserving flow gains a few parts per million while remaining invertible. Barlow Twins and VICReg attain much larger reductions in normalized motion by concentrating almost all variation on one axis. They do not preserve the true joint distribution. After matching each learned representation to the empirical particle distribution by assignment, **none of the nine neural settings lowered mean loss** at either batch size. This procedure searches for a nearby assignment, not the minimum of the alignment loss.

On Seattle temperatures, the LeJEPA adaptation at weight 0.05 gave a mean 0.77% improvement after empirical assignment. Two seeds improved, two tied and one worsened. The test uses the full held-out endpoint set. It offers weak evidence and cannot establish generalization to unseen years or a population-level result.
