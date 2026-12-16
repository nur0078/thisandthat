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

For each lag distribution the proof gives a perturbation that improves the averaged objective. For any $0<a\le b<\infty$, compactness gives a single perturbation improving every lag in $[a,b]$. The theorem leaves open whether one fixed distortion works simultaneously for all positive lags.

The argument concerns the population loss. It makes no prediction about neural network optimization, planning performance or objectives with a learned predictor.
