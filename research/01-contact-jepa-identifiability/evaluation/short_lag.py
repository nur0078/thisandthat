"""CPU diagnostics for the fixed Brownian flow. Positive ppm means worse."""
import numpy as np
from scipy.fft import dctn
from physics import LAGS, flow, gauss, write

S = .001


def energy(q, steps):
    u, w = gauss(q)
    x, r = np.meshgrid(u, u, indexing="ij")
    z = np.column_stack((x.ravel(), (x + (1-x)*r).ravel()))
    # Complex-step derivative of the analytic RK4 map, one column at a time.
    jac = np.stack([flow(z + 1e-20j*e, S, steps).imag / 1e-20
                    for e in np.eye(2)], axis=-1)
    assert np.max(abs(np.linalg.det(jac)-1)) < 1e-10
    # Density two cancels the identity energy two.
    return (np.outer(w, w)*(1-x)).ravel() @ ((jac**2).sum((1, 2))-2)


def losses(n, steps):
    u = (np.arange(n)+.5)/n
    i, j = np.triu_indices(n)
    z = np.column_stack((u[i], u[j]))
    h = flow(z, S, steps)
    assert np.all((0 <= h[:, 0]) & (h[:, 0] <= h[:, 1]) & (h[:, 1] <= 1))

    def coefficients(v):
        a = np.empty((n, n))
        a[i, j] = a[j, i] = v
        return dctn(a, type=2, norm="ortho")/n

    power = np.zeros((n, n))
    change = np.zeros_like(power)
    for v, delta in zip(z.T, (h-z).T):
        c, d = coefficients(v), coefficients(delta)
        power += c*c
        change += d*(2*c+d)
    k2 = (np.pi*np.arange(n))**2
    for t in np.r_[1e-5, LAGS]:
        weight = -2*np.expm1(-t*(k2[:, None]+k2))
        base = (weight*power).sum()
        excess = (weight*change).sum()
        yield dict(grid=n, steps=steps, lag=t, identity=base,
                   excess=excess, excess_ppm=1e6*excess/base)


if __name__ == "__main__":
    limits, rows = [], []
    for q, n, steps in [(48, 384, 8), (72, 768, 16), (96, 1536, 32)]:
        limits.append(dict(nodes=q, steps=steps, excess_ppm=1e6*energy(q, steps)))
        rows.extend(losses(n, steps))
        print(limits[-1], [r["excess_ppm"] for r in rows[-6:]], flush=True)
    write("short_limit", limits)
    write("short_lag", rows)
