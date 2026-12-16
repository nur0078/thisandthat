
"""Deterministic numerical verification for Theorems 1 and 2.



- Theorem 1: P1 Finite Element Method with natural homogeneous Neumann BCs on [-L, L]

  for Reflected Brownian Motion (V = 0) and Truncated-Gaussian Reflected OU (V = z^2 / 2).

- Theorem 2: Exact 28x28 Duffy-coordinate Gauss-Legendre quadrature + RK4 area-preserving

  Hamiltonian flow on the 2-particle contact triangle {-1 <= z1 <= z2 <= 1}.

"""



import numpy as np

from scipy import linalg





def solve_neumann_ou(L: float, N: int = 400, V_type: str = "ou"):

    xs = np.linspace(-L, L, N + 1)

    h = xs[1] - xs[0]

    mids = 0.5 * (xs[:-1] + xs[1:])

    w_mid = np.exp(-0.5 * mids**2) if V_type == "ou" else np.ones_like(mids)

    p_mid = w_mid / (np.sum(w_mid) * h)



    gl_x, gl_w = np.polynomial.legendre.leggauss(64)

    z_q = L * gl_x

    p_q = np.exp(-0.5 * z_q**2) if V_type == "ou" else np.ones_like(z_q)

    p_q /= np.sum(p_q * gl_w * L)

    var_z = float(np.sum((z_q**2) * p_q * gl_w * L))



    K = np.zeros((N + 1, N + 1))

    M = np.zeros((N + 1, N + 1))

    for i in range(N):

        pi = p_mid[i]

        K[i : i + 2, i : i + 2] += (pi / h) * np.array([[1.0, -1.0], [-1.0, 1.0]])

        M[i : i + 2, i : i + 2] += (pi * h / 6.0) * np.array([[2.0, 1.0], [1.0, 2.0]])



    evals, evecs = linalg.eigh(K, M)

    lam1 = float(evals[1])

    phi1 = evecs[:, 1]

    if phi1[-1] < 0:

        phi1 = -phi1

    slope_wall = abs((phi1[-1] - phi1[-2]) / h)

    slope_mid = abs((phi1[N // 2 + 1] - phi1[N // 2 - 1]) / (2 * h))

    return var_z, 1.0 / var_z, lam1, 1.0 / var_z - lam1, float(slope_wall / slope_mid)





def rbm_kernel_1d(x, y, t: float, n_modes: int = 40):

    u = 0.5 * (x + 1.0)

    v = 0.5 * (y + 1.0)

    res = np.full(np.broadcast(x, y).shape, 0.5, dtype=float)

    for k in range(1, n_modes + 1):

        lam = (k * np.pi / 2.0) ** 2

        res += np.exp(-lam * t) * np.cos(k * np.pi * u) * np.cos(k * np.pi * v)

    return res





def v_field(z1, z2):

    A, B, C, S = z1 + 1.0, 1.0 - z2, z2 - z1, z1 + z2

    dpsi_dz1 = A**2 * B**2 * C**2 + S * (2 * A * B**2 * C**2 - 2 * A**2 * B**2 * C)

    dpsi_dz2 = A**2 * B**2 * C**2 + S * (-2 * A**2 * B * C**2 + 2 * A**2 * B**2 * C)

    return dpsi_dz2, -dpsi_dz1





def rk4_flow(z1, z2, eps: float, steps: int = 40):

    if eps == 0.0:

        return z1.copy(), z2.copy()

    dt = eps / steps

    x, y = z1.copy(), z2.copy()

    for _ in range(steps):

        k1x, k1y = v_field(x, y)

        k2x, k2y = v_field(x + 0.5 * dt * k1x, y + 0.5 * dt * k1y)

        k3x, k3y = v_field(x + 0.5 * dt * k2x, y + 0.5 * dt * k2y)

        k4x, k4y = v_field(x + dt * k3x, y + dt * k3y)

        x += (dt / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)

        y += (dt / 6.0) * (k1y + 2 * k2y + 2 * k3y + k4y)

    return x, y





def verify_theorem_2(t: float = 0.4, Nq: int = 28):

    xi, wi = np.polynomial.legendre.leggauss(Nq)

    u, wu = 0.5 * (xi + 1.0), 0.5 * wi

    U, V = np.meshgrid(u, u, indexing="ij")

    WU, WV = np.meshgrid(wu, wu, indexing="ij")

    z2 = (-1.0 + 2.0 * U).ravel()

    z1 = (-1.0 + 2.0 * U * V).ravel()

    W = (2.0 * U * WU * WV).ravel()



    P11 = rbm_kernel_1d(z1[:, None], z1[None, :], t)

    P22 = rbm_kernel_1d(z2[:, None], z2[None, :], t)

    P12 = rbm_kernel_1d(z1[:, None], z2[None, :], t)

    P21 = rbm_kernel_1d(z2[:, None], z1[None, :], t)

    Tmat = 2.0 * (P11 * P22 + P12 * P21) * W[None, :]

    print(f"Max row-sum error: {np.max(np.abs(Tmat.sum(axis=1) - 1.0)):.3e}")



    norm0 = np.sum(W * (z1**2 + z2**2))

    L0 = 2.0 * (norm0 - np.sum(W * (z1 * (Tmat @ z1) + z2 * (Tmat @ z2))))

    for eps in [0.0, 0.05, 0.10, 0.20, 0.30]:

        h1, h2 = rk4_flow(z1, z2, eps, steps=40)

        norm_e = np.sum(W * (h1**2 + h2**2))

        Le = 2.0 * (norm_e - np.sum(W * (h1 * (Tmat @ h1) + h2 * (Tmat @ h2))))

        print(f"eps={eps:.2f} | L={Le:.10f} | dL={Le - L0:+.4e} | |dNorm|={abs(norm_e - norm0):.2e}")





if __name__ == "__main__":

    print("=== Theorem 1: RBM [-1, 1] ===")

    v, linE, lam1, gap, ratio = solve_neumann_ou(1.0, N=400, V_type="rbm")

    print(f"Var={v:.5f} | 1/Var={linE:.6f} | lam1={lam1:.6f} | gap={gap:.6f} | wall/mid={ratio:.5f}")



    print("\n=== Theorem 1: Truncated Gaussian OU ===")

    for L in [0.5, 1.0, 1.5, 2.0, 3.0]:

        v, linE, lam1, gap, ratio = solve_neumann_ou(L, N=400, V_type="ou")

        print(f"L={L:.1f} | Var={v:.5f} | 1/Var={linE:.6f} | lam1={lam1:.6f} | gap={gap:.6f} | wall/mid={ratio:.5f}")



    print("\n=== Theorem 2: Contact Triangle Duffy Quadrature (t=0.4) ===")

    verify_theorem_2(t=0.4, Nq=28)
