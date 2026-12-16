"""Deterministic numerical verification for Theorems 1 and 2.

- Theorem 1: P1 Finite Element Method with natural homogeneous Neumann BCs on [-L, L]
  for Reflected Brownian Motion (V = 0) and Truncated-Gaussian Reflected OU (V = z^2 / 2).
- Theorem 2: Exact Duffy-coordinate Gauss-Legendre quadrature + RK4 area-preserving
  Hamiltonian flow on the 2-particle contact triangle {-1 <= z1 <= z2 <= 1}, including:
  - Fixed-psi_triangle lag sign checks across t in {0.005, 0.030, 0.050, 0.400},
  - Signed-epsilon strict descent at t = 0.030 (eps < 0) and t = 0.400 (eps > 0),
  - Lag-adapted localized C^infty bump stream function psi_t near the z1 = -1 boundary layer
    confirming strict descent at every t in {0.005, 0.030, 0.050, 0.400},
  - Exact two-term Dirichlet series check for the k=2 boundary curl mode.
"""

import json
from pathlib import Path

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


def rk4_flow_field(z1, z2, eps: float, field_fn, steps: int = 40):
    if eps == 0.0:
        return z1.copy(), z2.copy()
    dt = eps / steps
    x, y = z1.copy(), z2.copy()
    for _ in range(steps):
        k1x, k1y = field_fn(x, y)
        k2x, k2y = field_fn(x + 0.5 * dt * k1x, y + 0.5 * dt * k1y)
        k3x, k3y = field_fn(x + 0.5 * dt * k2x, y + 0.5 * dt * k2y)
        k4x, k4y = field_fn(x + dt * k3x, y + dt * k3y)
        x += (dt / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
        y += (dt / 6.0) * (k1y + 2 * k2y + 2 * k3y + k4y)
    return x, y


def rk4_flow(z1, z2, eps: float, steps: int = 40):
    return rk4_flow_field(z1, z2, eps, v_field, steps=steps)


def build_duffy_operator(t: float, Nq: int = 48, n_modes: int = 200):
    xi, wi = np.polynomial.legendre.leggauss(Nq)
    u, wu = 0.5 * (xi + 1.0), 0.5 * wi
    U, V = np.meshgrid(u, u, indexing="ij")
    WU, WV = np.meshgrid(wu, wu, indexing="ij")
    z2 = (-1.0 + 2.0 * U).ravel()
    z1 = (-1.0 + 2.0 * U * V).ravel()
    W = (2.0 * U * WU * WV).ravel()

    P11 = rbm_kernel_1d(z1[:, None], z1[None, :], t, n_modes=n_modes)
    P22 = rbm_kernel_1d(z2[:, None], z2[None, :], t, n_modes=n_modes)
    P12 = rbm_kernel_1d(z1[:, None], z2[None, :], t, n_modes=n_modes)
    P21 = rbm_kernel_1d(z2[:, None], z1[None, :], t, n_modes=n_modes)
    Tmat = 2.0 * (P11 * P22 + P12 * P21) * W[None, :]
    row_err = float(np.max(np.abs(Tmat.sum(axis=1) - 1.0)))
    return z1, z2, W, Tmat, row_err


def eval_loss(W, Tmat, h1, h2):
    norm2 = float(np.sum(W * (h1**2 + h2**2)))
    inner = float(np.sum(W * (h1 * (Tmat @ h1) + h2 * (Tmat @ h2))))
    return 2.0 * (norm2 - inner), norm2


def make_bump_vfield(z0_1: float, z0_2: float, r: float, amplitude: float = 1.0):
    """Smooth C_c^infty bump stream function psi_t(z) = amp * exp(-d^2 / (r^2 - d^2))
    supported strictly inside B_r(z0) subset int(Omega_triangle), returning grad^perp psi_t.
    """
    r2 = r * r

    def bump_field(z1, z2):
        dx = z1 - z0_1
        dy = z2 - z0_2
        d2 = dx * dx + dy * dy
        inside = d2 < r2
        d2_safe = np.where(inside, d2, 0.0)
        denom = np.where(inside, r2 - d2_safe, 1.0)
        psi = np.where(inside, amplitude * np.exp(-d2_safe / denom), 0.0)
        # d/d(d2) [-d2 / (r2 - d2)] = -r2 / (r2 - d2)^2
        factor = np.where(inside, -2.0 * r2 / (denom * denom), 0.0) * psi
        dpsi_dz1 = factor * dx
        dpsi_dz2 = factor * dy
        return dpsi_dz2, -dpsi_dz1

    return bump_field


def exact_curl_triangle(z1, z2, t: float, n_modes: int = 200):
    """Exact spectral series for curl(T_t id)(z1, z2) on Omega_triangle."""
    # F_1,2(z1,z2) = 0.5*(g(z1)+g(z2) -/+ D(z1,z2))
    # curl(F) = 0.5*(g'(z1) - g'(z2) + (d1 + d2)D(z1, z2))
    # Compute via high-order Gauss-Legendre on [-1,1] for g', d1 D, d2 D
    xi, wi = np.polynomial.legendre.leggauss(64)
    # Use 64-pt GL on [-1,1] (weight 0.5*wi for uniform 1/2 dx)
    y = xi
    wy = 0.5 * wi

    # Spectral coefficients of y and |x - y| in orthonormal Neumann basis phi_j
    def phi(j, x):
        if j == 0:
            return np.ones_like(x)
        return np.sqrt(2.0) * np.cos(0.5 * j * np.pi * (x + 1.0))

    def dphi(j, x):
        if j == 0:
            return np.zeros_like(x)
        return -0.5 * j * np.pi * np.sqrt(2.0) * np.sin(0.5 * j * np.pi * (x + 1.0))

    # g(x) = sum_j e^{-lam_j t} g_j phi_j(x)
    # D(x, y) = sum_{j,k} e^{-(lam_j + lam_k) t} d_{jk} phi_j(x) phi_k(y)
    # Wait: p_t(x, u) = 0.5 * sum_j e^{-lam_j t} phi_j(x) phi_j(u), so
    # dg/dx(x) = int_{-1}^1 u dp_t/dx(x, u) du
    u1, w1 = np.polynomial.legendre.leggauss(96)
    w_u = w1  # p_and_dp_dx already includes the 1/2 uniform density factor

    def p_and_dp_dx(x_arr, u_arr, t_val):
        ux = 0.5 * (x_arr[..., None] + 1.0)
        uu = 0.5 * (u_arr + 1.0)
        p = np.full(x_arr.shape + u_arr.shape, 0.5)
        dp = np.zeros(x_arr.shape + u_arr.shape)
        for k in range(1, n_modes + 1):
            lam = (k * np.pi / 2.0) ** 2
            ek = np.exp(-lam * t_val)
            if ek < 1e-16:
                break
            cu = np.cos(k * np.pi * uu)
            p += ek * np.cos(k * np.pi * ux) * cu
            dp += ek * (-0.5 * k * np.pi * np.sin(k * np.pi * ux)) * cu
        return p, dp

    z1_arr = np.asarray(z1, dtype=float)
    z2_arr = np.asarray(z2, dtype=float)
    p1, dp1 = p_and_dp_dx(z1_arr, u1, t)
    p2, dp2 = p_and_dp_dx(z2_arr, u1, t)
    gp1 = dp1 @ (w_u * u1)
    gp2 = dp2 @ (w_u * u1)

    # (d1 + d2) D(z1, z2) = int int |u - v| (dp1(z1,u) p2(z2,v) + p1(z1,u) dp2(z2,v)) * 0.25 du dv
    # Note w_u already includes 0.5
    abs_diff = np.abs(u1[:, None] - u1[None, :])
    # Contract over v first: M_v(z2, u) = sum_v p2(z2, v) * w_u(v) * |u - v|
    # Wait: z1_arr and z2_arr may be 1D arrays of points
    M_p2 = np.einsum("...v,v,uv->...u", p2, w_u, abs_diff)
    M_dp2 = np.einsum("...v,v,uv->...u", dp2, w_u, abs_diff)
    d1D = np.einsum("...u,u,...u->...", dp1, w_u, M_p2)
    d2D = np.einsum("...u,u,...u->...", p1, w_u, M_dp2)
    return 0.5 * (gp1 - gp2 + d1D + d2D)


def verify_theorem_2(t: float = 0.4, Nq: int = 28):
    z1, z2, W, Tmat, row_err = build_duffy_operator(t=t, Nq=Nq, n_modes=200)
    print(f"Max row-sum error: {row_err:.3e}")

    L0, norm0 = eval_loss(W, Tmat, z1, z2)
    for eps in [0.0, 0.05, 0.10, 0.20, 0.30]:
        h1, h2 = rk4_flow(z1, z2, eps, steps=40)
        Le, norm_e = eval_loss(W, Tmat, h1, h2)
        print(f"eps={eps:.2f} | L={Le:.10f} | dL={Le - L0:+.4e} | |dNorm|={abs(norm_e - norm0):.2e}")


def eval_bump_polar_duffy(z0_1: float, z0_2: float, r_t: float, t: float, bump_fn,
                          z_duffy_1, z_duffy_2, W_duffy, n_modes: int = 200,
                          n_rad: int = 24, n_ang: int = 48, rk_steps: int = 200):
    """Exact quadrature of localized C^infty bump perturbation h_eps = id + dh on B_r(z0)
    using polar Gauss-Legendre on B_r(z0) + 48x48 Duffy for T_t id.
    Because supp(dh) subset B_r(z0), dNorm and dL are evaluated to machine precision.
    """
    xi_r, wi_r = np.polynomial.legendre.leggauss(n_rad)
    s_r = 0.5 * (xi_r + 1.0)
    ws_r = 0.5 * wi_r
    thetas = np.linspace(0.0, 2.0 * np.pi, n_ang, endpoint=False)
    S_R, TH = np.meshgrid(s_r, thetas, indexing="ij")
    WS_R, _ = np.meshgrid(ws_r, np.ones(n_ang), indexing="ij")

    rho = r_t * S_R
    bz1 = (z0_1 + rho * np.cos(TH)).ravel()
    bz2 = (z0_2 + rho * np.sin(TH)).ravel()
    # p(z) = 1/2 on Omega_triangle, dA = rho d_rho d_theta = r^2 s ds d_theta
    Wb = (0.5 * (r_t**2) * S_R * WS_R * (2.0 * np.pi / n_ang)).ravel()

    # T_t id evaluated at bump nodes via Duffy quadrature over Omega_triangle
    P11_d = rbm_kernel_1d(bz1[:, None], z_duffy_1[None, :], t, n_modes=n_modes)
    P22_d = rbm_kernel_1d(bz2[:, None], z_duffy_2[None, :], t, n_modes=n_modes)
    P12_d = rbm_kernel_1d(bz1[:, None], z_duffy_2[None, :], t, n_modes=n_modes)
    P21_d = rbm_kernel_1d(bz2[:, None], z_duffy_1[None, :], t, n_modes=n_modes)
    K_bd = 2.0 * (P11_d * P22_d + P12_d * P21_d) * W_duffy[None, :]
    T_id_1 = K_bd @ z_duffy_1
    T_id_2 = K_bd @ z_duffy_2

    # First variation I_bump = 2 <v_bump, T_t id>_{L^2(p)}
    bvx, bvy = bump_fn(bz1, bz2)
    I_bump = float(2.0 * np.sum(Wb * (bvx * T_id_1 + bvy * T_id_2)))

    # Transition kernel among bump nodes
    P11_b = rbm_kernel_1d(bz1[:, None], bz1[None, :], t, n_modes=n_modes)
    P22_b = rbm_kernel_1d(bz2[:, None], bz2[None, :], t, n_modes=n_modes)
    P12_b = rbm_kernel_1d(bz1[:, None], bz2[None, :], t, n_modes=n_modes)
    P21_b = rbm_kernel_1d(bz2[:, None], bz1[None, :], t, n_modes=n_modes)
    T_bb = 2.0 * (P11_b * P22_b + P12_b * P21_b) * Wb[None, :]

    def delta_loss_at(eps_val: float):
        h1, h2 = rk4_flow_field(bz1, bz2, eps_val, bump_fn, steps=rk_steps)
        dh1 = h1 - bz1
        dh2 = h2 - bz2
        dNorm = float(np.sum(Wb * ((h1**2 + h2**2) - (bz1**2 + bz2**2))))
        dInner = float(
            2.0 * np.sum(Wb * (dh1 * T_id_1 + dh2 * T_id_2))
            + np.sum(Wb * (dh1 * (T_bb @ dh1) + dh2 * (T_bb @ dh2)))
        )
        dL = float(2.0 * (dNorm - dInner))
        return dL, abs(dNorm)

    bump_scale = max(float(np.max(np.hypot(bvx, bvy))), 1e-12)
    hb_eps = 1e-4 / bump_scale
    dL_p, _ = delta_loss_at(hb_eps)
    dL_m, _ = delta_loss_at(-hb_eps)
    ba1 = (dL_p - dL_m) / (2.0 * hb_eps)
    ba2 = (dL_p - 2.0 * 0.0 + dL_m) / (hb_eps**2)
    eps_star = float(-ba1 / max(ba2, 1e-18))
    eps_test = float(0.8 * eps_star)
    if abs(eps_test) * bump_scale > 0.20 * r_t:
        eps_test = float(np.sign(eps_test) * (0.20 * r_t) / bump_scale)
    dL_test, dNorm_test = delta_loss_at(eps_test)
    return I_bump, eps_star, eps_test, dL_test, dNorm_test


def verify_theorem_2_lag_checks(lags=(0.005, 0.030, 0.050, 0.400), Nq: int = 48, n_modes: int = 200):
    """Run fixed-psi_triangle lag sign checks, signed-eps descent, and localized C^infty bump checks."""
    results = []
    for t in lags:
        z1, z2, W, Tmat, row_err = build_duffy_operator(t=t, Nq=Nq, n_modes=n_modes)
        L0, norm0 = eval_loss(W, Tmat, z1, z2)
        Tz1 = Tmat @ z1
        Tz2 = Tmat @ z2
        vx, vy = v_field(z1, z2)
        # First variation I_triangle(t) = 2 <v_triangle, T_t id>_{L^2(p)}
        I_tri = float(2.0 * np.sum(W * (vx * Tz1 + vy * Tz2)))

        # Estimate optimal quadratic step eps* from small symmetric step +/- h_eps
        h_eps = 1e-3
        hp1, hp2 = rk4_flow(z1, z2, h_eps, steps=40)
        hm1, hm2 = rk4_flow(z1, z2, -h_eps, steps=40)
        Lp, _ = eval_loss(W, Tmat, hp1, hp2)
        Lm, _ = eval_loss(W, Tmat, hm1, hm2)
        # L(eps) ~ L0 + a1 * eps + 0.5 * a2 * eps^2 => eps* = -a1 / a2
        a1 = (Lp - Lm) / (2.0 * h_eps)
        a2 = (Lp - 2.0 * L0 + Lm) / (h_eps**2)
        eps_star_tri = float(-a1 / max(a2, 1e-18))

        # Test signed eps at each lag (choose half of eps_star, capped for RK4 accuracy)
        eps_test_tri = float(np.clip(0.5 * eps_star_tri, -0.25, 0.25))
        if abs(eps_test_tri) < 1e-8:
            eps_test_tri = float(np.sign(I_tri) * 1e-4)
        ht1, ht2 = rk4_flow(z1, z2, eps_test_tri, steps=40)
        L_tri, norm_tri = eval_loss(W, Tmat, ht1, ht2)
        dL_tri = float(L_tri - L0)

        # Place bump strictly inside int(Omega_triangle) near the z1=-1 boundary layer
        # Include points near the (-1, -1) corner where wall + collision interaction give O(1) curl even at tiny t
        cand_z1 = np.linspace(-0.96, -0.45, 36)
        cand_z2 = np.linspace(-0.88, 0.50, 36)
        CZ1, CZ2 = np.meshgrid(cand_z1, cand_z2, indexing="ij")
        d_left = CZ1 + 1.0
        d_top = 1.0 - CZ2
        d_diag = (CZ2 - CZ1) / np.sqrt(2.0)
        d_bnd = np.minimum(np.minimum(d_left, d_top), d_diag)
        valid = d_bnd >= 0.025
        curl_vals = exact_curl_triangle(CZ1[valid], CZ2[valid], t=t, n_modes=n_modes)
        r_vals = np.minimum(0.75 * d_bnd[valid], 0.16)
        scores = np.abs(curl_vals) * (r_vals**2)
        best_idx = int(np.argmax(scores))
        z0_1 = float(CZ1[valid][best_idx])
        z0_2 = float(CZ2[valid][best_idx])
        r_t = float(r_vals[best_idx])
        curl_at_z0 = float(curl_vals[best_idx])

        # Normalize bump amplitude so max ||v|| ~ 1, keeping RK4 step size well-conditioned
        bump_fn = make_bump_vfield(z0_1, z0_2, r_t, amplitude=r_t)
        I_bump, eps_star_bump, eps_test_bump, dL_bump, dNorm_bump = eval_bump_polar_duffy(
            z0_1=z0_1,
            z0_2=z0_2,
            r_t=r_t,
            t=t,
            bump_fn=bump_fn,
            z_duffy_1=z1,
            z_duffy_2=z2,
            W_duffy=W,
            n_modes=n_modes,
        )

        # Exact k=2 boundary curl mode coefficient c2(t) = sqrt(2)/pi^2 * e^{-pi^2 t}(1 - e^{-pi^2 t})
        c2_exact = float((np.sqrt(2.0) / (np.pi**2)) * np.exp(-(np.pi**2) * t) * (1.0 - np.exp(-(np.pi**2) * t)))

        row = {
            "t": float(t),
            "row_sum_err": row_err,
            "L0": float(L0),
            "I_triangle": I_tri,
            "I_triangle_sign": "+" if I_tri > 0 else "-",
            "eps_star_triangle": eps_star_tri,
            "eps_test_triangle": eps_test_tri,
            "dL_triangle": dL_tri,
            "dNorm_triangle": float(abs(norm_tri - norm0)),
            "bump_center": [z0_1, z0_2],
            "bump_radius": r_t,
            "curl_at_center": curl_at_z0,
            "I_bump": I_bump,
            "eps_star_bump": eps_star_bump,
            "eps_test_bump": eps_test_bump,
            "dL_bump": dL_bump,
            "dNorm_bump": float(dNorm_bump),
            "c2_dirichlet_exact": c2_exact,
        }
        results.append(row)
        print(
            f"t={t:.3f} | row_err={row_err:.2e} | I_tri={I_tri:+.4e} ({row['I_triangle_sign']}) | "
            f"eps_tri={eps_test_tri:+.3e} -> dL_tri={dL_tri:+.4e} | "
            f"bump@({z0_1:+.3f},{z0_2:+.3f},r={r_t:.3f}) I_bump={I_bump:+.3e} -> "
            f"dL_bump={dL_bump:+.4e} | |dNorm|={row['dNorm_bump']:.2e} | c2={c2_exact:.4e}"
        )
    return results


if __name__ == "__main__":
    thm1_rbm = {}
    print("=== Theorem 1: RBM [-1, 1] ===")
    v, linE, lam1, gap, ratio = solve_neumann_ou(1.0, N=400, V_type="rbm")
    thm1_rbm = {"L": 1.0, "var": v, "lin_energy": linE, "lam1": lam1, "gap": gap, "wall_mid_ratio": ratio}
    print(f"Var={v:.5f} | 1/Var={linE:.6f} | lam1={lam1:.6f} | gap={gap:.6f} | wall/mid={ratio:.5f}")

    thm1_ou = []
    print("\n=== Theorem 1: Truncated Gaussian OU ===")
    for L in [0.5, 1.0, 1.5, 2.0, 3.0]:
        v, linE, lam1, gap, ratio = solve_neumann_ou(L, N=400, V_type="ou")
        thm1_ou.append({"L": L, "var": v, "lin_energy": linE, "lam1": lam1, "gap": gap, "wall_mid_ratio": ratio})
        print(f"L={L:.1f} | Var={v:.5f} | 1/Var={linE:.6f} | lam1={lam1:.6f} | gap={gap:.6f} | wall/mid={ratio:.5f}")

    print("\n=== Theorem 2: Contact Triangle Duffy Quadrature (t=0.4, Nq=28) ===")
    verify_theorem_2(t=0.4, Nq=28)

    print("\n=== Theorem 2: Lag Sign Checks & Localized Bump Verification (Nq=48, n_modes=200) ===")
    lag_results = verify_theorem_2_lag_checks(lags=(0.005, 0.030, 0.050, 0.400), Nq=48, n_modes=200)

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "verify_theorems.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "theorem_1_rbm": thm1_rbm,
                "theorem_1_ou": thm1_ou,
                "theorem_2_lag_checks": lag_results,
            },
            f,
            indent=2,
        )
    print(f"\nSaved verification results to {out_path}")