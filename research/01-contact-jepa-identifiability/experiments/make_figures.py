"""Generate publication-grade figures (PDF + PNG) for paper/figures/.

Produces:
- fig1_neumann_wall.pdf      (Theorem 1: Neumann boundary wall collapse & energy gap)
- fig2_helmholtz_curl.pdf    (Theorem 2: Contact triangle curl flow, t=0.4 descent, & lag sign flip / c_2(t) > 0)
- fig3_latent_embeddings.pdf (Theorem 3: Learned latent embeddings incl. LeWorldModel)
- fig4_fjm_trace.pdf         (Theorem 4: Empirical FJM rigidity trace)
- fig5_tworoom_planning.pdf  (R4 Gate: Two-Room representation & cross-room planning across State vs Pixels)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg

from verify_theorems import rbm_kernel_1d, rk4_flow, solve_neumann_ou, v_field


def set_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=200)
    plt.close(fig)
    print(f"Saved {out_dir / f'{stem}.pdf'}")


def make_fig1_neumann_wall(out_dir: Path) -> None:
    """Left: phi_1(z) vs whitened linear z on [-1, 1] (OU). Right: gap vs width L."""
    L = 1.0
    N = 400
    xs = np.linspace(-L, L, N + 1)
    h = xs[1] - xs[0]
    mids = 0.5 * (xs[:-1] + xs[1:])
    w_mid = np.exp(-0.5 * mids**2)
    p_mid = w_mid / (np.sum(w_mid) * h)

    K = np.zeros((N + 1, N + 1))
    M = np.zeros((N + 1, N + 1))
    for i in range(N):
        pi = p_mid[i]
        K[i : i + 2, i : i + 2] += (pi / h) * np.array([[1.0, -1.0], [-1.0, 1.0]])
        M[i : i + 2, i : i + 2] += (pi * h / 6.0) * np.array([[2.0, 1.0], [1.0, 2.0]])

    _, evecs = linalg.eigh(K, M)
    phi1 = evecs[:, 1]
    if phi1[-1] < 0:
        phi1 = -phi1
    phi1 = phi1 / np.sqrt(float(phi1 @ (M @ phi1)))

    var_z, _, _, _, _ = solve_neumann_ou(L, N=N, V_type="ou")
    z_tilde = xs / np.sqrt(var_z)

    Ls = np.linspace(0.5, 3.0, 16)
    gaps = []
    slopes = []
    for width in Ls:
        _, _, _, gap, slope_ratio = solve_neumann_ou(float(width), N=400, V_type="ou")
        gaps.append(gap)
        slopes.append(slope_ratio)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))

    ax = axes[0]
    ax.plot(xs, z_tilde, "--", color="#555555", lw=1.8, label=r"Linear $\tilde{z}$ ($\tilde{z}'(\pm L) \neq 0$)")
    ax.plot(xs, phi1, color="#1f77b4", lw=2.2, label=r"Optimal $\phi_1$ ($\phi_1'(\pm L) = 0$)")
    ax.axvline(-1.0, color="#d62728", ls=":", lw=1.2, alpha=0.8)
    ax.axvline(1.0, color="#d62728", ls=":", lw=1.2, alpha=0.8)
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-2.10, 2.45)
    ax.set_xlabel(r"Physical coordinate $z \in [-1, 1]$")
    ax.set_ylabel("Whitened representation")
    ax.set_title("Neumann Boundary Collapse (Truncated OU)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.06, 0.99), fontsize=8.0, handlelength=1.8)

    ax = axes[1]
    color1 = "#1f77b4"
    color2 = "#d62728"
    ax.semilogy(Ls, gaps, "-o", ms=4, color=color1, lw=2.0, label=r"Energy gap $1/\mathrm{Var}(z) - \lambda_1$")
    ax.set_xlabel(r"Domain half-width $L$")
    ax.set_ylabel(r"Strict energy gap (log scale)", color=color1)
    ax.tick_params(axis="y", labelcolor=color1)
    ax.set_title("Strict Suboptimality Across Domain Widths")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(Ls, slopes, "--s", ms=4, color=color2, lw=1.6, label="Wall / center slope ratio")
    ax2.set_ylabel("Wall / center slope", color=color2)
    ax2.tick_params(axis="y", labelcolor=color2)
    ax2.set_ylim(0, 0.03)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="upper right")

    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_neumann_wall")


def make_fig2_helmholtz_curl(results_dir: Path, out_dir: Path) -> None:
    """3-panel Theorem 2 figure:
    Left:   divergence-free vector field v_triangle = grad^perp psi_triangle on Omega_triangle.
    Middle: exact measure-preserving loss descent Delta L_t(h_eps) at t = 0.400.
    Right:  I_triangle(t) sign flip across t in [0.005, 0.4] vs. non-cancelling c_2(t) > 0
            and signed localized-bump descent Delta L_t < 0 at t in {0.005, 0.030, 0.050, 0.400}.
    """
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.45))

    # --- Left panel: curl flow ---
    ax = axes[0]
    g = np.linspace(-0.95, 0.95, 19)
    Z1, Z2 = np.meshgrid(g, g)
    mask = Z2 > Z1 + 0.04
    vx, vy = v_field(Z1, Z2)
    speed = np.hypot(vx, vy)
    ax.plot([-1, -1, 1, -1], [-1, 1, 1, -1], color="#222222", lw=2.0)
    ax.fill([-1, -1, 1], [-1, 1, 1], color="#f5f7fa", zorder=0)
    q = ax.quiver(
        Z1[mask],
        Z2[mask],
        vx[mask],
        vy[mask],
        speed[mask],
        cmap="viridis",
        scale=1.8,
        width=0.006,
    )
    ax.set_aspect("equal")
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_xlabel(r"$z_1$")
    ax.set_ylabel(r"$z_2$")
    ax.set_title(r"Curl Flow $v_\triangle = \nabla^\perp \psi_\triangle$")
    fig.colorbar(q, ax=ax, fraction=0.046, pad=0.04, label=r"$\|v(z)\|_2$")

    # --- Middle panel: Duffy quadrature descent at t = 0.4 ---
    def _fast_rbm_T(z1_v: np.ndarray, z2_v: np.ndarray, W_v: np.ndarray, tc: float, n_modes: int = 200) -> np.ndarray:
        j = np.arange(1, n_modes + 1, dtype=np.float64)[None, :]  # (1, M)
        lam = (j * np.pi / 2.0) ** 2
        w_exp = np.exp(-lam * tc)  # (1, M)
        phi1 = np.cos(0.5 * (z1_v[:, None] + 1.0) * (j * np.pi))  # (N, M)
        phi2 = np.cos(0.5 * (z2_v[:, None] + 1.0) * (j * np.pi))  # (N, M)
        P11 = 0.5 + (phi1 * w_exp) @ phi1.T
        P22 = 0.5 + (phi2 * w_exp) @ phi2.T
        P12 = 0.5 + (phi1 * w_exp) @ phi2.T
        P21 = P12.T
        return 2.0 * (P11 * P22 + P12 * P21) * W_v[None, :]

    t = 0.4
    Nq = 48
    xi, wi = np.polynomial.legendre.leggauss(Nq)
    u, wu = 0.5 * (xi + 1.0), 0.5 * wi
    U, V = np.meshgrid(u, u, indexing="ij")
    WU, WV = np.meshgrid(wu, wu, indexing="ij")
    z2 = (-1.0 + 2.0 * U).ravel()
    z1 = (-1.0 + 2.0 * U * V).ravel()
    W = (2.0 * U * WU * WV).ravel()

    Tmat = _fast_rbm_T(z1, z2, W, t, n_modes=200)

    norm0 = np.sum(W * (z1**2 + z2**2))
    L0 = 2.0 * (norm0 - np.sum(W * (z1 * (Tmat @ z1) + z2 * (Tmat @ z2))))

    eps_grid = np.linspace(0.0, 0.35, 15)
    dLs = []
    for eps in eps_grid:
        h1, h2 = rk4_flow(z1, z2, float(eps), steps=40)
        norm_e = np.sum(W * (h1**2 + h2**2))
        Le = 2.0 * (norm_e - np.sum(W * (h1 * (Tmat @ h1) + h2 * (Tmat @ h2))))
        dLs.append((Le - L0) * 1e4)

    ax = axes[1]
    ax.axhline(0.0, color="#555555", ls="--", lw=1.1)
    ax.plot(eps_grid, dLs, "-o", ms=3.8, color="#d62728", lw=2.0)
    ax.fill_between(eps_grid, dLs, 0.0, where=np.array(dLs) < 0, color="#d62728", alpha=0.12)
    ax.set_xlabel(r"Flow time $\varepsilon$")
    ax.set_ylabel(r"$\Delta \mathcal{L}_t(h_\varepsilon) \times 10^4$")
    ax.set_title(r"Loss Descent at $t=0.400$ ($\psi_\triangle$)")

    # --- Right panel: I_triangle(t) sign flip & strict c_2(t) > 0 across lags ---
    ax = axes[2]
    v1_0, v2_0 = v_field(z1, z2)
    t_curve = np.geomspace(0.004, 0.45, 25)
    I_curve = []
    for tc in t_curve:
        Tm = _fast_rbm_T(z1, z2, W, float(tc), n_modes=200)
        Fz1 = Tm @ z1
        Fz2 = Tm @ z2
        I_val = 2.0 * float(np.sum(W * (v1_0 * Fz1 + v2_0 * Fz2)))
        I_curve.append(I_val)
    I_curve_arr = np.array(I_curve)
    c2_curve = (math.sqrt(2.0) / (math.pi ** 2)) * np.exp(-(math.pi ** 2) * t_curve) * (
        1.0 - np.exp(-(math.pi ** 2) * t_curve)
    )

    ax.axhline(0.0, color="#666666", ls=":", lw=1.1)
    l1 = ax.plot(t_curve, I_curve_arr, "-", color="#1f77b4", lw=2.0, label=r"$I_\triangle(t)$ (flips sign)")
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1e-8)
    ax.set_xlabel(r"Lag $t$ (log scale)")
    ax.set_ylabel(r"First variation $I_\triangle(t)$", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")

    # Overlay exact check lags from verify_theorems.json if present
    vpath = results_dir / "verify_theorems.json"
    if vpath.exists():
        with open(vpath, "r", encoding="utf-8") as f:
            vdata = json.load(f)
        checks = vdata.get("theorem_2_lag_checks", [])
        ts_chk = [row["t"] for row in checks]
        Is_chk = [row["I_triangle"] for row in checks]
        neg_m = [val < 0 for val in Is_chk]
        for ti, Ii, is_neg in zip(ts_chk, Is_chk, neg_m):
            ax.plot(
                ti,
                Ii,
                "v" if is_neg else "^",
                ms=6.0,
                color="#d62728" if is_neg else "#2ca02c",
                zorder=5,
            )

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(
        t_curve,
        c2_curve * 100.0,
        "--",
        color="#ff7f0e",
        lw=1.8,
        label=r"$c_2(t)\times 10^2 > 0$ ($\forall t>0$)",
    )
    ax2.set_ylabel(r"Boundary mode $c_2(t) \times 10^2$", color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")
    ax2.set_ylim(0.0, max(c2_curve * 100.0) * 1.25)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, frameon=False, loc="upper left", fontsize=7.8)
    ax.set_title(r"Lag Sign Flip vs. Mode $c_2(t)>0$")

    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_helmholtz_curl")


def make_fig3_latent_embeddings(results_dir: Path, out_dir: Path) -> None:
    emb_path = results_dir / "embeddings.npz"
    if not emb_path.exists():
        print(f"Skipping fig3_latent_embeddings (missing {emb_path}; run train_aijepa.py first)")
        return

    data = np.load(emb_path)
    domains = [("triangle", "Contact Triangle"), ("lroom", "Non-Convex L-Room")]
    cols = [
        ("z", "Ground Truth $z$"),
        ("lejepa_h", "LeJEPA (SIGReg)"),
        ("whiten_h", "Whiten JEPA"),
        ("lewm_h", "LeWorldModel"),
        ("aijepa_ego_h", "AI-JEPA (Ours, ego)"),
    ]
    # Keep backward compatibility if an older embeddings.npz lacks lewm_h
    cols = [c for c in cols if c[0] == "z" or f"triangle_{c[0]}" in data]

    fig, axes = plt.subplots(2, len(cols), figsize=(2.65 * len(cols) + 0.5, 5.2))
    for r, (dom_key, dom_title) in enumerate(domains):
        z = data[f"{dom_key}_z"]
        colors = z[:, 0] + z[:, 1]
        for c, (suffix, col_title) in enumerate(cols):
            ax = axes[r, c]
            pts = z if suffix == "z" else data[f"{dom_key}_{suffix}"]
            ax.scatter(pts[:, 0], pts[:, 1], c=colors, cmap="plasma", s=5, alpha=0.75, rasterized=True)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_title, fontsize=10.0)
            if c == 0:
                ax.set_ylabel(dom_title, fontsize=10.0, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, out_dir, "fig3_latent_embeddings")


def make_fig4_fjm_trace(results_dir: Path, out_dir: Path) -> None:
    res_path = results_dir / "benchmark_results.json"
    if not res_path.exists():
        print(f"Skipping fig4_fjm_trace (missing {res_path}; run train_aijepa.py first)")
        return

    with open(res_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    trace = payload.get("fjm_trace", [])
    if not trace:
        print("Skipping fig4_fjm_trace (empty fjm_trace in benchmark_results.json)")
        return

    steps = [row["step"] for row in trace]
    eps_iso2 = [row["eps_iso2"] for row in trace]
    grad_err = [row["grad_err"] for row in trace]
    map_err = [row["map_err"] for row in trace]
    fjm_ratio = [row["fjm_ratio"] for row in trace]

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))

    ax = axes[0]
    ax.semilogy(steps, eps_iso2, "-o", lw=2.0, label=r"Local isometry $\varepsilon_{\mathrm{iso}}^2$")
    ax.semilogy(steps, grad_err, "-s", lw=2.0, label=r"Global gradient $\mathbb{E}\|J - Q\|_F^2$")
    ax.semilogy(steps, map_err, "-^", lw=2.0, label=r"Global map $\mathbb{E}\|h - (Qz + b)\|_2^2$")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Error (log scale)")
    ax.set_title("Finite-Step Stability Decay (Theorem 4)")
    ax.legend(frameon=False)

    ax = axes[1]
    ax.plot(steps, fjm_ratio, "-D", color="#2ca02c", lw=2.0, ms=5)
    ax.axhline(1.0, color="#555555", ls="--", lw=1.2)
    ax.set_xlabel("Training step")
    ax.set_ylabel(r"Empirical FJM ratio $\mathbb{E}\|J-Q\|_F^2 / \varepsilon_{\mathrm{iso}}^2$")
    ax.set_title("Bounded FJM Rigidity Constant")
    ax.set_ylim(0.8, max(2.0, max(fjm_ratio) * 1.15))

    fig.tight_layout()
    save_fig(fig, out_dir, "fig4_fjm_trace")


def make_fig5_tworoom_planning(results_dir: Path, out_dir: Path) -> None:
    """2-panel R4 Two-Room Planning Gate summary across State (Ego) and Pixels (Ego)."""
    tr_path = results_dir / "tworoom_planning.json"
    if not tr_path.exists():
        print(f"Skipping fig5_tworoom_planning (missing {tr_path}; run tworoom_planning.py first)")
        return

    with open(tr_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    regimes = data["regimes"]
    reg_keys = ["state_ego", "pixel_ego"]
    reg_labels = ["State + Nuisance (Ego)", "64x64 Pixels (Ego)"]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.65))

    # --- Left panel: Scaled Orth R^2 vs Unit Orth R^2 ---
    ax = axes[0]
    x = np.arange(len(reg_keys))
    w = 0.19

    lewm_sc = [regimes[k]["lewm"]["repr"]["scaled_orth_r2_mean"] for k in reg_keys]
    lewm_sc_std = [regimes[k]["lewm"]["repr"]["scaled_orth_r2_std"] for k in reg_keys]
    lewm_un = [regimes[k]["lewm"]["repr"]["orth_r2_mean"] for k in reg_keys]
    lewm_un_std = [regimes[k]["lewm"]["repr"]["orth_r2_std"] for k in reg_keys]

    ai_sc = [regimes[k]["aijepa"]["repr"]["scaled_orth_r2_mean"] for k in reg_keys]
    ai_sc_std = [regimes[k]["aijepa"]["repr"]["scaled_orth_r2_std"] for k in reg_keys]
    ai_un = [regimes[k]["aijepa"]["repr"]["orth_r2_mean"] for k in reg_keys]
    ai_un_std = [regimes[k]["aijepa"]["repr"]["orth_r2_std"] for k in reg_keys]

    b1 = ax.bar(x - 1.5 * w, lewm_sc, w, yerr=lewm_sc_std, capsize=2.5, color="#8da0cb", label=r"LeWM (Scaled Orth $R^2$)")
    b2 = ax.bar(x - 0.5 * w, lewm_un, w, yerr=lewm_un_std, capsize=2.5, color="#8da0cb", alpha=0.45, hatch="//", edgecolor="#4c5f8a", label=r"LeWM (Unit Orth $R^2$)")
    b3 = ax.bar(x + 0.5 * w, ai_sc, w, yerr=ai_sc_std, capsize=2.5, color="#1b9e77", label=r"AI-JEPA (Scaled Orth $R^2$)")
    b4 = ax.bar(x + 1.5 * w, ai_un, w, yerr=ai_un_std, capsize=2.5, color="#1b9e77", alpha=0.60, hatch="//", edgecolor="#0d5e46", label=r"AI-JEPA (Unit Orth $R^2$)")

    ax.axhline(0.0, color="#333333", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(reg_labels)
    ax.set_ylim(-0.88, 1.22)
    ax.set_ylabel(r"Geometric recovery $R^2$")
    ax.set_title(r"Two-Room Representation Geometry ($\Omega_{\mathrm{2R}}$)")
    ax.legend(frameon=False, loc="lower right", fontsize=7.6, ncol=1)

    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            val = bar.get_height()
            va = "bottom" if val >= 0 else "top"
            offset = 0.03 if val >= 0 else -0.04
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + offset,
                f"{val:.2f}",
                ha="center",
                va=va,
                fontsize=7.3,
            )

    # --- Right panel: Cross-Room Planning Success Rate ---
    ax = axes[1]
    w2 = 0.30
    lewm_succ = [regimes[k]["lewm"]["planning"]["cross_room"]["success_rate_mean"] for k in reg_keys]
    lewm_succ_std = [regimes[k]["lewm"]["planning"]["cross_room"]["success_rate_std"] for k in reg_keys]
    ai_succ = [regimes[k]["aijepa"]["planning"]["cross_room"]["success_rate_mean"] for k in reg_keys]
    ai_succ_std = [regimes[k]["aijepa"]["planning"]["cross_room"]["success_rate_std"] for k in reg_keys]

    lewm_dist = [regimes[k]["lewm"]["planning"]["cross_room"]["final_dist_mean"] for k in reg_keys]
    ai_dist = [regimes[k]["aijepa"]["planning"]["cross_room"]["final_dist_mean"] for k in reg_keys]

    r1 = ax.bar(x - w2 / 2, lewm_succ, w2, yerr=lewm_succ_std, capsize=3.5, color="#8da0cb", label="LeWorldModel")
    r2 = ax.bar(x + w2 / 2, ai_succ, w2, yerr=ai_succ_std, capsize=3.5, color="#1b9e77", label="AI-JEPA (Ours)")

    ax.set_xticks(x)
    ax.set_xticklabels(reg_labels)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Cross-room CEM success rate")
    verdict = data["decision_gate"]["verdict"]
    ax.set_title(f"Closed-Loop Two-Room MPC/CEM (Gate: {verdict})")
    ax.legend(frameon=False, loc="upper right", fontsize=8.2)

    for idx, bar in enumerate(r1):
        val = bar.get_height()
        err = lewm_succ_std[idx]
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + err + 0.025,
            f"{val:.2f}\n(d={lewm_dist[idx]:.2f})",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    for idx, bar in enumerate(r2):
        val = bar.get_height()
        err = ai_succ_std[idx]
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + err + 0.025,
            f"{val:.2f}\n(d={ai_dist[idx]:.2f})",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    fig.tight_layout()
    save_fig(fig, out_dir, "fig5_tworoom_planning")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication figures into paper/figures/.")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--out-dir", type=str, default="../paper/figures")
    args = parser.parse_args()

    set_pub_style()
    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    make_fig1_neumann_wall(out_dir)
    make_fig2_helmholtz_curl(results_dir, out_dir)
    make_fig3_latent_embeddings(results_dir, out_dir)
    make_fig4_fjm_trace(results_dir, out_dir)
    make_fig5_tworoom_planning(results_dir, out_dir)


if __name__ == "__main__":
    main()
