"""Generate publication-grade figures (PDF + PNG) for paper/figures/.

Produces:
- fig1_neumann_wall.pdf      (Theorem 1: Neumann boundary wall collapse & energy gap)
- fig2_helmholtz_curl.pdf    (Theorem 2: Contact triangle curl flow & strict descent)
- fig3_latent_embeddings.pdf (Theorem 3: Learned latent embeddings, requires results/embeddings.npz)
- fig4_fjm_trace.pdf         (Theorem 4: Empirical FJM rigidity trace, requires results/benchmark_results.json)
"""

from __future__ import annotations

import argparse
import json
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
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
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
    # Solve P1 FEM on [-1, 1] for Truncated Gaussian OU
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
    # Normalize under M to unit variance
    phi1 = phi1 / np.sqrt(float(phi1 @ (M @ phi1)))

    var_z, _, _, _, _ = solve_neumann_ou(L, N=N, V_type="ou")
    z_tilde = xs / np.sqrt(var_z)

    # Sweep L (matching verify_theorems.py N=400)
    Ls = np.linspace(0.5, 3.0, 16)
    gaps = []
    slopes = []
    for width in Ls:
        _, _, _, gap, slope_ratio = solve_neumann_ou(float(width), N=400, V_type="ou")
        gaps.append(gap)
        slopes.append(slope_ratio)

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3))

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


def make_fig2_helmholtz_curl(out_dir: Path) -> None:
    """Left: divergence-free vector field v = grad^perp psi on contact triangle.
    Right: Alignment loss delta Delta L_t(eps) < 0 via Duffy quadrature.
    """
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))

    # Left panel: vector field on Omega_triangle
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
    ax.set_title(r"Area-Preserving Curl Flow $v = \nabla^\perp \psi$ on $\Omega_\triangle$")
    fig.colorbar(q, ax=ax, fraction=0.046, pad=0.04, label=r"$\|v(z)\|_2$")

    # Right panel: Duffy quadrature curve Delta L_t(eps)
    t = 0.4
    Nq = 28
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
    ax.axhline(0.0, color="#555555", ls="--", lw=1.2)
    ax.plot(eps_grid, dLs, "-o", ms=4, color="#d62728", lw=2.0)
    ax.fill_between(eps_grid, dLs, 0.0, where=np.array(dLs) < 0, color="#d62728", alpha=0.12)
    ax.set_xlabel(r"Flow time $\varepsilon$")
    ax.set_ylabel(r"$\Delta \mathcal{L}_t(h_\varepsilon) \times 10^4$")
    ax.set_title(r"Exact Measure-Preserving Loss Descent ($t=0.4$)")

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
        ("aijepa_ego_h", "AI-JEPA (Ours, ego)"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.4))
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
                ax.set_title(col_title)
            if c == 0:
                ax.set_ylabel(dom_title, fontsize=10, fontweight="bold")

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

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3))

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
    make_fig2_helmholtz_curl(out_dir)
    make_fig3_latent_embeddings(results_dir, out_dir)
    make_fig4_fjm_trace(results_dir, out_dir)


if __name__ == "__main__":
    main()
