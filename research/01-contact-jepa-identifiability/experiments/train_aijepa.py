"""Multi-seed PyTorch neural benchmark for Theorems 3 & 4 (AI-JEPA vs. Passive JEPAs).

Reproduces:
- Table 3: Multi-seed nonlinear neural benchmark on the 2-Particle Contact Triangle
  and Non-Convex L-Room with 2D i.i.d. Gaussian observation nuisance.
- Table 4: Empirical FJM geometric rigidity trace along training on Contact Triangle.
- Optional ablations (--ablations): unconstrained B(h) without O(d) orthogonality
  and MSE vs. Huber velocity loss.

Outputs:
- experiments/results/benchmark_results.json
- experiments/results/embeddings.npz (for publication figure generation)
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Domains & Contact Projections
# ---------------------------------------------------------------------------

def sample_domain(domain: str, n: int, device: torch.device, margin: float = 0.0) -> torch.Tensor:
    """Uniformly sample n points from Omega_triangle or Omega_L."""
    pts: List[torch.Tensor] = []
    collected = 0
    while collected < n:
        batch = (torch.rand(n * 2, 2, device=device) * 2.0 - 1.0)
        if domain == "triangle":
            mask = (
                (batch[:, 0] >= -1.0 + margin)
                & (batch[:, 1] <= 1.0 - margin)
                & (batch[:, 1] - batch[:, 0] >= math.sqrt(2.0) * margin)
            )
        elif domain == "lroom":
            # [-1, 1]^2 \ (0, 1]^2
            in_box = (
                (batch[:, 0] >= -1.0 + margin)
                & (batch[:, 0] <= 1.0 - margin)
                & (batch[:, 1] >= -1.0 + margin)
                & (batch[:, 1] <= 1.0 - margin)
            )
            in_cutout = (batch[:, 0] > -margin) & (batch[:, 1] > -margin)
            mask = in_box & (~in_cutout)
        else:
            raise ValueError(f"Unknown domain: {domain}")
        valid = batch[mask]
        pts.append(valid)
        collected += valid.shape[0]
    return torch.cat(pts, dim=0)[:n]


def project_domain(z: torch.Tensor, domain: str) -> torch.Tensor:
    """Exact Euclidean projection Pi_Omega onto the bounded contact domain."""
    if domain == "triangle":
        # Project onto {-1 <= z1 <= z2 <= 1}
        z1 = z[:, 0].clamp(-1.0, 1.0)
        z2 = z[:, 1].clamp(-1.0, 1.0)
        viol = z1 > z2
        mid = 0.5 * (z1 + z2)
        z1 = torch.where(viol, mid, z1).clamp(-1.0, 1.0)
        z2 = torch.where(viol, mid, z2).clamp(-1.0, 1.0)
        return torch.stack([z1, z2], dim=-1)
    elif domain == "lroom":
        # Project onto [-1, 1]^2 \ (0, 1]^2
        x = z[:, 0].clamp(-1.0, 1.0)
        y = z[:, 1].clamp(-1.0, 1.0)
        in_cutout = (x > 0.0) & (y > 0.0)
        # Project to whichever cutout wall (x=0 or y=0) is closer
        proj_x = torch.where(in_cutout & (x <= y), torch.zeros_like(x), x)
        proj_y = torch.where(in_cutout & (y < x), torch.zeros_like(y), y)
        return torch.stack([proj_x, proj_y], dim=-1)
    else:
        raise ValueError(f"Unknown domain: {domain}")


def distance_to_boundary(z: torch.Tensor, domain: str) -> torch.Tensor:
    """Euclidean distance to the nearest contact wall."""
    if domain == "triangle":
        d_left = z[:, 0] + 1.0
        d_top = 1.0 - z[:, 1]
        d_diag = (z[:, 1] - z[:, 0]) / math.sqrt(2.0)
        return torch.minimum(torch.minimum(d_left, d_top), d_diag)
    elif domain == "lroom":
        d_outer = torch.minimum(
            torch.minimum(z[:, 0] + 1.0, 1.0 - z[:, 0]),
            torch.minimum(z[:, 1] + 1.0, 1.0 - z[:, 1]),
        )
        # Distance to cutout walls (x=0 for y>=0, y=0 for x>=0)
        d_cut_x = torch.where(z[:, 1] >= 0.0, (-z[:, 0]).clamp(min=0.0), torch.full_like(z[:, 0], 2.0))
        d_cut_y = torch.where(z[:, 0] >= 0.0, (-z[:, 1]).clamp(min=0.0), torch.full_like(z[:, 1], 2.0))
        d_corner = torch.sqrt(z[:, 0].clamp(max=0.0) ** 2 + z[:, 1].clamp(max=0.0) ** 2)
        d_cut = torch.minimum(torch.minimum(d_cut_x, d_cut_y), d_corner)
        return torch.minimum(d_outer, d_cut)
    else:
        raise ValueError(f"Unknown domain: {domain}")


# ---------------------------------------------------------------------------
# Nonlinear Observation Rendering g(z, u) & Controlled Dynamics
# ---------------------------------------------------------------------------

class NonlinearRenderer:
    """C^2 injective nonlinear warp (radial swirl + sinusoidal/quadratic shear)
    orthogonally mixed with 2D i.i.d. Gaussian nuisance into R^4.
    """

    def __init__(self, device: torch.device, seed: int = 0):
        gen = torch.Generator(device="cpu").manual_seed(seed + 1337)
        mat = torch.randn(4, 4, generator=gen)
        q, _ = torch.linalg.qr(mat)
        self.W = q.to(device)

    def __call__(self, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        r2 = (z[:, 0] ** 2 + z[:, 1] ** 2)
        angle = 0.45 * torch.tanh(r2)
        c, s = torch.cos(angle), torch.sin(angle)
        swirl_x = c * z[:, 0] - s * z[:, 1]
        swirl_y = s * z[:, 0] + c * z[:, 1]
        # Invertible triangular shear (exact C^2 diffeomorphism on R^2)
        w1 = swirl_x + 0.25 * torch.sin(1.5 * swirl_y)
        w2 = swirl_y + 0.20 * (w1 ** 2) - 0.15 * torch.cos(w1)
        obs = torch.cat([w1.unsqueeze(-1), w2.unsqueeze(-1), u], dim=-1)
        return obs @ self.W.T


def smooth_drift(z: torch.Tensor) -> torch.Tensor:
    """Mild state-dependent physical drift m(z)."""
    m1 = -0.35 * z[:, 0] + 0.20 * torch.sin(z[:, 1])
    m2 = -0.35 * z[:, 1] - 0.20 * torch.cos(z[:, 0])
    return torch.stack([m1, m2], dim=-1)


def ego_rotation(z: torch.Tensor, egocentric: bool) -> torch.Tensor:
    """State-dependent action frame R(z) in SO(2) (or I_2 if allocentric)."""
    if not egocentric:
        eye = torch.eye(2, device=z.device, dtype=z.dtype)
        return eye.unsqueeze(0).expand(z.shape[0], 2, 2)
    theta = 0.8 * z[:, 0] - 0.6 * z[:, 1]
    c, s = torch.cos(theta), torch.sin(theta)
    row0 = torch.stack([c, -s], dim=-1)
    row1 = torch.stack([s, c], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def sample_transitions(
    domain: str,
    batch_size: int,
    delta: float,
    egocentric: bool,
    renderer: NonlinearRenderer,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    z0 = sample_domain(domain, batch_size, device)
    a = torch.randn(batch_size, 2, device=device)
    R = ego_rotation(z0, egocentric=egocentric)
    vel = smooth_drift(z0) + torch.bmm(R, a.unsqueeze(-1)).squeeze(-1)
    z1 = project_domain(z0 + delta * vel, domain)

    u0 = torch.randn(batch_size, 2, device=device)
    u1 = torch.randn(batch_size, 2, device=device)
    x0 = renderer(z0, u0)
    x1 = renderer(z1, u1)
    return {"z0": z0, "z1": z1, "a": a, "R": R, "u0": u0, "u1": u1, "x0": x0, "x1": x1}


# ---------------------------------------------------------------------------
# Models & Losses
# ---------------------------------------------------------------------------

class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int = 4, hidden: int = 128, out_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AIJEPAModel(nn.Module):
    """Action-Isometric JEPA with orthogonal action frame B(h) in O(2)."""

    def __init__(self, egocentric: bool = True, orthogonal_B: bool = True, hidden: int = 128):
        super().__init__()
        self.encoder = MLPEncoder(4, hidden, 2)
        self.drift_head = nn.Sequential(
            nn.Linear(2, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )
        self.egocentric = egocentric
        self.orthogonal_B = orthogonal_B

        if orthogonal_B:
            if egocentric:
                self.angle_head = nn.Sequential(
                    nn.Linear(2, 64),
                    nn.SiLU(),
                    nn.Linear(64, 1),
                )
            else:
                self.theta = nn.Parameter(torch.zeros(1))
        else:
            if egocentric:
                self.B_head = nn.Sequential(
                    nn.Linear(2, 64),
                    nn.SiLU(),
                    nn.Linear(64, 4),
                )
            else:
                self.B_mat = nn.Parameter(torch.eye(2))

    def get_B(self, h: torch.Tensor) -> torch.Tensor:
        bsz = h.shape[0]
        if self.orthogonal_B:
            if self.egocentric:
                th = self.angle_head(h).squeeze(-1)
            else:
                th = self.theta.expand(bsz)
            c, s = torch.cos(th), torch.sin(th)
            row0 = torch.stack([c, -s], dim=-1)
            row1 = torch.stack([s, c], dim=-1)
            return torch.stack([row0, row1], dim=-2)
        else:
            if self.egocentric:
                return self.B_head(h).view(bsz, 2, 2)
            else:
                return self.B_mat.unsqueeze(0).expand(bsz, 2, 2)

    def forward_loss(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        a: torch.Tensor,
        delta: float,
        huber_tau: float = 1.0,
        use_huber: bool = True,
    ) -> torch.Tensor:
        h0 = self.encoder(x0)
        h1 = self.encoder(x1)
        vel_obs = (h1 - h0) / delta
        B = self.get_B(h0)
        vel_pred = self.drift_head(h0) + torch.bmm(B, a.unsqueeze(-1)).squeeze(-1)
        if use_huber:
            return F.huber_loss(vel_pred, vel_obs, delta=huber_tau, reduction="mean")
        return F.mse_loss(vel_pred, vel_obs, reduction="mean")


class LeWorldModel(nn.Module):
    """Action-conditioned LeWorldModel baseline: encoder + 2-layer SiLU residual predictor + SIGReg."""

    def __init__(self, in_dim: int = 4, hidden: int = 128, out_dim: int = 2, act_dim: int = 2):
        super().__init__()
        self.encoder = MLPEncoder(in_dim, hidden, out_dim)
        self.predictor = nn.Sequential(
            nn.Linear(out_dim + act_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward_loss(self, x0: torch.Tensor, x1: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        h0 = self.encoder(x0)
        h1 = self.encoder(x1)
        h1_pred = h0 + self.predictor(torch.cat([h0, a], dim=-1))
        loss_pred = F.mse_loss(h1_pred, h1)
        loss_reg = 0.5 * 0.5 * (sigreg_loss(h0) + sigreg_loss(h1))
        return loss_pred + loss_reg


def sigreg_loss(h: torch.Tensor, n_slices: int = 32) -> torch.Tensor:
    """Sliced Isotropic Gaussian Regularizer (Epps-Pulley CF matching to N(0, I_2))."""
    device = h.device
    dirs = torch.randn(n_slices, h.shape[-1], device=device)
    dirs = F.normalize(dirs, dim=-1)
    proj = h @ dirs.T  # (B, S)

    t_grid = torch.linspace(-3.0, 3.0, 17, device=device)  # (T,)
    # (B, S, T)
    phases = proj.unsqueeze(-1) * t_grid.view(1, 1, -1)
    cos_mean = torch.cos(phases).mean(dim=0)
    sin_mean = torch.sin(phases).mean(dim=0)
    target_cf = torch.exp(-0.5 * (t_grid ** 2)).view(1, -1)
    weights = torch.exp(-0.5 * (t_grid ** 2)).view(1, -1)
    loss = ((cos_mean - target_cf) ** 2 + sin_mean ** 2) * weights
    return loss.mean()


def whiten_loss(h: torch.Tensor) -> torch.Tensor:
    """Zero-mean + identity-covariance whitening regularizer."""
    mean = h.mean(dim=0)
    hc = h - mean
    cov = (hc.T @ hc) / (h.shape[0] - 1)
    eye = torch.eye(h.shape[-1], device=h.device, dtype=h.dtype)
    return mean.pow(2).sum() + (cov - eye).pow(2).sum()


# ---------------------------------------------------------------------------
# Evaluation Metrics (Tables 3 & 4)
# ---------------------------------------------------------------------------

def fit_orthogonal_procrustes(z: np.ndarray, h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Find Q in O(d) and b in R^d minimizing E||h - (Qz + b)||^2."""
    z_mean = z.mean(axis=0)
    h_mean = h.mean(axis=0)
    zc = z - z_mean
    hc = h - h_mean
    M = hc.T @ zc
    U, _, Vt = np.linalg.svd(M)
    Q = U @ Vt
    b = h_mean - z_mean @ Q.T
    return Q, b


def compute_scaled_orth_r2(z: np.ndarray, h: np.ndarray) -> float:
    """Optimal isotropic scale + semi-orthogonal Procrustes R^2 (SPEC Section 4.1)."""
    zc = z - z.mean(axis=0)
    hc = h - h.mean(axis=0)
    ss_tot_z = float(np.sum(zc ** 2))
    U, S, Vt = np.linalg.svd(hc.T @ zc, full_matrices=False)
    P = U @ Vt
    h_proj = hc @ P
    s_star = float(np.sum(S) / max(float(np.sum(h_proj ** 2)), 1e-12))
    return float(1.0 - np.sum((zc - s_star * h_proj) ** 2) / max(ss_tot_z, 1e-12))


@torch.no_grad()
def evaluate_encoder(
    encoder: nn.Module,
    domain: str,
    renderer: NonlinearRenderer,
    device: torch.device,
    n_eval: int = 1024,
) -> Dict[str, float]:
    encoder.eval()
    z = sample_domain(domain, n_eval, device)
    u = torch.randn(n_eval, 2, device=device)
    x = renderer(z, u)
    h = encoder(x)

    z_np = z.cpu().numpy()
    h_np = h.cpu().numpy()

    # 1. Linear R^2 (best affine fit A h + c -> z)
    H_aug = np.concatenate([h_np, np.ones((n_eval, 1))], axis=1)
    coef, _, _, _ = np.linalg.lstsq(H_aug, z_np, rcond=None)
    z_hat = H_aug @ coef
    ss_res_lin = np.sum((z_np - z_hat) ** 2)
    ss_tot_z = np.sum((z_np - z_np.mean(axis=0)) ** 2)
    lin_r2 = float(1.0 - ss_res_lin / ss_tot_z)

    # 2. Optimal-Scale and Unit-Scale Orthogonal Procrustes R^2
    scaled_orth_r2 = compute_scaled_orth_r2(z_np, h_np)
    Q, b = fit_orthogonal_procrustes(z_np, h_np)
    h_pred = z_np @ Q.T + b
    map_err = float(np.mean(np.sum((h_np - h_pred) ** 2, axis=1)))
    orth_r2 = float(1.0 - np.sum((h_np - h_pred) ** 2) / ss_tot_z)

    # 3. Jacobians dh/dz and dh/du via autograd
    with torch.enable_grad():
        z_g = z.detach().clone().requires_grad_(True)
        u_g = u.detach().clone().requires_grad_(True)
        x_g = renderer(z_g, u_g)
        h_g = encoder(x_g)

        J_z = torch.zeros(n_eval, 2, 2, device=device)
        J_u = torch.zeros(n_eval, 2, 2, device=device)
        for out_i in range(2):
            grads = torch.autograd.grad(
                h_g[:, out_i].sum(), [z_g, u_g], retain_graph=(out_i == 0)
            )
            J_z[:, out_i, :] = grads[0]
            J_u[:, out_i, :] = grads[1]

    sv = torch.linalg.svdvals(J_z)
    cond_num = float((sv[:, 0] / sv[:, 1].clamp(min=1e-6)).median().item())

    jz_norm2 = (J_z ** 2).sum(dim=(1, 2))
    ju_norm2 = (J_u ** 2).sum(dim=(1, 2))
    nuis_frac = float((ju_norm2.mean() / (jz_norm2.mean() + ju_norm2.mean() + 1e-12)).item())

    # 4. Wall vs. Interior Jacobian sensitivity ratio
    d_wall = distance_to_boundary(z, domain)
    near_wall = d_wall < 0.12
    interior = d_wall > 0.25
    j_frob = torch.sqrt(jz_norm2 + 1e-12)
    wall_int_jac = float((j_frob[near_wall].mean() / j_frob[interior].mean().clamp(min=1e-6)).item())

    # 5. FJM Rigidity metrics on interior
    J_int = J_z[interior]
    Q_t = torch.tensor(Q, device=device, dtype=J_z.dtype)
    eye2 = torch.eye(2, device=device, dtype=J_z.dtype)
    # Polar distance dist^2(J, O(2)) = ||J - polar(J)||_F^2
    U_j, _, Vt_j = torch.linalg.svd(J_int)
    R_polar = torch.bmm(U_j, Vt_j)
    eps_iso2 = float(((J_int - R_polar) ** 2).sum(dim=(1, 2)).mean().item())
    grad_err = float(((J_int - Q_t.unsqueeze(0)) ** 2).sum(dim=(1, 2)).mean().item())
    fjm_ratio = float(grad_err / max(eps_iso2, 1e-12))

    return {
        "lin_r2": lin_r2,
        "scaled_orth_r2": scaled_orth_r2,
        "orth_r2": orth_r2,
        "cond_num": cond_num,
        "nuis_frac": nuis_frac,
        "wall_int_jac": wall_int_jac,
        "eps_iso2": eps_iso2,
        "grad_err": grad_err,
        "fjm_ratio": fjm_ratio,
        "map_err": map_err,
    }


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

def train_single_run(
    domain: str,
    method: str,
    seed: int,
    steps: int,
    batch_size: int,
    delta: float,
    lr: float,
    device: torch.device,
    trace_steps: List[int] | None = None,
) -> Tuple[Dict[str, float], List[Dict[str, float]], nn.Module, NonlinearRenderer]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    renderer = NonlinearRenderer(device=device, seed=seed)
    egocentric = method in {"aijepa_ego", "aijepa_no_orth", "aijepa_mse", "lewm"}

    if method in {"lejepa", "whiten"}:
        encoder = MLPEncoder(4, 128, 2).to(device)
        opt = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-4)
        model = None
    elif method == "lewm":
        model = LeWorldModel(in_dim=4, hidden=128, out_dim=2, act_dim=2).to(device)
        encoder = model.encoder
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    else:
        orthogonal_B = method != "aijepa_no_orth"
        model = AIJEPAModel(egocentric=egocentric, orthogonal_B=orthogonal_B, hidden=128).to(device)
        encoder = model.encoder
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    trace: List[Dict[str, float]] = []
    trace_set = set(trace_steps or [])

    for step in range(1, steps + 1):
        encoder.train()
        if model is not None:
            model.train()

        batch = sample_transitions(
            domain=domain,
            batch_size=batch_size,
            delta=delta,
            egocentric=egocentric,
            renderer=renderer,
            device=device,
        )

        opt.zero_grad()
        if method == "lejepa":
            h0 = encoder(batch["x0"])
            h1 = encoder(batch["x1"])
            loss_align = F.mse_loss(h1, h0)
            loss = loss_align + 0.5 * sigreg_loss(h0)
        elif method == "whiten":
            h0 = encoder(batch["x0"])
            h1 = encoder(batch["x1"])
            loss_align = F.mse_loss(h1, h0)
            loss = loss_align + 0.25 * whiten_loss(h0)
        elif method == "lewm":
            assert isinstance(model, LeWorldModel)
            loss = model.forward_loss(batch["x0"], batch["x1"], batch["a"])
        else:
            assert model is not None
            use_huber = method != "aijepa_mse"
            loss = model.forward_loss(
                batch["x0"], batch["x1"], batch["a"], delta=delta, huber_tau=1.0, use_huber=use_huber
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            (model.parameters() if model is not None else encoder.parameters()), 5.0
        )
        opt.step()
        scheduler.step()

        if step in trace_set:
            metrics = evaluate_encoder(encoder, domain, renderer, device)
            metrics["step"] = step
            trace.append(metrics)

    final_metrics = evaluate_encoder(encoder, domain, renderer, device, n_eval=2048)
    return final_metrics, trace, encoder, renderer


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed neural benchmark for AI-JEPA (Theorems 3 & 4).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--delta", type=float, default=0.06)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--ablations", action="store_true", help="Also run unconstrained-B and MSE ablations.")
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device} | seeds={args.seeds} | steps={args.steps}")

    methods = ["lejepa", "whiten", "lewm", "aijepa_allo", "aijepa_ego"]
    if args.ablations:
        methods += ["aijepa_no_orth", "aijepa_mse"]

    domains = ["triangle", "lroom"]
    trace_steps = [50, 150, 300, 600, 900, args.steps]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    fjm_trace: List[Dict[str, float]] = []
    saved_embeddings: Dict[str, np.ndarray] = {}

    for domain in domains:
        summary[domain] = {}
        print(f"\n=== Domain: {domain} ===")
        for method in methods:
            runs: List[Dict[str, float]] = []
            for seed in args.seeds:
                do_trace = (domain == "triangle" and method == "aijepa_ego" and seed == args.seeds[0])
                metrics, trace, encoder, renderer = train_single_run(
                    domain=domain,
                    method=method,
                    seed=seed,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    delta=args.delta,
                    lr=args.lr,
                    device=device,
                    trace_steps=trace_steps if do_trace else None,
                )
                runs.append(metrics)
                if do_trace:
                    fjm_trace = trace

                # Save seed-0 embeddings for publication figures
                if seed == args.seeds[0] and method in {"lejepa", "whiten", "lewm", "aijepa_ego"}:
                    with torch.no_grad():
                        torch.manual_seed(42)
                        z_plot = sample_domain(domain, 1200, device)
                        u_plot = torch.randn(1200, 2, device=device)
                        h_plot = encoder(renderer(z_plot, u_plot)).cpu().numpy()
                        z_np = z_plot.cpu().numpy()
                        Q, b = fit_orthogonal_procrustes(z_np, h_plot)
                        h_aligned = (h_plot - b) @ Q  # align back to ground-truth z frame
                        saved_embeddings[f"{domain}_z"] = z_np
                        saved_embeddings[f"{domain}_{method}_h"] = h_aligned

            agg: Dict[str, float] = {}
            for key in ["lin_r2", "scaled_orth_r2", "orth_r2", "cond_num", "nuis_frac", "wall_int_jac"]:
                vals = [r[key] for r in runs]
                agg[f"{key}_mean"] = float(np.mean(vals))
                agg[f"{key}_std"] = float(np.std(vals))
            summary[domain][method] = agg

            print(
                f"{method:15s} | "
                f"Lin R2={agg['lin_r2_mean']:.4f}±{agg['lin_r2_std']:.4f} | "
                f"Scaled Orth={agg['scaled_orth_r2_mean']:.4f}±{agg['scaled_orth_r2_std']:.4f} | "
                f"Unit Orth={agg['orth_r2_mean']:.4f}±{agg['orth_r2_std']:.4f} | "
                f"Cond={agg['cond_num_mean']:.3f}±{agg['cond_num_std']:.3f} | "
                f"Nuis={agg['nuis_frac_mean']:.4f}±{agg['nuis_frac_std']:.4f} | "
                f"Wall/Int={agg['wall_int_jac_mean']:.3f}±{agg['wall_int_jac_std']:.3f}"
            )

    if fjm_trace:
        print("\n=== Theorem 4: Empirical FJM Rigidity Trace (Triangle, AI-JEPA ego, seed 0) ===")
        for row in fjm_trace:
            print(
                f"step={int(row['step']):4d} | "
                f"eps_iso2={row['eps_iso2']:.5f} | "
                f"grad_err={row['grad_err']:.5f} | "
                f"FJM_ratio={row['fjm_ratio']:.2f} | "
                f"map_err={row['map_err']:.5f}"
            )

    results_path = out_dir / "benchmark_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "fjm_trace": fjm_trace, "config": vars(args)}, f, indent=2)

    emb_path = out_dir / "embeddings.npz"
    np.savez(emb_path, **saved_embeddings)
    print(f"\nSaved results to {results_path} and embeddings to {emb_path}")


if __name__ == "__main__":
    main()
