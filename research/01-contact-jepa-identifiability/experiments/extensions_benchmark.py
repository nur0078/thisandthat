"""Part B Algorithmic Extensions Benchmark (Milestone M3a).

Implements and evaluates across 3 seeds (0, 1, 2) with unified fair metrics
(Lin R^2, Scaled Orth R^2, Unit Orth R^2 (c=1), Subspace Orth R^2, Extra-Dim Frac,
and Nuisance Leakage Frac):

  - Part B.1: 3D SO(3) Contact Simplex Omega_{Delta,3} = {-1 <= z1 <= z2 <= z3 <= 1}
              comparing LeJEPA, Whiten, LeWorldModel, AI-JEPA SO(3) matrix_exp,
              and AI-JEPA SO(3) Cayley transform.
  - Part B.2: Semi-Orthogonal Stiefel B(h) in St(2, d_lat) for d_lat in {4, 8}
              on Contact Triangle and Non-Convex L-Room, comparing LeWorldModel,
              AI-JEPA (Stiefel), and AI-JEPA (No Orth).
  - Part B.3: Planar Damped Inertial Push-Box / Puck in Non-Convex L-Room Omega_L
              with position-only warped observations + 2D nuisance (d_state=4, d_a=2),
              comparing LeJEPA (2-frame), LeWorldModel (2-frame), AI-JEPA (1-frame),
              and AI-JEPA (2-frame velocity lifting).

Saves results to experiments/results/extensions_results.json.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Unified Fair Representation Metrics (SPEC Section 4.1)
# ---------------------------------------------------------------------------

def compute_fair_metrics(z_np: np.ndarray, h_np: np.ndarray) -> Dict[str, float]:
    """Compute Lin R^2, Scaled Orth R^2, Unit Orth R^2 (c=1), plus subspace metrics."""
    n, d_z = z_np.shape
    d_h = h_np.shape[1]

    z_mean = z_np.mean(axis=0, keepdims=True)
    h_mean = h_np.mean(axis=0, keepdims=True)
    zc = z_np - z_mean
    hc = h_np - h_mean
    ss_tot_z = float(np.sum(zc ** 2))
    ss_tot_h = float(np.sum(hc ** 2))

    # 1. Best unconstrained affine fit A h + c -> z
    H_aug = np.concatenate([h_np, np.ones((n, 1))], axis=1)
    coef, _, _, _ = np.linalg.lstsq(H_aug, z_np, rcond=None)
    z_hat = H_aug @ coef
    lin_r2 = float(1.0 - np.sum((z_np - z_hat) ** 2) / max(ss_tot_z, 1e-12))

    # 2. Semi-orthogonal Procrustes P in R^{d_h x d_z} (P^T P = I_{d_z})
    M = hc.T @ zc  # (d_h, d_z)
    U, S, Vt = np.linalg.svd(M, full_matrices=False)  # U: (d_h, d_z), Vt: (d_z, d_z)
    P = U @ Vt  # (d_h, d_z), P^T P = I_{d_z}

    # Aligned coordinates in R^{d_z}: h_aligned = hc @ P
    h_sub = hc @ P  # (n, d_z)
    denom_sub = float(np.sum(h_sub ** 2))
    s_star = float(np.sum(S) / max(denom_sub, 1e-12))

    # Scaled Orth R^2: 1 - sum ||z_c - s* P^T h_c||^2 / SS_tot_z
    scaled_orth_r2 = float(1.0 - np.sum((zc - s_star * h_sub) ** 2) / max(ss_tot_z, 1e-12))

    # Unit Orth R^2 (c=1): 1 - sum ||h_c - z_c P^T||^2 / SS_tot_z
    unit_err = float(np.sum((hc - zc @ P.T) ** 2))
    orth_r2 = float(1.0 - unit_err / max(ss_tot_z, 1e-12))

    out = {
        "lin_r2": lin_r2,
        "scaled_orth_r2": scaled_orth_r2,
        "orth_r2": orth_r2,
        "scale_star": s_star,
    }
    if d_h > d_z:
        subspace_orth_r2 = float(1.0 - np.sum((h_sub - zc) ** 2) / max(ss_tot_z, 1e-12))
        extra_dim_energy = float(np.sum((hc - h_sub @ P.T) ** 2))
        extra_dim_frac = float(extra_dim_energy / max(ss_tot_h, 1e-12))
        out["subspace_orth_r2"] = subspace_orth_r2
        out["extra_dim_frac"] = extra_dim_frac
    return out


# ---------------------------------------------------------------------------
# Shared Losses & Base Networks
# ---------------------------------------------------------------------------

def sigreg_loss(h: torch.Tensor, n_slices: int = 32) -> torch.Tensor:
    """Sliced Isotropic Gaussian Regularizer (Epps-Pulley CF matching to N(0, I_d))."""
    device = h.device
    dirs = torch.randn(n_slices, h.shape[-1], device=device)
    dirs = F.normalize(dirs, dim=-1)
    proj = h @ dirs.T  # (B, S)

    t_grid = torch.linspace(-3.0, 3.0, 17, device=device)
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
    cov = (hc.T @ hc) / max(h.shape[0] - 1, 1)
    eye = torch.eye(h.shape[-1], device=h.device, dtype=h.dtype)
    return mean.pow(2).sum() + (cov - eye).pow(2).sum()


class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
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


class LeWorldModel(nn.Module):
    """Action-conditioned LeWorldModel baseline (encoder + MLP([h, a]) + SIGReg)."""

    def __init__(self, in_dim: int, lat_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.encoder = MLPEncoder(in_dim, hidden, lat_dim)
        self.predictor = nn.Sequential(
            nn.Linear(lat_dim + act_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, lat_dim),
        )

    def forward_loss(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        a: torch.Tensor,
        sigreg_weight: float = 0.5,
    ) -> torch.Tensor:
        h0 = self.encoder(x0)
        h1 = self.encoder(x1)
        delta_h = self.predictor(torch.cat([h0, a], dim=-1))
        h1_pred = h0 + delta_h
        pred_loss = F.mse_loss(h1_pred, h1)
        reg = 0.5 * (sigreg_loss(h0) + sigreg_loss(h1))
        return pred_loss + sigreg_weight * reg


# ---------------------------------------------------------------------------
# Part B.1: SO(3) Contact Simplex Omega_{Delta,3} = {-1 <= z1 <= z2 <= z3 <= 1}
# ---------------------------------------------------------------------------

def sample_simplex3(n: int, device: torch.device) -> torch.Tensor:
    """Exact uniform sampling on Omega_{Delta,3} via sorted uniform draws."""
    u = torch.rand(n, 3, device=device) * 2.0 - 1.0
    z, _ = torch.sort(u, dim=-1)
    return z


def project_simplex3(z: torch.Tensor) -> torch.Tensor:
    """Exact Euclidean projection onto {-1 <= z1 <= z2 <= z3 <= 1} via 3-element PAV + box clamp."""
    y1, y2, y3 = z[:, 0], z[:, 1], z[:, 2]
    m12 = 0.5 * (y1 + y2)
    m23 = 0.5 * (y2 + y3)
    m123 = (y1 + y2 + y3) / 3.0

    c1 = (y1 <= y2) & (y2 <= y3)
    c2 = (y1 > y2) & (m12 <= y3)
    c3 = (~c2) & (y2 > y3) & (y1 <= m23)

    z1 = torch.where(c1, y1, torch.where(c2, m12, torch.where(c3, y1, m123)))
    z2 = torch.where(c1, y2, torch.where(c2, m12, torch.where(c3, m23, m123)))
    z3 = torch.where(c1, y3, torch.where(c2, y3, torch.where(c3, m23, m123)))
    return torch.stack([z1, z2, z3], dim=-1).clamp(-1.0, 1.0)


def drift_3d(z: torch.Tensor) -> torch.Tensor:
    m1 = -0.35 * z[:, 0] + 0.20 * torch.sin(z[:, 1])
    m2 = -0.35 * z[:, 1] - 0.20 * torch.cos(z[:, 2])
    m3 = -0.35 * z[:, 2] + 0.20 * torch.sin(z[:, 0])
    return torch.stack([m1, m2, m3], dim=-1)


def skew_from_vec3(v: torch.Tensor) -> torch.Tensor:
    """Map v in R^3 -> 3x3 skew-symmetric matrix."""
    zeros = torch.zeros_like(v[:, 0])
    v0, v1, v2 = v[:, 0], v[:, 1], v[:, 2]
    row0 = torch.stack([zeros, -v2, v1], dim=-1)
    row1 = torch.stack([v2, zeros, -v0], dim=-1)
    row2 = torch.stack([-v1, v0, zeros], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def ego_rotation_so3(z: torch.Tensor) -> torch.Tensor:
    """Smooth state-dependent R(z) in SO(3) via matrix_exp."""
    w0 = 0.70 * z[:, 0] - 0.50 * z[:, 1]
    w1 = 0.60 * z[:, 1] + 0.45 * z[:, 2]
    w2 = -0.50 * z[:, 0] + 0.65 * z[:, 2]
    A = skew_from_vec3(torch.stack([w0, w1, w2], dim=-1))
    return torch.linalg.matrix_exp(A)


class NonlinearRenderer3D:
    """C^2 diffeomorphic 3D swirl + triangular shear orthogonally mixed with 3D nuisance into R^6."""

    def __init__(self, device: torch.device, seed: int = 0):
        gen = torch.Generator(device="cpu").manual_seed(seed + 4242)
        mat = torch.randn(6, 6, generator=gen)
        q, _ = torch.linalg.qr(mat)
        self.W = q.to(device)

    def __call__(self, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        r2 = (z ** 2).sum(dim=-1)
        # First planar radial swirl in (z1, z2)
        a1 = 0.40 * torch.tanh(r2)
        c1, s1 = torch.cos(a1), torch.sin(a1)
        x1 = c1 * z[:, 0] - s1 * z[:, 1]
        x2 = s1 * z[:, 0] + c1 * z[:, 1]
        x3 = z[:, 2]
        # Second planar radial swirl in (x2, x3)
        a2 = 0.35 * torch.tanh(r2)
        c2, s2 = torch.cos(a2), torch.sin(a2)
        y1 = x1
        y2 = c2 * x2 - s2 * x3
        y3 = s2 * x2 + c2 * x3
        # Invertible triangular C^2 shear (det J == 1)
        w1 = y1 + 0.22 * torch.sin(1.5 * y2) + 0.15 * torch.tanh(y3)
        w2 = y2 + 0.18 * (w1 ** 2) - 0.15 * torch.cos(y3)
        w3 = y3 + 0.20 * torch.sin(w1 + w2)
        obs = torch.cat([w1.unsqueeze(-1), w2.unsqueeze(-1), w3.unsqueeze(-1), u], dim=-1)
        return obs @ self.W.T


class AIJEPASO3(nn.Module):
    """3D AI-JEPA with SO(3) action frame parameterized via matrix_exp or Cayley."""

    def __init__(self, param: str = "expm", hidden: int = 128):
        super().__init__()
        assert param in {"expm", "cayley"}
        self.param = param
        self.encoder = MLPEncoder(6, hidden, 3)
        self.drift_head = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 3))
        self.skew_head = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 3))

    def get_B(self, h: torch.Tensor) -> torch.Tensor:
        w = self.skew_head(h)
        A = skew_from_vec3(w)
        if self.param == "expm":
            return torch.linalg.matrix_exp(A)
        eye3 = torch.eye(3, device=h.device, dtype=h.dtype).unsqueeze(0)
        return torch.linalg.solve(eye3 + A, eye3 - A)

    def forward_loss(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        a: torch.Tensor,
        delta: float,
        huber_tau: float = 1.0,
    ) -> torch.Tensor:
        h0 = self.encoder(x0)
        h1 = self.encoder(x1)
        vel_obs = (h1 - h0) / delta
        B = self.get_B(h0)
        vel_pred = self.drift_head(h0) + torch.bmm(B, a.unsqueeze(-1)).squeeze(-1)
        return F.huber_loss(vel_pred, vel_obs, delta=huber_tau, reduction="mean")


@torch.no_grad()
def evaluate_3d(
    encoder: nn.Module,
    renderer: NonlinearRenderer3D,
    device: torch.device,
    n_eval: int = 2048,
) -> Dict[str, float]:
    encoder.eval()
    z = sample_simplex3(n_eval, device)
    u_a = torch.randn(n_eval, 3, device=device)
    u_b = torch.randn(n_eval, 3, device=device)
    h_a = encoder(renderer(z, u_a))
    h_b = encoder(renderer(z, u_b))

    metrics = compute_fair_metrics(z.cpu().numpy(), h_a.cpu().numpy())
    nuis_var = 0.5 * ((h_a - h_b) ** 2).sum(dim=-1).mean().item()
    tot_var = ((h_a - h_a.mean(dim=0)) ** 2).sum(dim=-1).mean().item()
    metrics["nuis_frac"] = float(nuis_var / max(tot_var, 1e-12))
    return metrics


def run_part_b1(
    seeds: List[int],
    steps: int,
    batch_size: int,
    delta: float,
    lr: float,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    print("\n=== Part B.1: 3D SO(3) Contact Simplex Omega_{Delta,3} ===")
    methods = ["lejepa", "whiten", "lewm", "aijepa_so3_expm", "aijepa_so3_cayley"]
    summary: Dict[str, Dict[str, float]] = {}

    for method in methods:
        runs: List[Dict[str, float]] = []
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            renderer = NonlinearRenderer3D(device=device, seed=seed)

            if method in {"lejepa", "whiten"}:
                encoder = MLPEncoder(6, 128, 3).to(device)
                model = None
                opt = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-4)
            elif method == "lewm":
                model = LeWorldModel(in_dim=6, lat_dim=3, act_dim=3, hidden=128).to(device)
                encoder = model.encoder
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            elif method == "aijepa_so3_expm":
                model = AIJEPASO3(param="expm", hidden=128).to(device)
                encoder = model.encoder
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            else:
                model = AIJEPASO3(param="cayley", hidden=128).to(device)
                encoder = model.encoder
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

            for _ in range(1, steps + 1):
                encoder.train()
                if model is not None:
                    model.train()

                z0 = sample_simplex3(batch_size, device)
                a = torch.randn(batch_size, 3, device=device)
                R = ego_rotation_so3(z0)
                vel = drift_3d(z0) + torch.bmm(R, a.unsqueeze(-1)).squeeze(-1)
                z1 = project_simplex3(z0 + delta * vel)

                x0 = renderer(z0, torch.randn(batch_size, 3, device=device))
                x1 = renderer(z1, torch.randn(batch_size, 3, device=device))

                opt.zero_grad()
                if method == "lejepa":
                    h0, h1 = encoder(x0), encoder(x1)
                    loss = F.mse_loss(h1, h0) + 0.5 * sigreg_loss(h0)
                elif method == "whiten":
                    h0, h1 = encoder(x0), encoder(x1)
                    loss = F.mse_loss(h1, h0) + 0.25 * whiten_loss(h0)
                elif method == "lewm":
                    assert model is not None
                    loss = model.forward_loss(x0, x1, a, sigreg_weight=0.5)
                else:
                    assert model is not None
                    loss = model.forward_loss(x0, x1, a, delta=delta, huber_tau=1.0)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    (model.parameters() if model is not None else encoder.parameters()), 5.0
                )
                opt.step()
                scheduler.step()

            runs.append(evaluate_3d(encoder, renderer, device))

        agg: Dict[str, float] = {}
        for k in ["lin_r2", "scaled_orth_r2", "orth_r2", "nuis_frac"]:
            vals = [r[k] for r in runs]
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"] = float(np.std(vals))
        summary[method] = agg
        print(
            f"{method:18s} | Lin={agg['lin_r2_mean']:.4f}±{agg['lin_r2_std']:.4f} | "
            f"ScOrth={agg['scaled_orth_r2_mean']:.4f}±{agg['scaled_orth_r2_std']:.4f} | "
            f"Orth={agg['orth_r2_mean']:.4f}±{agg['orth_r2_std']:.4f} | "
            f"Nuis={agg['nuis_frac_mean']:.4f}±{agg['nuis_frac_std']:.4f}"
        )
    return summary


# ---------------------------------------------------------------------------
# 2D Domains & Dynamics (Shared by Part B.2 and Part B.3)
# ---------------------------------------------------------------------------

def sample_domain_2d(domain: str, n: int, device: torch.device) -> torch.Tensor:
    pts: List[torch.Tensor] = []
    collected = 0
    while collected < n:
        batch = torch.rand(n * 2, 2, device=device) * 2.0 - 1.0
        if domain == "triangle":
            mask = batch[:, 1] >= batch[:, 0]
        elif domain == "lroom":
            mask = ~((batch[:, 0] > 0.0) & (batch[:, 1] > 0.0))
        else:
            raise ValueError(f"Unknown domain: {domain}")
        valid = batch[mask]
        pts.append(valid)
        collected += valid.shape[0]
    return torch.cat(pts, dim=0)[:n]


def project_domain_2d(z: torch.Tensor, domain: str) -> torch.Tensor:
    if domain == "triangle":
        z1 = z[:, 0].clamp(-1.0, 1.0)
        z2 = z[:, 1].clamp(-1.0, 1.0)
        viol = z1 > z2
        mid = 0.5 * (z1 + z2)
        z1 = torch.where(viol, mid, z1).clamp(-1.0, 1.0)
        z2 = torch.where(viol, mid, z2).clamp(-1.0, 1.0)
        return torch.stack([z1, z2], dim=-1)
    elif domain == "lroom":
        x = z[:, 0].clamp(-1.0, 1.0)
        y = z[:, 1].clamp(-1.0, 1.0)
        in_cutout = (x > 0.0) & (y > 0.0)
        proj_x = torch.where(in_cutout & (x <= y), torch.zeros_like(x), x)
        proj_y = torch.where(in_cutout & (y < x), torch.zeros_like(y), y)
        return torch.stack([proj_x, proj_y], dim=-1)
    else:
        raise ValueError(f"Unknown domain: {domain}")


def drift_2d(z: torch.Tensor) -> torch.Tensor:
    m1 = -0.35 * z[:, 0] + 0.20 * torch.sin(z[:, 1])
    m2 = -0.35 * z[:, 1] - 0.20 * torch.cos(z[:, 0])
    return torch.stack([m1, m2], dim=-1)


def ego_rotation_2d(z: torch.Tensor) -> torch.Tensor:
    theta = 0.8 * z[:, 0] - 0.6 * z[:, 1]
    c, s = torch.cos(theta), torch.sin(theta)
    row0 = torch.stack([c, -s], dim=-1)
    row1 = torch.stack([s, c], dim=-1)
    return torch.stack([row0, row1], dim=-2)


class NonlinearRenderer2D:
    def __init__(self, device: torch.device, seed: int = 0):
        gen = torch.Generator(device="cpu").manual_seed(seed + 1337)
        mat = torch.randn(4, 4, generator=gen)
        q, _ = torch.linalg.qr(mat)
        self.W = q.to(device)

    def __call__(self, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        r2 = z[:, 0] ** 2 + z[:, 1] ** 2
        angle = 0.45 * torch.tanh(r2)
        c, s = torch.cos(angle), torch.sin(angle)
        swirl_x = c * z[:, 0] - s * z[:, 1]
        swirl_y = s * z[:, 0] + c * z[:, 1]
        w1 = swirl_x + 0.25 * torch.sin(1.5 * swirl_y)
        w2 = swirl_y + 0.20 * (w1 ** 2) - 0.15 * torch.cos(w1)
        obs = torch.cat([w1.unsqueeze(-1), w2.unsqueeze(-1), u], dim=-1)
        return obs @ self.W.T


# ---------------------------------------------------------------------------
# Part B.2: Semi-Orthogonal Stiefel B(h) in St(2, d_lat)
# ---------------------------------------------------------------------------

class AIJEPAStiefel(nn.Module):
    """AI-JEPA with d_lat >= 2 and B(h) in St(2, d_lat) via differentiable polar retraction."""

    def __init__(self, d_lat: int, use_stiefel: bool = True, hidden: int = 128):
        super().__init__()
        self.d_lat = d_lat
        self.use_stiefel = use_stiefel
        self.encoder = MLPEncoder(4, hidden, d_lat)
        self.drift_head = nn.Sequential(nn.Linear(d_lat, 64), nn.SiLU(), nn.Linear(64, d_lat))
        self.B_head = nn.Sequential(nn.Linear(d_lat, 64), nn.SiLU(), nn.Linear(64, d_lat * 2))

        pad = torch.zeros(1, d_lat, 2)
        pad[0, 0, 0] = 1e-4
        pad[0, 1, 1] = 2e-4  # tiny distinct jitter avoids degenerate singular values in SVD backward
        self.register_buffer("I_pad", pad)

        # Initialize last linear bias near [I_2; 0] so initial polar map is well-conditioned
        with torch.no_grad():
            init_b = torch.zeros(d_lat, 2)
            init_b[0, 0] = 1.0
            init_b[1, 1] = 1.0
            self.B_head[-1].bias.copy_(init_b.reshape(-1))

    def get_B(self, h: torch.Tensor) -> torch.Tensor:
        bsz = h.shape[0]
        M = self.B_head(h).view(bsz, self.d_lat, 2)
        if not self.use_stiefel:
            return M
        U, _, Vt = torch.linalg.svd(M + self.I_pad, full_matrices=False)
        return U @ Vt

    def forward_loss(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        a: torch.Tensor,
        delta: float,
        huber_tau: float = 1.0,
    ) -> torch.Tensor:
        h0 = self.encoder(x0)
        h1 = self.encoder(x1)
        vel_obs = (h1 - h0) / delta
        B = self.get_B(h0)
        vel_pred = self.drift_head(h0) + torch.bmm(B, a.unsqueeze(-1)).squeeze(-1)
        return F.huber_loss(vel_pred, vel_obs, delta=huber_tau, reduction="mean")


@torch.no_grad()
def evaluate_stiefel(
    encoder: nn.Module,
    domain: str,
    renderer: NonlinearRenderer2D,
    device: torch.device,
    n_eval: int = 2048,
) -> Dict[str, float]:
    encoder.eval()
    z = sample_domain_2d(domain, n_eval, device)
    u_a = torch.randn(n_eval, 2, device=device)
    u_b = torch.randn(n_eval, 2, device=device)
    h_a = encoder(renderer(z, u_a))
    h_b = encoder(renderer(z, u_b))

    metrics = compute_fair_metrics(z.cpu().numpy(), h_a.cpu().numpy())
    nuis_var = 0.5 * ((h_a - h_b) ** 2).sum(dim=-1).mean().item()
    tot_var = ((h_a - h_a.mean(dim=0)) ** 2).sum(dim=-1).mean().item()
    metrics["nuis_frac"] = float(nuis_var / max(tot_var, 1e-12))
    return metrics


def run_part_b2(
    seeds: List[int],
    steps: int,
    batch_size: int,
    delta: float,
    lr: float,
    device: torch.device,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    print("\n=== Part B.2: Semi-Orthogonal Stiefel B(h) in St(2, d_lat) ===")
    configs = [
        ("lewm_d4", "lewm", 4),
        ("aijepa_stiefel_d4", "stiefel", 4),
        ("aijepa_no_orth_d4", "no_orth", 4),
        ("lewm_d8", "lewm", 8),
        ("aijepa_stiefel_d8", "stiefel", 8),
    ]
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}

    for domain in ["triangle", "lroom"]:
        summary[domain] = {}
        print(f"--- Domain: {domain} ---")
        for name, kind, d_lat in configs:
            runs: List[Dict[str, float]] = []
            for seed in seeds:
                torch.manual_seed(seed)
                np.random.seed(seed)
                renderer = NonlinearRenderer2D(device=device, seed=seed)

                if kind == "lewm":
                    model: nn.Module = LeWorldModel(in_dim=4, lat_dim=d_lat, act_dim=2, hidden=128).to(device)
                elif kind == "stiefel":
                    model = AIJEPAStiefel(d_lat=d_lat, use_stiefel=True, hidden=128).to(device)
                else:
                    model = AIJEPAStiefel(d_lat=d_lat, use_stiefel=False, hidden=128).to(device)

                encoder = model.encoder
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

                for _ in range(1, steps + 1):
                    model.train()
                    z0 = sample_domain_2d(domain, batch_size, device)
                    a = torch.randn(batch_size, 2, device=device)
                    R = ego_rotation_2d(z0)
                    vel = drift_2d(z0) + torch.bmm(R, a.unsqueeze(-1)).squeeze(-1)
                    z1 = project_domain_2d(z0 + delta * vel, domain)

                    x0 = renderer(z0, torch.randn(batch_size, 2, device=device))
                    x1 = renderer(z1, torch.randn(batch_size, 2, device=device))

                    opt.zero_grad()
                    if kind == "lewm":
                        loss = model.forward_loss(x0, x1, a, sigreg_weight=0.5)
                    else:
                        loss = model.forward_loss(x0, x1, a, delta=delta, huber_tau=1.0)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                    scheduler.step()

                runs.append(evaluate_stiefel(encoder, domain, renderer, device))

            agg: Dict[str, float] = {}
            for k in ["lin_r2", "scaled_orth_r2", "orth_r2", "subspace_orth_r2", "extra_dim_frac", "nuis_frac"]:
                vals = [r[k] for r in runs]
                agg[f"{k}_mean"] = float(np.mean(vals))
                agg[f"{k}_std"] = float(np.std(vals))
            summary[domain][name] = agg
            print(
                f"{name:18s} | Lin={agg['lin_r2_mean']:.4f} | "
                f"ScOrth={agg['scaled_orth_r2_mean']:.4f} | "
                f"Orth={agg['orth_r2_mean']:.4f} | "
                f"SubOrth={agg['subspace_orth_r2_mean']:.4f} | "
                f"Extra={agg['extra_dim_frac_mean']:.4f} | "
                f"Nuis={agg['nuis_frac_mean']:.4f}"
            )
    return summary


# ---------------------------------------------------------------------------
# Part B.3: Planar Inertial Push-Box / Puck in L-Room (2-Frame Velocity Lifting)
# ---------------------------------------------------------------------------

def step_pushbox_lroom(
    q: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    delta: float,
    damping: float = 1.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Damped inertial Push-Box / Puck in non-convex L-Room Omega_L."""
    R = ego_rotation_2d(q)
    acc = -damping * v + drift_2d(q) + torch.bmm(R, a.unsqueeze(-1)).squeeze(-1)
    v_next = v + delta * acc
    q_raw = q + delta * v_next
    q_next = project_domain_2d(q_raw, "lroom")

    hit = (q_raw - q_next).norm(dim=-1, keepdim=True) > 1e-6
    v_eff = (q_next - q) / delta
    v_next = torch.where(hit, 0.5 * v_eff, v_next)
    return q_next, v_next


def sample_pushbox_triplets(
    batch_size: int,
    delta: float,
    renderer: NonlinearRenderer2D,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    q_prev = sample_domain_2d("lroom", batch_size, device)
    v_prev = torch.randn(batch_size, 2, device=device) * 0.6
    a_prev = torch.randn(batch_size, 2, device=device)

    q_curr, v_curr = step_pushbox_lroom(q_prev, v_prev, a_prev, delta)
    a_curr = torch.randn(batch_size, 2, device=device)
    q_next, _ = step_pushbox_lroom(q_curr, v_curr, a_curr, delta)

    x_prev = renderer(q_prev, torch.randn(batch_size, 2, device=device))
    x_curr = renderer(q_curr, torch.randn(batch_size, 2, device=device))
    x_next = renderer(q_next, torch.randn(batch_size, 2, device=device))

    return {
        "q_curr": q_curr,
        "v_fd": (q_curr - q_prev) / delta,
        "a_curr": a_curr,
        "x_prev": x_prev,
        "x_curr": x_curr,
        "x_next": x_next,
    }


class FirstOrderAIJEPA1Frame(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.encoder = MLPEncoder(4, hidden, 2)
        self.drift_head = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 2))
        self.angle_head = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 1))

    def get_B(self, h: torch.Tensor) -> torch.Tensor:
        th = self.angle_head(h).squeeze(-1)
        c, s = torch.cos(th), torch.sin(th)
        return torch.stack([torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)], dim=-2)

    def forward_loss(self, x_curr: torch.Tensor, x_next: torch.Tensor, a_curr: torch.Tensor, delta: float) -> torch.Tensor:
        h0 = self.encoder(x_curr)
        h1 = self.encoder(x_next)
        vel_obs = (h1 - h0) / delta
        B = self.get_B(h0)
        vel_pred = self.drift_head(h0) + torch.bmm(B, a_curr.unsqueeze(-1)).squeeze(-1)
        return F.huber_loss(vel_pred, vel_obs, delta=1.5)


class SecondOrderAIJEPA2Frame(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.encoder = MLPEncoder(4, hidden, 2)
        self.acc_drift_head = nn.Sequential(
            nn.Linear(4, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, 2),
        )
        self.angle_head = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 1))

    def get_B(self, h: torch.Tensor) -> torch.Tensor:
        th = self.angle_head(h).squeeze(-1)
        c, s = torch.cos(th), torch.sin(th)
        return torch.stack([torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)], dim=-2)

    def forward_loss(
        self,
        x_prev: torch.Tensor,
        x_curr: torch.Tensor,
        x_next: torch.Tensor,
        a_curr: torch.Tensor,
        delta: float,
    ) -> torch.Tensor:
        h_prev = self.encoder(x_prev)
        h_curr = self.encoder(x_curr)
        h_next = self.encoder(x_next)
        v_hat = (h_curr - h_prev) / delta
        acc_obs = (h_next - 2.0 * h_curr + h_prev) / (delta ** 2)
        B = self.get_B(h_curr)
        acc_pred = self.acc_drift_head(torch.cat([h_curr, v_hat], dim=-1)) + torch.bmm(
            B, a_curr.unsqueeze(-1)
        ).squeeze(-1)
        return F.huber_loss(acc_pred, acc_obs, delta=1.5)


@torch.no_grad()
def evaluate_pushbox(
    method: str,
    encoder: nn.Module,
    renderer: NonlinearRenderer2D,
    delta: float,
    device: torch.device,
    n_eval: int = 2048,
) -> Dict[str, float]:
    encoder.eval()
    batch = sample_pushbox_triplets(n_eval, delta, renderer, device)
    q_np = batch["q_curr"].cpu().numpy()
    v_np = batch["v_fd"].cpu().numpy()

    if method in {"lejepa_2frame", "lewm_2frame"}:
        z_rep = encoder(torch.cat([batch["x_prev"], batch["x_curr"]], dim=-1))
        z_rep_np = z_rep.cpu().numpy()
        pos_m = compute_fair_metrics(q_np, z_rep_np)
        vel_m = compute_fair_metrics(v_np, z_rep_np)

        x_curr_alt = renderer(batch["q_curr"], torch.randn(n_eval, 2, device=device))
        z_alt = encoder(torch.cat([batch["x_prev"], x_curr_alt], dim=-1))
        nuis_var = 0.5 * ((z_rep - z_alt) ** 2).sum(dim=-1).mean().item()
        tot_var = ((z_rep - z_rep.mean(dim=0)) ** 2).sum(dim=-1).mean().item()
        nuis_frac = float(nuis_var / max(tot_var, 1e-12))
    else:
        h_prev = encoder(batch["x_prev"])
        h_curr = encoder(batch["x_curr"])
        h_np = h_curr.cpu().numpy()
        v_hat_np = ((h_curr - h_prev) / delta).cpu().numpy()

        pos_m = compute_fair_metrics(q_np, h_np)
        if method == "aijepa_1frame":
            vel_m = compute_fair_metrics(v_np, h_np)
        else:
            vel_m = compute_fair_metrics(v_np, v_hat_np)

        h_alt = encoder(renderer(batch["q_curr"], torch.randn(n_eval, 2, device=device)))
        nuis_var = 0.5 * ((h_curr - h_alt) ** 2).sum(dim=-1).mean().item()
        tot_var = ((h_curr - h_curr.mean(dim=0)) ** 2).sum(dim=-1).mean().item()
        nuis_frac = float(nuis_var / max(tot_var, 1e-12))

    out = {
        "pos_lin_r2": pos_m["lin_r2"],
        "pos_scaled_orth_r2": pos_m["scaled_orth_r2"],
        "pos_orth_r2": pos_m["orth_r2"],
        "vel_lin_r2": vel_m["lin_r2"],
        "vel_scaled_orth_r2": vel_m["scaled_orth_r2"],
        "vel_orth_r2": vel_m["orth_r2"],
        "nuis_frac": nuis_frac,
    }
    if "subspace_orth_r2" in pos_m:
        out["pos_subspace_orth_r2"] = pos_m["subspace_orth_r2"]
        out["vel_subspace_orth_r2"] = vel_m["subspace_orth_r2"]
    return out


def run_part_b3(
    seeds: List[int],
    steps: int,
    batch_size: int,
    delta: float,
    lr: float,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    print("\n=== Part B.3: Planar Inertial Push-Box in L-Room (2-Frame Velocity Lifting) ===")
    methods = ["lejepa_2frame", "lewm_2frame", "aijepa_1frame", "aijepa_2frame"]
    summary: Dict[str, Dict[str, float]] = {}

    for method in methods:
        runs: List[Dict[str, float]] = []
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            renderer = NonlinearRenderer2D(device=device, seed=seed)

            if method == "lejepa_2frame":
                encoder = MLPEncoder(8, 128, 4).to(device)
                model = None
                opt = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-4)
            elif method == "lewm_2frame":
                model = LeWorldModel(in_dim=8, lat_dim=4, act_dim=2, hidden=128).to(device)
                encoder = model.encoder
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            elif method == "aijepa_1frame":
                model = FirstOrderAIJEPA1Frame(hidden=128).to(device)
                encoder = model.encoder
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            else:
                model = SecondOrderAIJEPA2Frame(hidden=128).to(device)
                encoder = model.encoder
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

            for _ in range(1, steps + 1):
                encoder.train()
                if model is not None:
                    model.train()

                batch = sample_pushbox_triplets(batch_size, delta, renderer, device)
                opt.zero_grad()

                if method == "lejepa_2frame":
                    h0 = encoder(torch.cat([batch["x_prev"], batch["x_curr"]], dim=-1))
                    h1 = encoder(torch.cat([batch["x_curr"], batch["x_next"]], dim=-1))
                    loss = F.mse_loss(h1, h0) + 0.5 * sigreg_loss(h0)
                elif method == "lewm_2frame":
                    assert model is not None
                    s0 = torch.cat([batch["x_prev"], batch["x_curr"]], dim=-1)
                    s1 = torch.cat([batch["x_curr"], batch["x_next"]], dim=-1)
                    loss = model.forward_loss(s0, s1, batch["a_curr"], sigreg_weight=0.5)
                elif method == "aijepa_1frame":
                    assert model is not None
                    loss = model.forward_loss(batch["x_curr"], batch["x_next"], batch["a_curr"], delta=delta)
                else:
                    assert model is not None
                    loss = model.forward_loss(
                        batch["x_prev"], batch["x_curr"], batch["x_next"], batch["a_curr"], delta=delta
                    )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    (model.parameters() if model is not None else encoder.parameters()), 5.0
                )
                opt.step()
                scheduler.step()

            runs.append(evaluate_pushbox(method, encoder, renderer, delta, device))

        agg: Dict[str, float] = {}
        keys = ["pos_lin_r2", "pos_scaled_orth_r2", "pos_orth_r2", "vel_lin_r2", "vel_scaled_orth_r2", "vel_orth_r2", "nuis_frac"]
        if "pos_subspace_orth_r2" in runs[0]:
            keys += ["pos_subspace_orth_r2", "vel_subspace_orth_r2"]
        for k in keys:
            vals = [r[k] for r in runs]
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"] = float(np.std(vals))
        summary[method] = agg
        print(
            f"{method:14s} | Pos Lin={agg['pos_lin_r2_mean']:.4f} ScOrth={agg['pos_scaled_orth_r2_mean']:.4f} Orth={agg['pos_orth_r2_mean']:.4f} | "
            f"Vel Lin={agg['vel_lin_r2_mean']:.4f} ScOrth={agg['vel_scaled_orth_r2_mean']:.4f} Orth={agg['vel_orth_r2_mean']:.4f} | "
            f"Nuis={agg['nuis_frac_mean']:.4f}"
        )
    return summary


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Part B algorithmic extensions benchmark (R3).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--delta-b1", type=float, default=0.06)
    parser.add_argument("--delta-b2", type=float, default=0.06)
    parser.add_argument("--delta-b3", type=float, default=0.08)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--out", type=str, default="results/extensions_results.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Extensions Benchmark | device={device} | seeds={args.seeds} | steps={args.steps}")

    b1 = run_part_b1(args.seeds, args.steps, args.batch_size, args.delta_b1, args.lr, device)
    b2 = run_part_b2(args.seeds, args.steps, args.batch_size, args.delta_b2, args.lr, device)
    b3 = run_part_b3(args.seeds, args.steps, args.batch_size, args.delta_b3, args.lr, device)

    out_path = (Path(__file__).resolve().parent / args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "part_b1_so3": b1,
                "part_b2_stiefel": b2,
                "part_b3_pushbox_lroom": b3,
                "config": vars(args),
                "device": str(device),
                "elapsed_sec": round(time.time() - t0, 2),
            },
            f,
            indent=2,
        )
    print(f"\nSaved Part B extensions results to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
