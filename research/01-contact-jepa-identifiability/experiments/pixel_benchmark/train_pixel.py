"""Raw-pixel 64x64 RGB contact benchmark (Milestone 3).

Renders 64x64 RGB images of the 2-Particle Contact Triangle and Non-Convex L-Room
with flickering i.i.d. random visual background nuisance (independent of state),
and trains a lightweight CNN encoder on CUDA comparing:
  - LeJEPA (SIGReg)
  - Whiten JEPA
  - AI-JEPA (ego)

Across 3 seeds (0, 1, 2), measuring:
  - Linear R^2
  - Exact Unit-Scale Orthogonal Procrustes R^2 (c = 1)
  - Nuisance Leakage Fraction (paired-nuisance ANOVA variance fraction)
  - Wall / Interior Sensitivity Ratio (finite-difference spatial sensitivity)

Saves results to experiments/results/pixel_benchmark.json.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse exact domain geometry and losses from train_aijepa.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train_aijepa import (  # noqa: E402
    compute_scaled_orth_r2,
    distance_to_boundary,
    ego_rotation,
    fit_orthogonal_procrustes,
    project_domain,
    sample_domain,
    sigreg_loss,
    smooth_drift,
    whiten_loss,
)


# ---------------------------------------------------------------------------
# GPU-Vectorized 64x64 RGB Renderer with Flickering Visual Nuisance
# ---------------------------------------------------------------------------

class PixelContactRenderer:
    """Fast GPU-vectorized 64x64 RGB renderer for Omega_triangle and Omega_L
    with strong i.i.d. flickering visual background nuisance.
    """

    def __init__(self, domain: str, img_size: int = 64, device: torch.device = torch.device("cpu")):
        self.domain = domain
        self.img_size = img_size
        self.device = device

        # Coordinate grid in [-1.15, 1.15]^2 so walls are clearly visible
        lin = torch.linspace(-1.15, 1.15, img_size, device=device)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")  # (H, W)
        # Flip y so +y is up in image coordinates
        gy = -gy
        self.gx = gx.unsqueeze(0)  # (1, H, W)
        self.gy = gy.unsqueeze(0)  # (1, H, W)

        # Static domain mask: 1 inside legal domain, 0 in forbidden obstacle/outside
        if domain == "triangle":
            in_dom = (self.gx >= -1.0) & (self.gy <= 1.0) & (self.gy >= self.gx)
        elif domain == "lroom":
            in_box = (self.gx >= -1.0) & (self.gx <= 1.0) & (self.gy >= -1.0) & (self.gy <= 1.0)
            in_cutout = (self.gx > 0.0) & (self.gy > 0.0)
            in_dom = in_box & (~in_cutout)
        else:
            raise ValueError(f"Unknown domain: {domain}")
        self.domain_mask = in_dom.float()  # (1, H, W)

    @torch.no_grad()
    def render(self, z: torch.Tensor) -> torch.Tensor:
        """Render batch of states z: (B, 2) -> RGB images (B, 3, H, W) in [0, 1]."""
        bsz = z.shape[0]
        H = W = self.img_size
        dev = self.device

        # 1. Flickering i.i.d. random visual background nuisance:
        #    random global tint + random sinusoidal stripe pattern + random distractor blob
        bg_tint = 0.15 + 0.35 * torch.rand(bsz, 3, 1, 1, device=dev)
        freq_x = (torch.rand(bsz, 1, 1, device=dev) * 3.0 - 1.5) * math.pi
        freq_y = (torch.rand(bsz, 1, 1, device=dev) * 3.0 - 1.5) * math.pi
        phase = torch.rand(bsz, 1, 1, device=dev) * 2.0 * math.pi
        stripes = 0.12 * torch.sin(freq_x * self.gx + freq_y * self.gy + phase)  # (B, H, W)

        # Random distractor blob (independent of z, cooler hue)
        dx = torch.rand(bsz, 1, 1, device=dev) * 2.0 - 1.0
        dy = torch.rand(bsz, 1, 1, device=dev) * 2.0 - 1.0
        dist_blob = torch.exp(-((self.gx - dx) ** 2 + (self.gy - dy) ** 2) / (2.0 * 0.25 ** 2))
        blob_col = torch.rand(bsz, 3, 1, 1, device=dev) * 0.28

        img = bg_tint + stripes.unsqueeze(1) + dist_blob.unsqueeze(1) * blob_col

        # Darken forbidden/wall regions slightly so arena geometry is visible
        wall_tint = torch.tensor([0.10, 0.12, 0.16], device=dev).view(1, 3, 1, 1)
        dom = self.domain_mask.unsqueeze(1)  # (1, 1, H, W)
        img = dom * img + (1.0 - dom) * (0.45 * img + 0.55 * wall_tint)

        # 2. Render crisp high-contrast physical puck at z = (z1, z2)
        zx = z[:, 0].view(bsz, 1, 1)
        zy = z[:, 1].view(bsz, 1, 1)
        d2 = (self.gx - zx) ** 2 + (self.gy - zy) ** 2
        puck_alpha = torch.exp(-d2 / (2.0 * 0.13 ** 2)).unsqueeze(1)  # (B, 1, H, W)
        puck_col = torch.tensor([1.00, 0.90, 0.10], device=dev).view(1, 3, 1, 1)

        img = (1.0 - puck_alpha) * img + puck_alpha * puck_col
        return img.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Lightweight CNN Encoder & Pixel AI-JEPA Model
# ---------------------------------------------------------------------------

class PixelCNNEncoder(nn.Module):
    """Lightweight 4-layer CoordConv + Spatial-Softmax CNN encoder: 64x64x3 -> 2D latent."""

    def __init__(self, out_dim: int = 2, img_size: int = 64):
        super().__init__()
        # Register static normalized spatial coordinate grid for CoordConv & spatial softmax
        lin = torch.linspace(-1.0, 1.0, img_size)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([gx, -gy], dim=0).unsqueeze(0))  # (1, 2, H, W)

        self.conv = nn.Sequential(
            nn.Conv2d(5, 32, kernel_size=4, stride=2, padding=1),   # 32x32
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 16x16
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # 8x8
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1),  # 8x8 spatial feature maps
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        lin8 = torch.linspace(-1.0, 1.0, 8)
        gy8, gx8 = torch.meshgrid(lin8, lin8, indexing="ij")
        self.register_buffer("pos_x", gx8.reshape(1, 1, 64))
        self.register_buffer("pos_y", (-gy8).reshape(1, 1, 64))

        self.head = nn.Sequential(
            nn.Linear(64, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        coords = self.coord_grid.expand(x.shape[0], -1, -1, -1)
        feat = self.conv(torch.cat([x, coords], dim=1))  # (B, 32, 8, 8)
        attn = F.softmax(feat.flatten(2), dim=-1)        # (B, 32, 64)
        exp_x = (attn * self.pos_x).sum(dim=-1)          # (B, 32)
        exp_y = (attn * self.pos_y).sum(dim=-1)          # (B, 32)
        kp = torch.cat([exp_x, exp_y], dim=-1)           # (B, 64)
        return self.head(kp)


class PixelLeWorldModel(nn.Module):
    """Pixel-space action-conditioned LeWorldModel baseline (encoder + 2-layer SiLU residual predictor + SIGReg)."""

    def __init__(self):
        super().__init__()
        self.encoder = PixelCNNEncoder(out_dim=2)
        self.predictor = nn.Sequential(
            nn.Linear(4, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 2),
        )

    def forward_loss(self, x0: torch.Tensor, x1: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        h0 = self.encoder(x0)
        h1 = self.encoder(x1)
        h1_pred = h0 + self.predictor(torch.cat([h0, a], dim=-1))
        return F.mse_loss(h1_pred, h1) + 0.5 * 0.5 * (sigreg_loss(h0) + sigreg_loss(h1))


class PixelAIJEPA(nn.Module):
    """Pixel-space Action-Isometric JEPA with orthogonal action frame B(h) in SO(2)."""

    def __init__(self):
        super().__init__()
        self.encoder = PixelCNNEncoder(out_dim=2)
        self.drift_head = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 2))
        self.angle_head = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 1))

    def get_B(self, h: torch.Tensor) -> torch.Tensor:
        th = self.angle_head(h).squeeze(-1)
        c, s = torch.cos(th), torch.sin(th)
        row0 = torch.stack([c, -s], dim=-1)
        row1 = torch.stack([s, c], dim=-1)
        return torch.stack([row0, row1], dim=-2)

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


# ---------------------------------------------------------------------------
# Evaluation Metrics
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_pixel_encoder(
    encoder: nn.Module,
    domain: str,
    renderer: PixelContactRenderer,
    device: torch.device,
    n_eval: int = 1024,
) -> Dict[str, float]:
    encoder.eval()
    z = sample_domain(domain, n_eval, device)

    # Render two independent flickering backgrounds for exact ANOVA nuisance leakage
    x_a = renderer.render(z)
    x_b = renderer.render(z)
    h_a = encoder(x_a)
    h_b = encoder(x_b)

    z_np = z.cpu().numpy()
    h_np = h_a.cpu().numpy()

    # 1. Linear R^2
    H_aug = np.concatenate([h_np, np.ones((n_eval, 1))], axis=1)
    coef, _, _, _ = np.linalg.lstsq(H_aug, z_np, rcond=None)
    z_hat = H_aug @ coef
    ss_tot_z = np.sum((z_np - z_np.mean(axis=0)) ** 2)
    lin_r2 = float(1.0 - np.sum((z_np - z_hat) ** 2) / ss_tot_z)

    # 2. Optimal-Scale and Unit-Scale Orthogonal Procrustes R^2
    scaled_orth_r2 = compute_scaled_orth_r2(z_np, h_np)
    Q, b = fit_orthogonal_procrustes(z_np, h_np)
    h_pred = z_np @ Q.T + b
    orth_r2 = float(1.0 - np.sum((h_np - h_pred) ** 2) / ss_tot_z)

    # 3. Nuisance Leakage Fraction: E[0.5 * ||h(z, u1) - h(z, u2)||^2] / E||h - E[h]||^2
    nuis_var = 0.5 * ((h_a - h_b) ** 2).sum(dim=-1).mean().item()
    tot_var = ((h_a - h_a.mean(dim=0)) ** 2).sum(dim=-1).mean().item()
    nuis_frac = float(nuis_var / max(tot_var, 1e-12))

    # 4. Wall / Interior spatial sensitivity via interior-directed finite differences
    #    Use fixed deterministic neutral background (zero nuisance noise) for clean sensitivity
    eps = 0.04
    e1 = torch.tensor([eps, 0.0], device=device)
    e2 = torch.tensor([0.0, eps], device=device)
    # Perturb inward so perturbed states stay strictly inside domain
    z_c = project_domain(z, domain)
    z_p1 = project_domain(z_c + e1, domain)
    z_m1 = project_domain(z_c - e1, domain)
    z_p2 = project_domain(z_c + e2, domain)
    z_m2 = project_domain(z_c - e2, domain)

    # Average over 4 random backgrounds to average out nuisance
    sens_acc = torch.zeros(n_eval, device=device)
    for _ in range(4):
        seed_state = torch.get_rng_state()
        torch.manual_seed(777)
        h_p1 = encoder(renderer.render(z_p1))
        torch.manual_seed(777)
        h_m1 = encoder(renderer.render(z_m1))
        torch.manual_seed(777)
        h_p2 = encoder(renderer.render(z_p2))
        torch.manual_seed(777)
        h_m2 = encoder(renderer.render(z_m2))
        torch.set_rng_state(seed_state)

        dz1 = (z_p1 - z_m1).norm(dim=-1).clamp(min=1e-4)
        dz2 = (z_p2 - z_m2).norm(dim=-1).clamp(min=1e-4)
        s1 = (h_p1 - h_m1).norm(dim=-1) / dz1
        s2 = (h_p2 - h_m2).norm(dim=-1) / dz2
        sens_acc += torch.sqrt(s1 ** 2 + s2 ** 2)
    sens = sens_acc / 4.0

    d_wall = distance_to_boundary(z, domain)
    near_wall = d_wall < 0.15
    interior = d_wall > 0.25
    wall_int_sens = float((sens[near_wall].mean() / sens[interior].mean().clamp(min=1e-6)).item())

    return {
        "lin_r2": lin_r2,
        "scaled_orth_r2": scaled_orth_r2,
        "orth_r2": orth_r2,
        "nuis_frac": nuis_frac,
        "wall_int_sens": wall_int_sens,
    }


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

def train_pixel_run(
    domain: str,
    method: str,
    seed: int,
    steps: int,
    batch_size: int,
    delta: float,
    lr: float,
    device: torch.device,
) -> Dict[str, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    renderer = PixelContactRenderer(domain=domain, img_size=64, device=device)

    if method in {"lejepa", "whiten"}:
        encoder = PixelCNNEncoder(out_dim=2).to(device)
        model = None
        opt = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-4)
    elif method == "lewm":
        model = PixelLeWorldModel().to(device)
        encoder = model.encoder
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    elif method == "aijepa_ego":
        model = PixelAIJEPA().to(device)
        encoder = model.encoder
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    else:
        raise ValueError(f"Unknown method: {method}")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    for _ in range(1, steps + 1):
        encoder.train()
        if model is not None:
            model.train()

        z0 = sample_domain(domain, batch_size, device)
        a = torch.randn(batch_size, 2, device=device)
        R = ego_rotation(z0, egocentric=True)
        vel = smooth_drift(z0) + torch.bmm(R, a.unsqueeze(-1)).squeeze(-1)
        z1 = project_domain(z0 + delta * vel, domain)

        x0 = renderer.render(z0)
        x1 = renderer.render(z1)

        opt.zero_grad()
        if method == "lejepa":
            h0 = encoder(x0)
            h1 = encoder(x1)
            loss = F.mse_loss(h1, h0) + 0.5 * sigreg_loss(h0)
        elif method == "whiten":
            h0 = encoder(x0)
            h1 = encoder(x1)
            loss = F.mse_loss(h1, h0) + 0.25 * whiten_loss(h0)
        elif method == "lewm":
            assert isinstance(model, PixelLeWorldModel)
            loss = model.forward_loss(x0, x1, a)
        else:
            assert model is not None
            loss = model.forward_loss(x0, x1, a, delta=delta, huber_tau=1.0)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            (model.parameters() if model is not None else encoder.parameters()), 5.0
        )
        opt.step()
        scheduler.step()

    return evaluate_pixel_encoder(encoder, domain, renderer, device, n_eval=1024)


def main() -> None:
    parser = argparse.ArgumentParser(description="Raw-pixel 64x64 RGB contact benchmark.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--delta", type=float, default=0.06)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--out", type=str, default="../results/pixel_benchmark.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Pixel Benchmark | device={device} | seeds={args.seeds} | steps={args.steps}")

    domains = ["triangle", "lroom"]
    methods = ["lejepa", "whiten", "lewm", "aijepa_ego"]
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}

    for domain in domains:
        summary[domain] = {}
        print(f"\n=== Pixel Domain: {domain} (64x64 RGB + flickering nuisance) ===")
        for method in methods:
            runs = [
                train_pixel_run(
                    domain=domain,
                    method=method,
                    seed=s,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    delta=args.delta,
                    lr=args.lr,
                    device=device,
                )
                for s in args.seeds
            ]
            agg: Dict[str, float] = {}
            for key in ["lin_r2", "scaled_orth_r2", "orth_r2", "nuis_frac", "wall_int_sens"]:
                vals = [r[key] for r in runs]
                agg[f"{key}_mean"] = float(np.mean(vals))
                agg[f"{key}_std"] = float(np.std(vals))
            summary[domain][method] = agg
            print(
                f"{method:12s} | "
                f"Lin R2={agg['lin_r2_mean']:.4f}±{agg['lin_r2_std']:.4f} | "
                f"Scaled Orth={agg['scaled_orth_r2_mean']:.4f}±{agg['scaled_orth_r2_std']:.4f} | "
                f"Unit Orth={agg['orth_r2_mean']:.4f}±{agg['orth_r2_std']:.4f} | "
                f"Nuis={agg['nuis_frac_mean']:.4f}±{agg['nuis_frac_std']:.4f} | "
                f"Wall/Int={agg['wall_int_sens_mean']:.3f}±{agg['wall_int_sens_std']:.3f}"
            )

    out_path = (Path(__file__).resolve().parent / args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": summary,
                "config": vars(args),
                "device": str(device),
                "elapsed_sec": round(time.time() - t0, 2),
            },
            f,
            indent=2,
        )
    print(f"\nSaved pixel benchmark results to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
