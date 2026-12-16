"""R4 Two-Room Closed-Loop MPC / CEM Planning Gate (Milestone M3a).

Evaluates whether AI-JEPA's recovered Euclidean geometry improves closed-loop
MPC/CEM planning over action-conditioned LeWorldModel on the continuous
Two-Room domain Omega_2R = [-1, 1]^2 \ ([-0.08, 0.08] x {|y| > 0.28}).

Evaluates across 5 seeds (0, 1, 2, 3, 4) in:
  - Regime A (State + 2D Gaussian Nuisance, R^4): allocentric & egocentric
  - Regime B (64x64 RGB Pixels + Flickering Visual Nuisance): egocentric

Both models share identical encoders, identical offline exploration transitions,
identical training budgets, and identical CEM planner settings.

Computes representation metrics (Lin R^2, Scaled Orth R^2, Unit Orth R^2,
Nuisance Frac) and planning metrics (success_rate, final_dist, min_dist,
wall_hit_frac) split by all / cross_room / same_room, plus the deterministic
Decision Gate verdict (PASS vs FAIL per SPEC Section 4.5).

Saves results to experiments/results/tworoom_planning.json.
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
# Continuous Two-Room Environment Omega_2R
# ---------------------------------------------------------------------------

WALL_HALF_W = 0.08
DOOR_HALF_H = 0.28


def project_tworoom(z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Euclidean projection Pi_2R onto Omega_2R, returning (z_proj, hit_mask)."""
    zc = z.clamp(-1.0, 1.0)
    x, y = zc[:, 0], zc[:, 1]

    in_wall = (x.abs() < WALL_HALF_W) & (y.abs() > DOOR_HALF_H)
    d_left = x + WALL_HALF_W
    d_right = WALL_HALF_W - x
    d_lip = y.abs() - DOOR_HALF_H

    lip_best = (d_lip <= d_left) & (d_lip <= d_right)
    left_best = (~lip_best) & (d_left <= d_right)

    proj_x = torch.where(
        in_wall & (~lip_best),
        torch.where(left_best, torch.full_like(x, -WALL_HALF_W), torch.full_like(x, WALL_HALF_W)),
        x,
    )
    proj_y = torch.where(
        in_wall & lip_best,
        torch.sign(y) * DOOR_HALF_H,
        y,
    )
    z_proj = torch.stack([proj_x, proj_y], dim=-1)
    hit = ((z - z_proj).norm(dim=-1) > 1e-6)
    return z_proj, hit


def sample_tworoom(n: int, device: torch.device, margin: float = 0.0) -> torch.Tensor:
    """Uniformly sample n points inside Omega_2R."""
    pts: List[torch.Tensor] = []
    collected = 0
    while collected < n:
        batch = torch.rand(n * 2, 2, device=device) * (2.0 - 2.0 * margin) - (1.0 - margin)
        in_wall = (batch[:, 0].abs() < WALL_HALF_W + margin) & (batch[:, 1].abs() > DOOR_HALF_H - margin)
        valid = batch[~in_wall]
        pts.append(valid)
        collected += valid.shape[0]
    return torch.cat(pts, dim=0)[:n]


def smooth_drift(z: torch.Tensor) -> torch.Tensor:
    m1 = -0.35 * z[:, 0] + 0.20 * torch.sin(z[:, 1])
    m2 = -0.35 * z[:, 1] - 0.20 * torch.cos(z[:, 0])
    return torch.stack([m1, m2], dim=-1)


def ego_rotation(z: torch.Tensor, egocentric: bool) -> torch.Tensor:
    if not egocentric:
        eye = torch.eye(2, device=z.device, dtype=z.dtype)
        return eye.unsqueeze(0).expand(z.shape[0], 2, 2)
    theta = 0.8 * z[:, 0] - 0.6 * z[:, 1]
    c, s = torch.cos(theta), torch.sin(theta)
    return torch.stack([torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)], dim=-2)


def step_tworoom(
    z: torch.Tensor,
    a: torch.Tensor,
    delta: float,
    egocentric: bool,
    substeps: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Advance Two-Room dynamics with sub-stepped exact contact projection (prevents wall tunneling)."""
    dt = delta / substeps
    cur = z
    hit_any = torch.zeros(z.shape[0], dtype=torch.bool, device=z.device)
    for _ in range(substeps):
        R = ego_rotation(cur, egocentric=egocentric)
        vel = smooth_drift(cur) + torch.bmm(R, a.unsqueeze(-1)).squeeze(-1)
        cur, hit = project_tworoom(cur + dt * vel)
        hit_any = hit_any | hit
    return cur, hit_any


# ---------------------------------------------------------------------------
# Renderers (Regime A: Nonlinear R^4 State; Regime B: 64x64 RGB Pixels)
# ---------------------------------------------------------------------------

class StateTwoRoomRenderer:
    def __init__(self, device: torch.device, seed: int = 0):
        gen = torch.Generator(device="cpu").manual_seed(seed + 1337)
        mat = torch.randn(4, 4, generator=gen)
        q, _ = torch.linalg.qr(mat)
        self.W = q.to(device)
        self.device = device

    def render(self, z: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        if u is None:
            u = torch.randn(z.shape[0], 2, device=self.device)
        r2 = z[:, 0] ** 2 + z[:, 1] ** 2
        angle = 0.45 * torch.tanh(r2)
        c, s = torch.cos(angle), torch.sin(angle)
        swirl_x = c * z[:, 0] - s * z[:, 1]
        swirl_y = s * z[:, 0] + c * z[:, 1]
        w1 = swirl_x + 0.25 * torch.sin(1.5 * swirl_y)
        w2 = swirl_y + 0.20 * (w1 ** 2) - 0.15 * torch.cos(w1)
        obs = torch.cat([w1.unsqueeze(-1), w2.unsqueeze(-1), u], dim=-1)
        return obs @ self.W.T


class PixelTwoRoomRenderer:
    """GPU-vectorized 64x64 RGB renderer for Two-Room Omega_2R with flickering visual nuisance."""

    def __init__(self, img_size: int = 64, device: torch.device = torch.device("cpu")):
        self.img_size = img_size
        self.device = device
        lin = torch.linspace(-1.15, 1.15, img_size, device=device)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        gy = -gy
        self.gx = gx.unsqueeze(0)
        self.gy = gy.unsqueeze(0)

        in_box = (self.gx >= -1.0) & (self.gx <= 1.0) & (self.gy >= -1.0) & (self.gy <= 1.0)
        in_wall = (self.gx.abs() < WALL_HALF_W) & (self.gy.abs() > DOOR_HALF_H)
        self.domain_mask = (in_box & (~in_wall)).float()

    @torch.no_grad()
    def render(self, z: torch.Tensor) -> torch.Tensor:
        bsz = z.shape[0]
        dev = self.device

        bg_tint = 0.15 + 0.35 * torch.rand(bsz, 3, 1, 1, device=dev)
        freq_x = (torch.rand(bsz, 1, 1, device=dev) * 3.0 - 1.5) * math.pi
        freq_y = (torch.rand(bsz, 1, 1, device=dev) * 3.0 - 1.5) * math.pi
        phase = torch.rand(bsz, 1, 1, device=dev) * 2.0 * math.pi
        stripes = 0.12 * torch.sin(freq_x * self.gx + freq_y * self.gy + phase)

        dx = torch.rand(bsz, 1, 1, device=dev) * 2.0 - 1.0
        dy = torch.rand(bsz, 1, 1, device=dev) * 2.0 - 1.0
        dist_blob = torch.exp(-((self.gx - dx) ** 2 + (self.gy - dy) ** 2) / (2.0 * 0.25 ** 2))
        blob_col = torch.rand(bsz, 3, 1, 1, device=dev) * 0.28

        img = bg_tint + stripes.unsqueeze(1) + dist_blob.unsqueeze(1) * blob_col

        wall_tint = torch.tensor([0.08, 0.10, 0.15], device=dev).view(1, 3, 1, 1)
        dom = self.domain_mask.unsqueeze(1)
        img = dom * img + (1.0 - dom) * (0.35 * img + 0.65 * wall_tint)

        zx = z[:, 0].view(bsz, 1, 1)
        zy = z[:, 1].view(bsz, 1, 1)
        d2 = (self.gx - zx) ** 2 + (self.gy - zy) ** 2
        puck_alpha = torch.exp(-d2 / (2.0 * 0.13 ** 2)).unsqueeze(1)
        puck_col = torch.tensor([1.00, 0.90, 0.10], device=dev).view(1, 3, 1, 1)

        img = (1.0 - puck_alpha) * img + puck_alpha * puck_col
        return img.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Encoders, World Models, and Losses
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


class PixelCNNEncoder(nn.Module):
    """Identical CoordConv + Spatial-Softmax CNN encoder from pixel_benchmark."""

    def __init__(self, out_dim: int = 2, img_size: int = 64):
        super().__init__()
        lin = torch.linspace(-1.0, 1.0, img_size)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([gx, -gy], dim=0).unsqueeze(0))

        self.conv = nn.Sequential(
            nn.Conv2d(5, 32, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1),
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
        feat = self.conv(torch.cat([x, coords], dim=1))
        attn = F.softmax(feat.flatten(2), dim=-1)
        exp_x = (attn * self.pos_x).sum(dim=-1)
        exp_y = (attn * self.pos_y).sum(dim=-1)
        kp = torch.cat([exp_x, exp_y], dim=-1)
        return self.head(kp)


def sigreg_loss(h: torch.Tensor, n_slices: int = 32) -> torch.Tensor:
    device = h.device
    dirs = torch.randn(n_slices, h.shape[-1], device=device)
    dirs = F.normalize(dirs, dim=-1)
    proj = h @ dirs.T
    t_grid = torch.linspace(-3.0, 3.0, 17, device=device)
    phases = proj.unsqueeze(-1) * t_grid.view(1, 1, -1)
    cos_mean = torch.cos(phases).mean(dim=0)
    sin_mean = torch.sin(phases).mean(dim=0)
    target_cf = torch.exp(-0.5 * (t_grid ** 2)).view(1, -1)
    weights = torch.exp(-0.5 * (t_grid ** 2)).view(1, -1)
    loss = ((cos_mean - target_cf) ** 2 + sin_mean ** 2) * weights
    return loss.mean()


class LeWorldModel(nn.Module):
    def __init__(self, encoder: nn.Module, lat_dim: int = 2, act_dim: int = 2, hidden: int = 128):
        super().__init__()
        self.encoder = encoder
        self.predictor = nn.Sequential(
            nn.Linear(lat_dim + act_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, lat_dim),
        )

    def forward_loss(self, x0: torch.Tensor, x1: torch.Tensor, a: torch.Tensor, sigreg_weight: float = 0.5) -> torch.Tensor:
        h0 = self.encoder(x0)
        h1 = self.encoder(x1)
        h1_pred = self.step_latent(h0, a)
        pred_loss = F.mse_loss(h1_pred, h1)
        reg = 0.5 * (sigreg_loss(h0) + sigreg_loss(h1))
        return pred_loss + sigreg_weight * reg

    def step_latent(self, h: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return h + self.predictor(torch.cat([h, a], dim=-1))


class AIJEPAWorldModel(nn.Module):
    def __init__(self, encoder: nn.Module, delta: float, egocentric: bool = True):
        super().__init__()
        self.encoder = encoder
        self.delta = delta
        self.egocentric = egocentric
        self.drift_head = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 2))
        if egocentric:
            self.angle_head = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 1))
        else:
            self.theta = nn.Parameter(torch.zeros(1))

    def get_B(self, h: torch.Tensor) -> torch.Tensor:
        if self.egocentric:
            th = self.angle_head(h).squeeze(-1)
        else:
            th = self.theta.expand(h.shape[0])
        c, s = torch.cos(th), torch.sin(th)
        return torch.stack([torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)], dim=-2)

    def forward_loss(self, x0: torch.Tensor, x1: torch.Tensor, a: torch.Tensor, huber_tau: float = 1.0) -> torch.Tensor:
        h0 = self.encoder(x0)
        h1 = self.encoder(x1)
        vel_obs = (h1 - h0) / self.delta
        B = self.get_B(h0)
        vel_pred = self.drift_head(h0) + torch.bmm(B, a.unsqueeze(-1)).squeeze(-1)
        return F.huber_loss(vel_pred, vel_obs, delta=huber_tau, reduction="mean")

    def step_latent(self, h: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        B = self.get_B(h)
        vel = self.drift_head(h) + torch.bmm(B, a.unsqueeze(-1)).squeeze(-1)
        return h + self.delta * vel


# ---------------------------------------------------------------------------
# Offline Exploration Dataset
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_offline_dataset(
    n_trajs: int,
    traj_len: int,
    delta: float,
    egocentric: bool,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect offline random-walk transitions (z0, a, z1) in Omega_2R."""
    z0_list: List[torch.Tensor] = []
    a_list: List[torch.Tensor] = []
    z1_list: List[torch.Tensor] = []

    z = sample_tworoom(n_trajs, device)
    for _ in range(traj_len):
        a = torch.randn(n_trajs, 2, device=device).clamp(-1.5, 1.5)
        z_next, _ = step_tworoom(z, a, delta=delta, egocentric=egocentric)
        z0_list.append(z)
        a_list.append(a)
        z1_list.append(z_next)
        z = z_next

    return torch.cat(z0_list, dim=0), torch.cat(a_list, dim=0), torch.cat(z1_list, dim=0)


# ---------------------------------------------------------------------------
# Unified Fair Representation Metrics
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_representation(
    encoder: nn.Module,
    renderer,
    device: torch.device,
    n_eval: int = 2048,
) -> Dict[str, float]:
    encoder.eval()
    z = sample_tworoom(n_eval, device)
    x_a = renderer.render(z)
    x_b = renderer.render(z)
    h_a = encoder(x_a)
    h_b = encoder(x_b)

    z_np = z.cpu().numpy()
    h_np = h_a.cpu().numpy()

    zc = z_np - z_np.mean(axis=0, keepdims=True)
    hc = h_np - h_np.mean(axis=0, keepdims=True)
    ss_tot_z = float(np.sum(zc ** 2))

    # 1. Lin R^2
    H_aug = np.concatenate([h_np, np.ones((n_eval, 1))], axis=1)
    coef, _, _, _ = np.linalg.lstsq(H_aug, z_np, rcond=None)
    lin_r2 = float(1.0 - np.sum((z_np - H_aug @ coef) ** 2) / max(ss_tot_z, 1e-12))

    # 2. Scaled Orth R^2
    U, S, Vt = np.linalg.svd(hc.T @ zc, full_matrices=False)
    P = U @ Vt
    h_sub = hc @ P
    s_star = float(np.sum(S) / max(float(np.sum(h_sub ** 2)), 1e-12))
    scaled_orth_r2 = float(1.0 - np.sum((zc - s_star * h_sub) ** 2) / max(ss_tot_z, 1e-12))

    # 3. Unit Orth R^2 (c=1)
    orth_r2 = float(1.0 - np.sum((hc - zc @ P.T) ** 2) / max(ss_tot_z, 1e-12))

    # 4. Nuisance fraction
    nuis_var = 0.5 * ((h_a - h_b) ** 2).sum(dim=-1).mean().item()
    tot_var = ((h_a - h_a.mean(dim=0)) ** 2).sum(dim=-1).mean().item()
    nuis_frac = float(nuis_var / max(tot_var, 1e-12))

    return {
        "lin_r2": lin_r2,
        "scaled_orth_r2": scaled_orth_r2,
        "orth_r2": orth_r2,
        "nuis_frac": nuis_frac,
    }


# ---------------------------------------------------------------------------
# Closed-Loop MPC / CEM Planner (Batched across episodes, Symmetric)
# ---------------------------------------------------------------------------

def sample_eval_episodes(
    n_cross: int,
    n_same: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample deterministic start-goal pairs: (z_start, z_goal, is_cross_room)."""
    starts: List[torch.Tensor] = []
    goals: List[torch.Tensor] = []
    is_cross: List[bool] = []

    def sample_room(side: int, count: int) -> torch.Tensor:
        # side = -1 (left room) or +1 (right room)
        x_lo, x_hi = (-0.85, -0.25) if side < 0 else (0.25, 0.85)
        xs = torch.rand(count, device=device) * (x_hi - x_lo) + x_lo
        ys = torch.rand(count, device=device) * 1.70 - 0.85
        return torch.stack([xs, ys], dim=-1)

    # Cross-room pairs (half L->R, half R->L)
    half = n_cross // 2
    s_lr = sample_room(-1, half)
    g_lr = sample_room(+1, half)
    s_rl = sample_room(+1, n_cross - half)
    g_rl = sample_room(-1, n_cross - half)
    starts.extend([s_lr, s_rl])
    goals.extend([g_lr, g_rl])
    is_cross.extend([True] * n_cross)

    # Same-room pairs (with min separation >= 0.45)
    for idx in range(n_same):
        side = -1 if idx < n_same // 2 else +1
        while True:
            s = sample_room(side, 1)
            g = sample_room(side, 1)
            if (s - g).norm().item() >= 0.45:
                starts.append(s)
                goals.append(g)
                is_cross.append(False)
                break

    return (
        torch.cat(starts, dim=0),
        torch.cat(goals, dim=0),
        torch.tensor(is_cross, dtype=torch.bool, device=device),
    )


@torch.no_grad()
def evaluate_cem_planning(
    model: nn.Module,
    renderer,
    z_start: torch.Tensor,
    z_goal: torch.Tensor,
    is_cross: torch.Tensor,
    delta: float,
    egocentric: bool,
    horizon: int = 12,
    pop: int = 256,
    elites: int = 32,
    iters: int = 5,
    t_ep: int = 45,
    act_bound: float = 1.5,
    success_thresh: float = 0.18,
) -> Dict[str, Dict[str, float]]:
    """Run closed-loop MPC/CEM planning identically for any world model."""
    model.eval()
    E = z_start.shape[0]
    device = z_start.device

    z = z_start.clone()
    x_goal = renderer.render(z_goal)
    h_goal = model.encoder(x_goal)  # (E, 2)
    h_goal_exp = h_goal.unsqueeze(1).expand(E, pop, 2).reshape(E * pop, 2)

    dists = [((z - z_goal).norm(dim=-1))]
    wall_hits: List[torch.Tensor] = []

    for _ in range(t_ep):
        x_t = renderer.render(z)
        h_t = model.encoder(x_t)  # (E, 2)

        mean = torch.zeros(E, horizon, 2, device=device)
        std = torch.full((E, horizon, 2), 0.75, device=device)

        for _ in range(iters):
            eps = torch.randn(E, pop, horizon, 2, device=device)
            cand = (mean.unsqueeze(1) + std.unsqueeze(1) * eps).clamp(-act_bound, act_bound)

            h_cur = h_t.unsqueeze(1).expand(E, pop, 2).reshape(E * pop, 2)
            cost = torch.zeros(E * pop, device=device)
            for k in range(horizon):
                a_k = cand[:, :, k, :].reshape(E * pop, 2)
                h_cur = model.step_latent(h_cur, a_k)
                step_d2 = ((h_cur - h_goal_exp) ** 2).sum(dim=-1)
                weight = 4.0 if (k == horizon - 1) else 1.0  # sum_{k=1..H} + 3.0 terminal == 4.0 at k=H
                cost = cost + weight * step_d2

            cost = cost.view(E, pop)
            elite_idx = torch.topk(cost, k=elites, dim=1, largest=False).indices
            elite_act = torch.gather(
                cand, 1, elite_idx.unsqueeze(-1).unsqueeze(-1).expand(E, elites, horizon, 2)
            )
            mean = elite_act.mean(dim=1)
            std = elite_act.std(dim=1, unbiased=False).clamp(min=0.05)

        a0 = mean[:, 0, :].clamp(-act_bound, act_bound)
        z, hit = step_tworoom(z, a0, delta=delta, egocentric=egocentric)
        dists.append((z - z_goal).norm(dim=-1))
        wall_hits.append(hit.float())

    dist_mat = torch.stack(dists, dim=0)  # (T_ep + 1, E)
    final_dist = dist_mat[-1]             # (E,)
    min_dist = dist_mat.min(dim=0).values # (E,)
    success = (final_dist < success_thresh).float()
    hit_frac = torch.stack(wall_hits, dim=0).mean(dim=0)

    def summarize(mask: torch.Tensor) -> Dict[str, float]:
        return {
            "success_rate": float(success[mask].mean().item()),
            "final_dist": float(final_dist[mask].mean().item()),
            "min_dist": float(min_dist[mask].mean().item()),
            "wall_hit_frac": float(hit_frac[mask].mean().item()),
        }

    all_mask = torch.ones(E, dtype=torch.bool, device=device)
    return {
        "all": summarize(all_mask),
        "cross_room": summarize(is_cross),
        "same_room": summarize(~is_cross),
    }


# ---------------------------------------------------------------------------
# Training & Regime Runner
# ---------------------------------------------------------------------------

def train_and_eval_regime(
    regime_name: str,
    is_pixel: bool,
    egocentric: bool,
    seeds: List[int],
    steps: int,
    batch_size: int,
    delta: float,
    lr: float,
    horizon: int,
    t_ep: int,
    device: torch.device,
) -> Dict[str, Dict]:
    print(f"\n=== Regime: {regime_name} (pixel={is_pixel}, ego={egocentric}, steps={steps}, H={horizon}) ===")
    methods = ["lewm", "aijepa"]
    per_method_runs: Dict[str, List[Dict]] = {m: [] for m in methods}

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)

        if is_pixel:
            renderer = PixelTwoRoomRenderer(img_size=64, device=device)
        else:
            renderer = StateTwoRoomRenderer(device=device, seed=seed)

        # Shared offline exploration dataset for this seed
        z0_buf, a_buf, z1_buf = collect_offline_dataset(
            n_trajs=640, traj_len=50, delta=delta, egocentric=egocentric, device=device
        )
        n_total = z0_buf.shape[0]

        # Shared deterministic evaluation episodes for this seed
        z_start, z_goal, is_cross = sample_eval_episodes(n_cross=10, n_same=10, device=device)

        for method in methods:
            # Reset RNG per model so initialization and minibatch order are fair & reproducible
            torch.manual_seed(seed + 10000)
            np.random.seed(seed + 10000)

            encoder = PixelCNNEncoder(out_dim=2) if is_pixel else MLPEncoder(4, 128, 2)
            if method == "lewm":
                model: nn.Module = LeWorldModel(encoder, lat_dim=2, act_dim=2, hidden=128).to(device)
            else:
                model = AIJEPAWorldModel(encoder, delta=delta, egocentric=egocentric).to(device)

            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

            for _ in range(1, steps + 1):
                model.train()
                idx = torch.randint(0, n_total, (batch_size,), device=device)
                z0_b, a_b, z1_b = z0_buf[idx], a_buf[idx], z1_buf[idx]
                x0_b = renderer.render(z0_b)
                x1_b = renderer.render(z1_b)

                opt.zero_grad()
                if method == "lewm":
                    loss = model.forward_loss(x0_b, x1_b, a_b, sigreg_weight=0.5)
                else:
                    loss = model.forward_loss(x0_b, x1_b, a_b, huber_tau=1.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                scheduler.step()

            rep = evaluate_representation(model.encoder, renderer, device)
            plan = evaluate_cem_planning(
                model=model,
                renderer=renderer,
                z_start=z_start,
                z_goal=z_goal,
                is_cross=is_cross,
                delta=delta,
                egocentric=egocentric,
                horizon=horizon,
                t_ep=t_ep,
            )
            per_method_runs[method].append({"seed": seed, "repr": rep, "planning": plan})

    summary: Dict[str, Dict] = {}
    for method in methods:
        runs = per_method_runs[method]
        rep_agg: Dict[str, float] = {}
        for k in ["lin_r2", "scaled_orth_r2", "orth_r2", "nuis_frac"]:
            vals = [r["repr"][k] for r in runs]
            rep_agg[f"{k}_mean"] = float(np.mean(vals))
            rep_agg[f"{k}_std"] = float(np.std(vals))

        plan_agg: Dict[str, Dict[str, float]] = {}
        for split in ["all", "cross_room", "same_room"]:
            plan_agg[split] = {}
            for k in ["success_rate", "final_dist", "min_dist", "wall_hit_frac"]:
                vals = [r["planning"][split][k] for r in runs]
                plan_agg[split][f"{k}_mean"] = float(np.mean(vals))
                plan_agg[split][f"{k}_std"] = float(np.std(vals))

        summary[method] = {"repr": rep_agg, "planning": plan_agg, "per_seed": runs}

        cr = plan_agg["cross_room"]
        al = plan_agg["all"]
        print(
            f"{method:8s} | Rep: Lin={rep_agg['lin_r2_mean']:.4f} ScOrth={rep_agg['scaled_orth_r2_mean']:.4f} "
            f"Orth={rep_agg['orth_r2_mean']:.4f} Nuis={rep_agg['nuis_frac_mean']:.4f} | "
            f"All Succ={al['success_rate_mean']:.3f}±{al['success_rate_std']:.3f} Dist={al['final_dist_mean']:.3f} | "
            f"Cross Succ={cr['success_rate_mean']:.3f}±{cr['success_rate_std']:.3f} "
            f"Dist={cr['final_dist_mean']:.3f}±{cr['final_dist_std']:.3f} "
            f"MinD={cr['min_dist_mean']:.3f} Wall={cr['wall_hit_frac_mean']:.3f}"
        )
    return summary


# ---------------------------------------------------------------------------
# Decision Gate (SPEC Section 4.5)
# ---------------------------------------------------------------------------

def compute_decision_gate(regimes: Dict[str, Dict]) -> Dict[str, object]:
    checks = {}
    all_pass = True
    for key in ["state_ego", "pixel_ego"]:
        reg = regimes[key]
        ai = reg["aijepa"]["planning"]["cross_room"]
        lw = reg["lewm"]["planning"]["cross_room"]
        succ_ok = ai["success_rate_mean"] > lw["success_rate_mean"]
        dist_ok = ai["final_dist_mean"] < lw["final_dist_mean"]
        passed = bool(succ_ok and dist_ok)
        all_pass = all_pass and passed
        checks[key] = {
            "aijepa_cross_success": ai["success_rate_mean"],
            "lewm_cross_success": lw["success_rate_mean"],
            "success_improved": bool(succ_ok),
            "aijepa_cross_final_dist": ai["final_dist_mean"],
            "lewm_cross_final_dist": lw["final_dist_mean"],
            "final_dist_lowered": bool(dist_ok),
            "regime_pass": passed,
        }
    return {
        "verdict": "PASS" if all_pass else "FAIL",
        "rule": "PASS iff AI-JEPA strictly improves 5-seed mean cross_room success_rate AND strictly lowers 5-seed mean cross_room final_dist over LeWorldModel in BOTH state_ego and pixel_ego.",
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="R4 Two-Room Closed-Loop MPC/CEM Planning Gate.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--state-steps", type=int, default=1500)
    parser.add_argument("--pixel-steps", type=int, default=1000)
    parser.add_argument("--delta", type=float, default=0.08)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--t-ep", type=int, default=45)
    parser.add_argument("--out", type=str, default="results/tworoom_planning.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Two-Room Planning Gate | device={device} | seeds={args.seeds} | H={args.horizon} | T_ep={args.t_ep}")

    regimes: Dict[str, Dict] = {}
    regimes["state_allo"] = train_and_eval_regime(
        regime_name="State + 2D Nuisance (Allocentric)",
        is_pixel=False,
        egocentric=False,
        seeds=args.seeds,
        steps=args.state_steps,
        batch_size=512,
        delta=args.delta,
        lr=3e-3,
        horizon=args.horizon,
        t_ep=args.t_ep,
        device=device,
    )
    regimes["state_ego"] = train_and_eval_regime(
        regime_name="State + 2D Nuisance (Egocentric)",
        is_pixel=False,
        egocentric=True,
        seeds=args.seeds,
        steps=args.state_steps,
        batch_size=512,
        delta=args.delta,
        lr=3e-3,
        horizon=args.horizon,
        t_ep=args.t_ep,
        device=device,
    )
    regimes["pixel_ego"] = train_and_eval_regime(
        regime_name="64x64 RGB Pixels + Flickering Nuisance (Egocentric)",
        is_pixel=True,
        egocentric=True,
        seeds=args.seeds,
        steps=args.pixel_steps,
        batch_size=128,
        delta=args.delta,
        lr=2e-3,
        horizon=args.horizon,
        t_ep=args.t_ep,
        device=device,
    )

    gate = compute_decision_gate(regimes)
    print(f"\n=== TWO-ROOM DECISION GATE VERDICT: {gate['verdict']} ===")
    for k, v in gate["checks"].items():
        print(
            f"  {k:10s}: AI-JEPA cross succ={v['aijepa_cross_success']:.3f} vs LeWM={v['lewm_cross_success']:.3f} "
            f"| AI-JEPA cross dist={v['aijepa_cross_final_dist']:.3f} vs LeWM={v['lewm_cross_final_dist']:.3f} "
            f"-> pass={v['regime_pass']}"
        )

    out_path = (Path(__file__).resolve().parent / args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "decision_gate": gate,
                "regimes": regimes,
                "config": vars(args),
                "device": str(device),
                "elapsed_sec": round(time.time() - t0, 2),
            },
            f,
            indent=2,
        )
    print(f"\nSaved Two-Room planning results to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
