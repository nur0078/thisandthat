"""Second-order / underactuated mechanical system ablation (Milestone 4).

Evaluates bounded 2D double-integrator dynamics (q, v) on the Contact Triangle
where actions enter acceleration (q'' = -gamma v + m(q) + R(q) a_t) rather than
position, and observations x_t = g(q_t, u_t) contain only nonlinearly warped
position plus 2D i.i.d. Gaussian nuisance.

Compares across 3 seeds (0, 1, 2):
  1. LeJEPA (1-frame)        : single-frame passive alignment + SIGReg
  2. LeJEPA (2-frame)        : 2-frame stacked encoder (x_{t-1}, x_t) + SIGReg
  3. AI-JEPA (1-frame)       : first-order velocity loss (ablation without lifting)
  4. AI-JEPA (2-frame lifted): shared position encoder h_t = f(x_t) trained with
                               second-order acceleration Huber loss
                               (h_{t+1} - 2 h_t + h_{t-1}) / delta^2
                               and orthogonal action head B(h_t) in SO(2).

Saves results to experiments/results/second_order.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_aijepa import (
    MLPEncoder,
    NonlinearRenderer,
    compute_scaled_orth_r2,
    ego_rotation,
    fit_orthogonal_procrustes,
    project_domain,
    sample_domain,
    sigreg_loss,
    smooth_drift,
)


# ---------------------------------------------------------------------------
# Bounded 2D Double-Integrator Contact Dynamics
# ---------------------------------------------------------------------------

def step_double_integrator(
    q: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    delta: float,
    domain: str = "triangle",
    damping: float = 1.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """One semi-implicit Euler step with contact projection and velocity damping."""
    R = ego_rotation(q, egocentric=True)
    acc = -damping * v + smooth_drift(q) + torch.bmm(R, a.unsqueeze(-1)).squeeze(-1)
    v_next = v + delta * acc
    q_raw = q + delta * v_next
    q_next = project_domain(q_raw, domain)

    # Elastic/damped reflection on contact (reverse component lost to projection)
    hit = ((q_raw - q_next).norm(dim=-1, keepdim=True) > 1e-6)
    v_eff = (q_next - q) / delta
    v_next = torch.where(hit, 0.5 * v_eff, v_next)
    return q_next, v_next


def sample_second_order_triplets(
    batch_size: int,
    delta: float,
    renderer: NonlinearRenderer,
    device: torch.device,
    domain: str = "triangle",
) -> Dict[str, torch.Tensor]:
    """Sample consecutive triplets (t-1, t, t+1) under second-order contact dynamics."""
    q_prev = sample_domain(domain, batch_size, device)
    v_prev = torch.randn(batch_size, 2, device=device) * 0.6
    a_prev = torch.randn(batch_size, 2, device=device)

    q_curr, v_curr = step_double_integrator(q_prev, v_prev, a_prev, delta, domain=domain)
    a_curr = torch.randn(batch_size, 2, device=device)
    q_next, v_next = step_double_integrator(q_curr, v_curr, a_curr, delta, domain=domain)

    u_prev = torch.randn(batch_size, 2, device=device)
    u_curr = torch.randn(batch_size, 2, device=device)
    u_next = torch.randn(batch_size, 2, device=device)

    x_prev = renderer(q_prev, u_prev)
    x_curr = renderer(q_curr, u_curr)
    x_next = renderer(q_next, u_next)

    return {
        "q_prev": q_prev,
        "q_curr": q_curr,
        "q_next": q_next,
        "v_curr": v_curr,
        "v_fd": (q_curr - q_prev) / delta,
        "a_curr": a_curr,
        "x_prev": x_prev,
        "x_curr": x_curr,
        "x_next": x_next,
        "u_curr": u_curr,
    }


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class SecondOrderAIJEPA(nn.Module):
    """Shared position encoder h_t = f(x_t) trained via 2-frame lifted acceleration loss."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.encoder = MLPEncoder(4, hidden, 2)
        # Drift / Coriolis / damping head depends on lifted state (h_t, v_hat_t)
        self.acc_drift_head = nn.Sequential(
            nn.Linear(4, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, 2),
        )
        self.angle_head = nn.Sequential(
            nn.Linear(2, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def get_B(self, h: torch.Tensor) -> torch.Tensor:
        th = self.angle_head(h).squeeze(-1)
        c, s = torch.cos(th), torch.sin(th)
        row0 = torch.stack([c, -s], dim=-1)
        row1 = torch.stack([s, c], dim=-1)
        return torch.stack([row0, row1], dim=-2)

    def forward_loss(
        self,
        x_prev: torch.Tensor,
        x_curr: torch.Tensor,
        x_next: torch.Tensor,
        a_curr: torch.Tensor,
        delta: float,
        huber_tau: float = 1.5,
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
        return F.huber_loss(acc_pred, acc_obs, delta=huber_tau, reduction="mean")


class LeWorldModel2Frame(nn.Module):
    """2-frame stacked LeWorldModel baseline: MLPEncoder(8, 128, 4) + action-conditioned residual predictor + SIGReg."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.encoder = MLPEncoder(8, hidden, 4)
        self.predictor = nn.Sequential(
            nn.Linear(6, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 4),
        )

    def forward_loss(
        self,
        x_prev: torch.Tensor,
        x_curr: torch.Tensor,
        x_next: torch.Tensor,
        a_curr: torch.Tensor,
    ) -> torch.Tensor:
        h0 = self.encoder(torch.cat([x_prev, x_curr], dim=-1))
        h1 = self.encoder(torch.cat([x_curr, x_next], dim=-1))
        h1_pred = h0 + self.predictor(torch.cat([h0, a_curr], dim=-1))
        return F.mse_loss(h1_pred, h1) + 0.5 * 0.5 * (sigreg_loss(h0) + sigreg_loss(h1))


class FirstOrderAIJEPA1Frame(nn.Module):
    """1-frame first-order AI-JEPA baseline (no velocity lifting)."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.encoder = MLPEncoder(4, hidden, 2)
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
        x_curr: torch.Tensor,
        x_next: torch.Tensor,
        a_curr: torch.Tensor,
        delta: float,
    ) -> torch.Tensor:
        h0 = self.encoder(x_curr)
        h1 = self.encoder(x_next)
        vel_obs = (h1 - h0) / delta
        B = self.get_B(h0)
        vel_pred = self.drift_head(h0) + torch.bmm(B, a_curr.unsqueeze(-1)).squeeze(-1)
        return F.huber_loss(vel_pred, vel_obs, delta=1.5, reduction="mean")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def linear_r2(src: np.ndarray, tgt: np.ndarray) -> float:
    H = np.concatenate([src, np.ones((src.shape[0], 1))], axis=1)
    coef, _, _, _ = np.linalg.lstsq(H, tgt, rcond=None)
    pred = H @ coef
    ss_tot = np.sum((tgt - tgt.mean(axis=0)) ** 2)
    return float(1.0 - np.sum((tgt - pred) ** 2) / ss_tot)


def orth_procrustes_r2(z: np.ndarray, h: np.ndarray) -> float:
    """Unit-scale semi-orthogonal Procrustes R^2 (c = 1, SPEC Section 4.1)."""
    zc = z - z.mean(axis=0)
    hc = h - h.mean(axis=0)
    ss_tot = float(np.sum(zc ** 2))
    U, _, Vt = np.linalg.svd(hc.T @ zc, full_matrices=False)
    P = U @ Vt
    return float(1.0 - np.sum((hc - zc @ P.T) ** 2) / max(ss_tot, 1e-12))


def subspace_orth_procrustes_r2(z: np.ndarray, h: np.ndarray) -> float:
    """Unit-scale aligned subspace R^2 (ignoring extra orthogonal dims when d_h > d_z)."""
    zc = z - z.mean(axis=0)
    hc = h - h.mean(axis=0)
    ss_tot = float(np.sum(zc ** 2))
    U, _, Vt = np.linalg.svd(hc.T @ zc, full_matrices=False)
    P = U @ Vt
    return float(1.0 - np.sum((hc @ P - zc) ** 2) / max(ss_tot, 1e-12))


@torch.no_grad()
def evaluate_second_order(
    method: str,
    encoder: nn.Module,
    renderer: NonlinearRenderer,
    delta: float,
    device: torch.device,
    n_eval: int = 2048,
) -> Dict[str, float]:
    encoder.eval()
    batch = sample_second_order_triplets(n_eval, delta, renderer, device)
    q_np = batch["q_curr"].cpu().numpy()
    v_np = batch["v_fd"].cpu().numpy()

    if method in {"lejepa_2frame", "lewm_2frame"}:
        z_rep = encoder(torch.cat([batch["x_prev"], batch["x_curr"]], dim=-1)).cpu().numpy()
        pos_lin_r2 = linear_r2(z_rep, q_np)
        vel_lin_r2 = linear_r2(z_rep, v_np)
        pos_scaled_orth_r2 = compute_scaled_orth_r2(q_np, z_rep)
        vel_scaled_orth_r2 = compute_scaled_orth_r2(v_np, z_rep)
        pos_orth_r2 = orth_procrustes_r2(q_np, z_rep)
        vel_orth_r2 = orth_procrustes_r2(v_np, z_rep)
        pos_subspace_orth_r2 = subspace_orth_procrustes_r2(q_np, z_rep)
        vel_subspace_orth_r2 = subspace_orth_procrustes_r2(v_np, z_rep)

        # Nuisance leakage via paired resampling
        u_alt = torch.randn(n_eval, 2, device=device)
        x_curr_alt = renderer(batch["q_curr"], u_alt)
        h_orig = encoder(torch.cat([batch["x_prev"], batch["x_curr"]], dim=-1))
        h_alt = encoder(torch.cat([batch["x_prev"], x_curr_alt], dim=-1))
        nuis_var = 0.5 * ((h_orig - h_alt) ** 2).sum(dim=-1).mean().item()
        tot_var = ((h_orig - h_orig.mean(dim=0)) ** 2).sum(dim=-1).mean().item()
        nuis_frac = float(nuis_var / max(tot_var, 1e-12))
    else:
        h_prev = encoder(batch["x_prev"])
        h_curr = encoder(batch["x_curr"])
        v_hat = ((h_curr - h_prev) / delta).cpu().numpy()
        h_np = h_curr.cpu().numpy()

        pos_lin_r2 = linear_r2(h_np, q_np)
        pos_scaled_orth_r2 = compute_scaled_orth_r2(q_np, h_np)
        pos_orth_r2 = orth_procrustes_r2(q_np, h_np)
        pos_subspace_orth_r2 = pos_orth_r2
        if method == "lejepa_1frame":
            # Single-frame representation has no access to x_{t-1}
            vel_lin_r2 = linear_r2(h_np, v_np)
            vel_scaled_orth_r2 = compute_scaled_orth_r2(v_np, h_np)
            vel_orth_r2 = orth_procrustes_r2(v_np, h_np)
        else:
            vel_lin_r2 = linear_r2(v_hat, v_np)
            vel_scaled_orth_r2 = compute_scaled_orth_r2(v_np, v_hat)
            vel_orth_r2 = orth_procrustes_r2(v_np, v_hat)
        vel_subspace_orth_r2 = vel_orth_r2

        u_alt = torch.randn(n_eval, 2, device=device)
        h_alt = encoder(renderer(batch["q_curr"], u_alt))
        nuis_var = 0.5 * ((h_curr - h_alt) ** 2).sum(dim=-1).mean().item()
        tot_var = ((h_curr - h_curr.mean(dim=0)) ** 2).sum(dim=-1).mean().item()
        nuis_frac = float(nuis_var / max(tot_var, 1e-12))

    return {
        "pos_lin_r2": pos_lin_r2,
        "pos_scaled_orth_r2": pos_scaled_orth_r2,
        "pos_orth_r2": pos_orth_r2,
        "pos_subspace_orth_r2": pos_subspace_orth_r2,
        "vel_lin_r2": vel_lin_r2,
        "vel_scaled_orth_r2": vel_scaled_orth_r2,
        "vel_orth_r2": vel_orth_r2,
        "vel_subspace_orth_r2": vel_subspace_orth_r2,
        "nuis_frac": nuis_frac,
    }


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

def train_run(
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
    renderer = NonlinearRenderer(device=device, seed=seed)

    if method == "lejepa_1frame":
        encoder = MLPEncoder(4, 128, 2).to(device)
        model = None
        opt = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-4)
    elif method == "lejepa_2frame":
        encoder = MLPEncoder(8, 128, 4).to(device)
        model = None
        opt = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-4)
    elif method == "lewm_2frame":
        model = LeWorldModel2Frame(hidden=128).to(device)
        encoder = model.encoder
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    elif method == "aijepa_1frame":
        model = FirstOrderAIJEPA1Frame(hidden=128).to(device)
        encoder = model.encoder
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    elif method == "aijepa_2frame":
        model = SecondOrderAIJEPA(hidden=128).to(device)
        encoder = model.encoder
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    else:
        raise ValueError(f"Unknown method: {method}")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    for _ in range(1, steps + 1):
        encoder.train()
        if model is not None:
            model.train()

        batch = sample_second_order_triplets(batch_size, delta, renderer, device)
        opt.zero_grad()

        if method == "lejepa_1frame":
            h0 = encoder(batch["x_curr"])
            h1 = encoder(batch["x_next"])
            loss = F.mse_loss(h1, h0) + 0.5 * sigreg_loss(h0)
        elif method == "lejepa_2frame":
            h0 = encoder(torch.cat([batch["x_prev"], batch["x_curr"]], dim=-1))
            h1 = encoder(torch.cat([batch["x_curr"], batch["x_next"]], dim=-1))
            loss = F.mse_loss(h1, h0) + 0.5 * sigreg_loss(h0)
        elif method == "lewm_2frame":
            assert isinstance(model, LeWorldModel2Frame)
            loss = model.forward_loss(
                batch["x_prev"], batch["x_curr"], batch["x_next"], batch["a_curr"]
            )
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

    return evaluate_second_order(method, encoder, renderer, delta, device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Second-order double-integrator velocity-lifting ablation.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--delta", type=float, default=0.08)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--out", type=str, default="results/second_order.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Second-Order Ablation | device={device} | seeds={args.seeds} | steps={args.steps}")

    methods = ["lejepa_1frame", "lejepa_2frame", "lewm_2frame", "aijepa_1frame", "aijepa_2frame"]
    summary: Dict[str, Dict[str, float]] = {}

    for method in methods:
        runs = [
            train_run(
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
        for key in [
            "pos_lin_r2",
            "pos_scaled_orth_r2",
            "pos_orth_r2",
            "pos_subspace_orth_r2",
            "vel_lin_r2",
            "vel_scaled_orth_r2",
            "vel_orth_r2",
            "vel_subspace_orth_r2",
            "nuis_frac",
        ]:
            vals = [r[key] for r in runs]
            agg[f"{key}_mean"] = float(np.mean(vals))
            agg[f"{key}_std"] = float(np.std(vals))
        summary[method] = agg
        print(
            f"{method:14s} | "
            f"Pos Lin={agg['pos_lin_r2_mean']:.4f}±{agg['pos_lin_r2_std']:.4f} | "
            f"Pos ScOrth={agg['pos_scaled_orth_r2_mean']:.4f}±{agg['pos_scaled_orth_r2_std']:.4f} | "
            f"Pos Orth={agg['pos_orth_r2_mean']:.4f}±{agg['pos_orth_r2_std']:.4f} | "
            f"Vel Lin={agg['vel_lin_r2_mean']:.4f}±{agg['vel_lin_r2_std']:.4f} | "
            f"Vel ScOrth={agg['vel_scaled_orth_r2_mean']:.4f}±{agg['vel_scaled_orth_r2_std']:.4f} | "
            f"Vel Orth={agg['vel_orth_r2_mean']:.4f}±{agg['vel_orth_r2_std']:.4f} | "
            f"Nuis={agg['nuis_frac_mean']:.4f}±{agg['nuis_frac_std']:.4f}"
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
    print(f"\nSaved second-order ablation results to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
