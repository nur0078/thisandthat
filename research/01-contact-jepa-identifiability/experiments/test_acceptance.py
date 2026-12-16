"""Black-box acceptance & regression test suite for 01-contact-jepa-identifiability.

Verifies:
1. Metric & Algebra Invariants:
   - scaled_orth_r2 invariance under isotropic scaling + translation and orthogonal rotation,
     plus rectangular d_h > d_z (d_h=8, d_z=2) clean subspace vs. extra-dimension noise.
   - SO(3) skew-symmetric matrix_exp and Cayley parameterizations produce exact SO(3)
     matrices (||B^T B - I||_F < 1e-5, det(B) = +1).
   - Stiefel polar retraction produces exact B^T B = I_{d_a} (||B^T B - I||_F < 1e-5)
     for d_lat in {4, 8}.
2. Domain Projection & Theorem 2 Determinism:
   - Exact idempotency & containment of project_domain (triangle, lroom),
     3D ordered simplex projection (project_simplex3), and Two-Room projection (project_tworoom).
   - Theorem 2 Dirichlet series c_2(t) > 0 and lag sign checks in verify_theorems.json
     (I_triangle < 0 at t=0.005, 0.030; I_triangle > 0 at t=0.050, 0.400;
      dL_bump < 0 and |dNorm_bump| < 1e-15 at all 4 lags).
3. JSON & Artifact Integrity:
   - All 6 JSON result files exist, contain lin_r2, scaled_orth_r2, orth_r2, and lewm baselines,
     and pass sanity bounds (aijepa_ego > 0.99, so3 > 0.99, stiefel > 0.99, tworoom gate logic).
   - All 5 figure PDFs and PNGs (fig1..fig5) exist and are non-empty.
   - Zero `sorry`s and zero `axiom` declarations in lean/ContactJEPA/*.lean, and `lake build` exits 0.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP_DIR.parent
RESULTS_DIR = EXP_DIR / "results"
FIGURES_DIR = ROOT_DIR / "paper" / "figures"
LEAN_DIR = ROOT_DIR / "lean"

if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import train_aijepa  # noqa: E402
import extensions_benchmark  # noqa: E402
import tworoom_planning  # noqa: E402


class TestMetricAndAlgebraInvariants(unittest.TestCase):
    def test_scaled_orth_r2_scale_translation_and_rotation_invariance(self) -> None:
        rng = np.random.default_rng(123)
        n = 512
        d_z = 2
        z = rng.normal(size=(n, d_z))
        # Ground-truth linear orthogonal embedding with slight isotropic noise
        q0, _ = np.linalg.qr(rng.normal(size=(d_z, d_z)))
        h_base = z @ q0.T + 0.02 * rng.normal(size=(n, d_z))

        base_tr = train_aijepa.compute_scaled_orth_r2(z, h_base)
        base_ext = extensions_benchmark.compute_fair_metrics(z, h_base)
        self.assertAlmostEqual(base_tr, base_ext["scaled_orth_r2"], places=10)
        self.assertGreater(base_tr, 0.99)

        # Isotropic scaling + translation: h -> 5.0 * h + b
        b = np.array([[12.3, -4.7]])
        h_scaled = 5.0 * h_base + b
        scaled_tr = train_aijepa.compute_scaled_orth_r2(z, h_scaled)
        scaled_ext = extensions_benchmark.compute_fair_metrics(z, h_scaled)
        self.assertAlmostEqual(scaled_tr, base_tr, places=10)
        self.assertAlmostEqual(scaled_ext["scaled_orth_r2"], base_tr, places=10)
        self.assertAlmostEqual(scaled_ext["lin_r2"], base_ext["lin_r2"], places=10)

        # Orthogonal rotation: h -> h @ Q.T
        q_rot, _ = np.linalg.qr(rng.normal(size=(d_z, d_z)))
        h_rot = h_base @ q_rot.T
        rot_tr = train_aijepa.compute_scaled_orth_r2(z, h_rot)
        rot_ext = extensions_benchmark.compute_fair_metrics(z, h_rot)
        self.assertAlmostEqual(rot_tr, base_tr, places=10)
        self.assertAlmostEqual(rot_ext["scaled_orth_r2"], base_tr, places=10)

        # Combined scaling + rotation + translation
        h_comb = (5.0 * h_base + b) @ q_rot.T
        comb_ext = extensions_benchmark.compute_fair_metrics(z, h_comb)
        self.assertAlmostEqual(comb_ext["scaled_orth_r2"], base_tr, places=10)

    def test_scaled_orth_r2_rectangular_subspace_vs_extra_noise(self) -> None:
        rng = np.random.default_rng(456)
        n = 600
        d_z = 2
        d_h = 8
        z = rng.uniform(-1.0, 1.0, size=(n, d_z))

        # Embed z cleanly into an 8D orthonormal subspace, then scale & rotate in R^8
        q_embed, _ = np.linalg.qr(rng.normal(size=(d_h, d_h)))
        P_true = q_embed[:, :d_z]
        h_clean = z @ P_true.T

        m_clean = extensions_benchmark.compute_fair_metrics(z, h_clean)
        self.assertAlmostEqual(m_clean["scaled_orth_r2"], 1.0, places=10)
        self.assertAlmostEqual(m_clean["subspace_orth_r2"], 1.0, places=10)
        self.assertLess(m_clean["extra_dim_frac"], 1e-12)

        # Invariant under scaling + translation + R^8 orthogonal rotation
        b8 = rng.normal(size=(1, d_h))
        q8, _ = np.linalg.qr(rng.normal(size=(d_h, d_h)))
        h_clean_xform = (5.0 * h_clean + b8) @ q8.T
        m_clean_xform = extensions_benchmark.compute_fair_metrics(z, h_clean_xform)
        self.assertAlmostEqual(m_clean_xform["scaled_orth_r2"], 1.0, places=10)
        self.assertLess(m_clean_xform["extra_dim_frac"], 1e-12)

        # Pure orthogonal extra-dimension nuisance (in complement of P_true)
        P_perp = q_embed[:, d_z:]
        h_orth_noise = h_clean + 0.5 * rng.normal(size=(n, d_h - d_z)) @ P_perp.T
        m_orth_noise = extensions_benchmark.compute_fair_metrics(z, h_orth_noise)
        # P^T h_c still recovers z cleanly, but extra_dim_frac > 0
        self.assertGreater(m_orth_noise["scaled_orth_r2"], 0.99)
        self.assertGreater(m_orth_noise["extra_dim_frac"], 0.20)

        # Strong isotropic noise across all 8 dims degrades scaled_orth_r2
        h_full_noise = h_clean + 0.8 * rng.normal(size=(n, d_h))
        m_full_noise = extensions_benchmark.compute_fair_metrics(z, h_full_noise)
        self.assertLess(m_full_noise["scaled_orth_r2"], 0.85)
        self.assertGreater(m_full_noise["extra_dim_frac"], 0.30)

    def test_so3_expm_and_cayley_produce_exact_so3(self) -> None:
        torch.manual_seed(7)
        h = torch.randn(128, 3) * 2.5
        eye3 = torch.eye(3).unsqueeze(0).expand(h.shape[0], 3, 3)

        for param in ("expm", "cayley"):
            model = extensions_benchmark.AIJEPASO3(param=param, hidden=64)
            model.eval()
            with torch.no_grad():
                B = model.get_B(h)
            self.assertEqual(B.shape, (128, 3, 3))
            ortho_err = torch.linalg.matrix_norm(torch.bmm(B.transpose(1, 2), B) - eye3, ord="fro").max().item()
            dets = torch.linalg.det(B)
            det_err = (dets - 1.0).abs().max().item()
            self.assertLess(ortho_err, 1e-5, f"SO(3) {param} orthogonality error too large: {ortho_err}")
            self.assertLess(det_err, 1e-5, f"SO(3) {param} det != +1 error: {det_err}")

        # Also test analytical ego_rotation_so3
        z3 = extensions_benchmark.sample_simplex3(128, torch.device("cpu"))
        R3 = extensions_benchmark.ego_rotation_so3(z3)
        ortho_err_r = torch.linalg.matrix_norm(torch.bmm(R3.transpose(1, 2), R3) - eye3, ord="fro").max().item()
        det_err_r = (torch.linalg.det(R3) - 1.0).abs().max().item()
        self.assertLess(ortho_err_r, 1e-5)
        self.assertLess(det_err_r, 1e-5)

    def test_stiefel_polar_retraction_orthogonality(self) -> None:
        torch.manual_seed(11)
        for d_lat in (4, 8):
            model = extensions_benchmark.AIJEPAStiefel(d_lat=d_lat, use_stiefel=True, hidden=64)
            model.eval()
            h = torch.randn(128, d_lat) * 3.0
            with torch.no_grad():
                B = model.get_B(h)
            self.assertEqual(B.shape, (128, d_lat, 2))
            eye2 = torch.eye(2).unsqueeze(0).expand(h.shape[0], 2, 2)
            btb = torch.bmm(B.transpose(1, 2), B)
            err = torch.linalg.matrix_norm(btb - eye2, ord="fro").max().item()
            self.assertLess(err, 1e-5, f"Stiefel d_lat={d_lat} B^T B != I_2 error: {err}")


class TestDomainProjectionAndTheorem2(unittest.TestCase):
    def test_project_domain_triangle_and_lroom_idempotency_and_containment(self) -> None:
        torch.manual_seed(42)
        # Wide grid + random outside points
        z_rand = torch.randn(1000, 2) * 2.5
        z_diag = torch.tensor([[0.5, -0.5], [1.5, -1.5], [-1.5, 1.5], [0.2, 0.2], [0.5, 0.3], [-0.2, -0.9]])
        z_all = torch.cat([z_rand, z_diag], dim=0)

        # Triangle: {-1 <= z1 <= z2 <= 1}
        p_tri = train_aijepa.project_domain(z_all, "triangle")
        self.assertTrue(torch.all(p_tri[:, 0] >= -1.0 - 1e-6))
        self.assertTrue(torch.all(p_tri[:, 1] <= 1.0 + 1e-6))
        self.assertTrue(torch.all(p_tri[:, 0] <= p_tri[:, 1] + 1e-6))
        p_tri_2 = train_aijepa.project_domain(p_tri, "triangle")
        self.assertLess((p_tri_2 - p_tri).abs().max().item(), 1e-6)

        # Interior/sampled triangle points remain fixed
        s_tri = train_aijepa.sample_domain("triangle", 256, torch.device("cpu"))
        self.assertLess((train_aijepa.project_domain(s_tri, "triangle") - s_tri).abs().max().item(), 1e-6)

        # L-Room: [-1, 1]^2 \ (0, 1]^2
        p_lr = train_aijepa.project_domain(z_all, "lroom")
        self.assertTrue(torch.all(p_lr >= -1.0 - 1e-6))
        self.assertTrue(torch.all(p_lr <= 1.0 + 1e-6))
        in_cutout = (p_lr[:, 0] > 1e-6) & (p_lr[:, 1] > 1e-6)
        self.assertFalse(torch.any(in_cutout).item())
        p_lr_2 = train_aijepa.project_domain(p_lr, "lroom")
        self.assertLess((p_lr_2 - p_lr).abs().max().item(), 1e-6)

        s_lr = train_aijepa.sample_domain("lroom", 256, torch.device("cpu"))
        self.assertLess((train_aijepa.project_domain(s_lr, "lroom") - s_lr).abs().max().item(), 1e-6)

    def test_project_simplex3_idempotency_and_containment(self) -> None:
        torch.manual_seed(99)
        z_rand = torch.randn(1000, 3) * 2.5
        z_edge = torch.tensor([
            [0.8, 0.2, -0.4],
            [0.5, -0.5, 0.9],
            [-0.8, 0.9, -0.5],
            [-1.5, -1.2, 1.5],
            [1.3, 1.1, 0.9],
        ])
        z_all = torch.cat([z_rand, z_edge], dim=0)
        p = extensions_benchmark.project_simplex3(z_all)
        self.assertTrue(torch.all(p[:, 0] >= -1.0 - 1e-6))
        self.assertTrue(torch.all(p[:, 2] <= 1.0 + 1e-6))
        self.assertTrue(torch.all(p[:, 0] <= p[:, 1] + 1e-6))
        self.assertTrue(torch.all(p[:, 1] <= p[:, 2] + 1e-6))

        p2 = extensions_benchmark.project_simplex3(p)
        self.assertLess((p2 - p).abs().max().item(), 1e-6)

        s3 = extensions_benchmark.sample_simplex3(256, torch.device("cpu"))
        self.assertLess((extensions_benchmark.project_simplex3(s3) - s3).abs().max().item(), 1e-6)

    def test_project_tworoom_idempotency_and_containment(self) -> None:
        torch.manual_seed(77)
        z_rand = torch.randn(1500, 2) * 2.0
        z_wall = torch.tensor([
            [0.0, 0.6],
            [0.05, -0.5],
            [-0.07, 0.30],
            [0.0, 0.29],
            [0.0, 0.0],
            [-1.4, 1.4],
        ])
        z_all = torch.cat([z_rand, z_wall], dim=0)
        p, hit = tworoom_planning.project_tworoom(z_all)

        self.assertTrue(torch.all(p >= -1.0 - 1e-6))
        self.assertTrue(torch.all(p <= 1.0 + 1e-6))
        in_wall = (p[:, 0].abs() < tworoom_planning.WALL_HALF_W - 1e-6) & (
            p[:, 1].abs() > tworoom_planning.DOOR_HALF_H + 1e-6
        )
        self.assertFalse(torch.any(in_wall).item())

        p2, hit2 = tworoom_planning.project_tworoom(p)
        self.assertLess((p2 - p).abs().max().item(), 1e-6)
        self.assertFalse(torch.any(hit2).item())

        s2r = tworoom_planning.sample_tworoom(256, torch.device("cpu"))
        ps2r, hits2r = tworoom_planning.project_tworoom(s2r)
        self.assertLess((ps2r - s2r).abs().max().item(), 1e-6)
        self.assertFalse(torch.any(hits2r).item())

    def test_theorem2_dirichlet_series_and_lag_signs(self) -> None:
        vt_path = RESULTS_DIR / "verify_theorems.json"
        self.assertTrue(vt_path.exists(), f"Missing {vt_path}")
        with open(vt_path, "r", encoding="utf-8") as f:
            vt = json.load(f)

        checks = vt["theorem_2_lag_checks"]
        by_t = {round(float(entry["t"]), 6): entry for entry in checks}
        expected_lags = [0.005, 0.03, 0.05, 0.4]
        self.assertEqual(sorted(by_t.keys()), expected_lags)

        for t_val in expected_lags:
            c2_exact = (math.sqrt(2.0) / (math.pi ** 2)) * math.exp(-(math.pi ** 2) * t_val) * (
                1.0 - math.exp(-(math.pi ** 2) * t_val)
            )
            self.assertGreater(c2_exact, 0.0)
            entry = by_t[t_val]
            self.assertAlmostEqual(entry["c2_dirichlet_exact"], c2_exact, places=12)
            self.assertLess(entry["row_sum_err"], 1e-10)
            self.assertLess(entry["dL_bump"], 0.0)
            self.assertLess(abs(entry["dNorm_bump"]), 1e-15)

        self.assertLess(by_t[0.005]["I_triangle"], 0.0)
        self.assertEqual(by_t[0.005]["I_triangle_sign"], "-")
        self.assertLess(by_t[0.03]["I_triangle"], 0.0)
        self.assertEqual(by_t[0.03]["I_triangle_sign"], "-")
        self.assertGreater(by_t[0.05]["I_triangle"], 0.0)
        self.assertEqual(by_t[0.05]["I_triangle_sign"], "+")
        self.assertGreater(by_t[0.4]["I_triangle"], 0.0)
        self.assertEqual(by_t[0.4]["I_triangle_sign"], "+")


class TestJSONAndArtifactIntegrity(unittest.TestCase):
    def _assert_has_fair_metric_keys(self, metrics: Dict[str, float], prefix: str = "") -> None:
        for base in ("lin_r2", "scaled_orth_r2", "orth_r2"):
            candidates = [f"{prefix}{base}", f"{prefix}{base}_mean"]
            self.assertTrue(
                any(k in metrics for k in candidates),
                f"Missing {candidates} in keys={list(metrics.keys())}",
            )

    def test_all_six_json_files_exist_with_fair_metrics_and_lewm(self) -> None:
        expected_files = [
            "verify_theorems.json",
            "benchmark_results.json",
            "pixel_benchmark.json",
            "second_order.json",
            "extensions_results.json",
            "tworoom_planning.json",
        ]
        loaded: Dict[str, Dict] = {}
        for name in expected_files:
            p = RESULTS_DIR / name
            self.assertTrue(p.exists(), f"Missing JSON result file: {p}")
            with open(p, "r", encoding="utf-8") as f:
                loaded[name] = json.load(f)

        # 1. verify_theorems.json
        vt = loaded["verify_theorems.json"]
        self.assertIn("theorem_1_rbm", vt)
        self.assertIn("theorem_1_ou", vt)
        self.assertIn("theorem_2_lag_checks", vt)
        self.assertGreater(vt["theorem_1_rbm"]["gap"], 0.5)

        # 2. benchmark_results.json
        br = loaded["benchmark_results.json"]["summary"]
        for dom in ("triangle", "lroom"):
            self.assertIn("lewm", br[dom])
            self.assertIn("aijepa_ego", br[dom])
            for m_metrics in br[dom].values():
                self._assert_has_fair_metric_keys(m_metrics)
            self.assertGreater(br[dom]["aijepa_ego"]["scaled_orth_r2_mean"], 0.99)
            self.assertGreater(br[dom]["aijepa_allo"]["scaled_orth_r2_mean"], 0.99)

        # 3. pixel_benchmark.json
        pb = loaded["pixel_benchmark.json"]["summary"]
        for dom in ("triangle", "lroom"):
            self.assertIn("lewm", pb[dom])
            self.assertIn("aijepa_ego", pb[dom])
            for m_metrics in pb[dom].values():
                self._assert_has_fair_metric_keys(m_metrics)
            self.assertGreater(pb[dom]["aijepa_ego"]["scaled_orth_r2_mean"], 0.99)

        # 4. second_order.json
        so = loaded["second_order.json"]["summary"]
        self.assertIn("lewm_2frame", so)
        self.assertIn("aijepa_2frame", so)
        for m_metrics in so.values():
            self._assert_has_fair_metric_keys(m_metrics, prefix="pos_")
            self._assert_has_fair_metric_keys(m_metrics, prefix="vel_")
        self.assertGreater(so["aijepa_2frame"]["pos_scaled_orth_r2_mean"], 0.97)
        self.assertGreater(so["aijepa_2frame"]["vel_scaled_orth_r2_mean"], 0.90)

        # 5. extensions_results.json
        ext = loaded["extensions_results.json"]
        b1 = ext["part_b1_so3"]
        self.assertIn("lewm", b1)
        for m_metrics in b1.values():
            self._assert_has_fair_metric_keys(m_metrics)
        self.assertGreater(b1["aijepa_so3_expm"]["scaled_orth_r2_mean"], 0.99)
        self.assertGreater(b1["aijepa_so3_cayley"]["scaled_orth_r2_mean"], 0.99)

        b2 = ext["part_b2_stiefel"]
        for dom in ("triangle", "lroom"):
            self.assertIn("lewm_d4", b2[dom])
            self.assertIn("lewm_d8", b2[dom])
            for m_metrics in b2[dom].values():
                self._assert_has_fair_metric_keys(m_metrics)
            self.assertGreater(b2[dom]["aijepa_stiefel_d4"]["scaled_orth_r2_mean"], 0.99)
            self.assertGreater(b2[dom]["aijepa_stiefel_d8"]["scaled_orth_r2_mean"], 0.99)

        b3 = ext["part_b3_pushbox_lroom"]
        self.assertIn("lewm_2frame", b3)
        for m_metrics in b3.values():
            self._assert_has_fair_metric_keys(m_metrics, prefix="pos_")
            self._assert_has_fair_metric_keys(m_metrics, prefix="vel_")
        self.assertGreater(b3["aijepa_2frame"]["pos_scaled_orth_r2_mean"], 0.98)
        self.assertGreater(b3["aijepa_2frame"]["vel_scaled_orth_r2_mean"], 0.90)

        # 6. tworoom_planning.json + deterministic gate check
        tr = loaded["tworoom_planning.json"]
        regimes = tr["regimes"]
        for rname in ("state_allo", "state_ego", "pixel_ego"):
            self.assertIn("lewm", regimes[rname])
            self.assertIn("aijepa", regimes[rname])
            self._assert_has_fair_metric_keys(regimes[rname]["lewm"]["repr"])
            self._assert_has_fair_metric_keys(regimes[rname]["aijepa"]["repr"])
            self.assertGreater(regimes[rname]["aijepa"]["repr"]["scaled_orth_r2_mean"], 0.99)

        recomputed_gate = tworoom_planning.compute_decision_gate(regimes)
        recorded_gate = tr["decision_gate"]
        self.assertEqual(recorded_gate["verdict"], recomputed_gate["verdict"])
        for k in ("state_ego", "pixel_ego"):
            self.assertEqual(
                recorded_gate["checks"][k]["regime_pass"],
                recomputed_gate["checks"][k]["regime_pass"],
            )
            self.assertAlmostEqual(
                recorded_gate["checks"][k]["aijepa_cross_success"],
                recomputed_gate["checks"][k]["aijepa_cross_success"],
                places=12,
            )
            self.assertAlmostEqual(
                recorded_gate["checks"][k]["lewm_cross_success"],
                recomputed_gate["checks"][k]["lewm_cross_success"],
                places=12,
            )
            self.assertAlmostEqual(
                recorded_gate["checks"][k]["aijepa_cross_final_dist"],
                recomputed_gate["checks"][k]["aijepa_cross_final_dist"],
                places=12,
            )
            self.assertAlmostEqual(
                recorded_gate["checks"][k]["lewm_cross_final_dist"],
                recomputed_gate["checks"][k]["lewm_cross_final_dist"],
                places=12,
            )

    def test_all_five_figures_exist_and_nonempty(self) -> None:
        stems = [
            "fig1_neumann_wall",
            "fig2_helmholtz_curl",
            "fig3_latent_embeddings",
            "fig4_fjm_trace",
            "fig5_tworoom_planning",
        ]
        for stem in stems:
            for ext in (".pdf", ".png"):
                fpath = FIGURES_DIR / f"{stem}{ext}"
                self.assertTrue(fpath.exists(), f"Missing figure: {fpath}")
                self.assertGreater(fpath.stat().st_size, 1024, f"Figure too small/empty: {fpath}")

    def test_lean_zero_sorry_zero_axiom_and_lake_build(self) -> None:
        lean_files: List[Path] = sorted((LEAN_DIR / "ContactJEPA").glob("*.lean"))
        self.assertGreaterEqual(len(lean_files), 5)
        root_lean = LEAN_DIR / "ContactJEPA.lean"
        if root_lean.exists():
            lean_files.append(root_lean)

        for lf in lean_files:
            text = lf.read_text(encoding="utf-8")
            # Strip line and block comments before checking for sorry / axiom declarations
            text_no_block = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
            text_clean = re.sub(r"--.*", "", text_no_block)
            self.assertIsNone(
                re.search(r"\bsorry\b", text_clean),
                f"Found `sorry` in {lf.name}",
            )
            self.assertIsNone(
                re.search(r"^\s*(?:private\s+|protected\s+)?axiom\b", text_clean, flags=re.MULTILINE),
                f"Found `axiom` declaration in {lf.name}",
            )

        lake_exe = Path(r"C:\Users\pande\.elan\bin\lake.exe")
        lake_cmd = str(lake_exe) if lake_exe.exists() else (shutil.which("lake") or "lake")
        proc = subprocess.run(
            [lake_cmd, "build"],
            cwd=str(LEAN_DIR),
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"`lake build` failed (exit {proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_pdflatex_zero_warnings_and_refs(self) -> None:
        paper_dir = ROOT_DIR / "paper"
        tex_path = paper_dir / "main.tex"
        pdf_path = paper_dir / "main.pdf"
        log_path = paper_dir / "main.log"
        self.assertTrue(tex_path.exists(), f"Missing {tex_path}")

        pdflatex_exe = Path(r"C:\Users\pande\AppData\Roaming\TinyTeX\bin\windows\pdflatex.exe")
        pdflatex_cmd = str(pdflatex_exe) if pdflatex_exe.exists() else (shutil.which("pdflatex") or "pdflatex")

        for pass_idx in (1, 2):
            proc = subprocess.run(
                [pdflatex_cmd, "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                cwd=str(paper_dir),
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"`pdflatex` pass {pass_idx} failed (exit {proc.returncode}):\n{proc.stdout[-2000:]}\n{proc.stderr}",
            )

        self.assertTrue(pdf_path.exists(), f"Missing {pdf_path}")
        self.assertGreater(pdf_path.stat().st_size, 10000, "main.pdf unexpectedly small")
        self.assertTrue(log_path.exists(), f"Missing {log_path}")

        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        for pat in (
            r"Warning: Citation",
            r"Warning: Reference",
            r"LaTeX Warning:.*undefined",
            r"LaTeX Warning: There were undefined references",
            r"LaTeX Warning: There were multiply-defined labels",
            r"! LaTeX Error:",
            r"! Emergency stop",
        ):
            m = re.search(pat, log_text, flags=re.IGNORECASE)
            self.assertIsNone(m, f"Found `{pat}` in main.log: {m.group(0) if m else ''}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
