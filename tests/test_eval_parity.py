#!/usr/bin/env python3
"""Unit tests verifying bench/eval_parity.py catches any structural, affinity, or tensor drift."""

import json
import os
import tempfile
import unittest

import numpy as np

from bench.eval_parity import (
    compute_lddt,
    kabsch_align,
    kabsch_rmsd,
    parse_mmcif_atoms,
    run_parity_gate,
)


def _write_synthetic_cif(path: str, prot_coords: np.ndarray, lig_coords: np.ndarray) -> None:
    lines = [
        "data_test",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
    ]
    aid = 1
    for i, xyz in enumerate(prot_coords, 1):
        lines.append(
            f"ATOM {aid} C CA ALA A {i} {xyz[0]:.4f} {xyz[1]:.4f} {xyz[2]:.4f}"
        )
        aid += 1
    for j, xyz in enumerate(lig_coords, 1):
        lines.append(
            f"HETATM {aid} C C{j} LIG B 1 {xyz[0]:.4f} {xyz[1]:.4f} {xyz[2]:.4f}"
        )
        aid += 1
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


class TestEvalParity(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(12345)
        self.prot = rng.normal(scale=12.0, size=(80, 3))
        self.lig = rng.normal(loc=2.0, scale=2.5, size=(16, 3))
        # Rigid rotation + translation (SO(3), det=+1)
        theta = 0.73
        self.R = np.array(
            [
                [np.cos(theta), -np.sin(theta), 0.0],
                [np.sin(theta), np.cos(theta), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        self.t = np.array([15.2, -8.4, 21.7])

    def test_rigid_transform_invariance(self) -> None:
        moved = self.prot @ self.R + self.t
        self.assertLess(kabsch_rmsd(moved, self.prot), 1e-10)
        self.assertAlmostEqual(compute_lddt(self.prot, moved), 1.0, places=9)

    def test_exact_and_bf16_jitter_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ref_dir = os.path.join(tmp, "ref")
            cand_dir = os.path.join(tmp, "cand")
            os.makedirs(ref_dir)
            os.makedirs(cand_dir)

            _write_synthetic_cif(os.path.join(ref_dir, "case_model_0.cif"), self.prot, self.lig)
            # Candidate rigidly rotated + tiny 0.005 A BF16 rounding noise
            rng = np.random.default_rng(99)
            p_cand = (self.prot + rng.normal(scale=0.005, size=self.prot.shape)) @ self.R + self.t
            l_cand = (self.lig + rng.normal(scale=0.005, size=self.lig.shape)) @ self.R + self.t
            _write_synthetic_cif(os.path.join(cand_dir, "case_model_0.cif"), p_cand, l_cand)

            with open(os.path.join(ref_dir, "confidence_case_model_0.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {"confidence_score": 0.912, "ptm": 0.891, "iptm": 0.873, "complex_plddt": 0.920},
                    f,
                )
            with open(os.path.join(cand_dir, "confidence_case_model_0.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {"confidence_score": 0.911, "ptm": 0.892, "iptm": 0.872, "complex_plddt": 0.919},
                    f,
                )
            with open(os.path.join(ref_dir, "affinity_case.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {"affinity_pred_value": -1.42, "affinity_probability_binary": 0.884},
                    f,
                )
            with open(os.path.join(cand_dir, "affinity_case.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {"affinity_pred_value": -1.415, "affinity_probability_binary": 0.883},
                    f,
                )
            z_ref = rng.normal(size=(32, 32, 16)).astype(np.float32)
            np.savez(os.path.join(ref_dir, "tensors.npz"), z=z_ref)
            np.savez(
                os.path.join(cand_dir, "tensors.npz"),
                z=z_ref + rng.normal(scale=1e-4, size=z_ref.shape).astype(np.float32),
            )

            passed, report = run_parity_gate(ref_dir, cand_dir)
            self.assertTrue(passed, f"Expected PASS, got {report}")
            self.assertLess(report["structure"]["ca_rmsd_angstrom"], 0.02)
            self.assertGreater(report["structure"]["all_heavy_lddt"], 0.999)

    def test_structural_drift_fails_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ref_dir = os.path.join(tmp, "ref")
            cand_dir = os.path.join(tmp, "cand")
            os.makedirs(ref_dir)
            os.makedirs(cand_dir)

            _write_synthetic_cif(os.path.join(ref_dir, "case_model_0.cif"), self.prot, self.lig)
            # Perturb ligand by 0.8 A (catastrophic docking error!)
            _write_synthetic_cif(
                os.path.join(cand_dir, "case_model_0.cif"), self.prot, self.lig + 0.8
            )
            passed, report = run_parity_gate(ref_dir, cand_dir)
            self.assertFalse(passed)
            self.assertTrue(any("ligand_rmsd" in f for f in report["failures"]))

    def test_affinity_and_tensor_drift_fail_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ref_dir = os.path.join(tmp, "ref")
            cand_dir = os.path.join(tmp, "cand")
            os.makedirs(ref_dir)
            os.makedirs(cand_dir)

            _write_synthetic_cif(os.path.join(ref_dir, "case_model_0.cif"), self.prot, self.lig)
            _write_synthetic_cif(os.path.join(cand_dir, "case_model_0.cif"), self.prot, self.lig)
            with open(os.path.join(ref_dir, "affinity_case.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {"affinity_pred_value": -1.40, "affinity_probability_binary": 0.90},
                    f,
                )
            with open(os.path.join(cand_dir, "affinity_case.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {"affinity_pred_value": -1.10, "affinity_probability_binary": 0.72},
                    f,
                )
            rng = np.random.default_rng(7)
            z = rng.normal(size=(16, 16, 8)).astype(np.float32)
            np.savez(os.path.join(ref_dir, "tensors.npz"), z=z)
            np.savez(os.path.join(cand_dir, "tensors.npz"), z=z + 0.5)

            passed, report = run_parity_gate(ref_dir, cand_dir)
            self.assertFalse(passed)
            self.assertGreaterEqual(len(report["failures"]), 3)


if __name__ == "__main__":
    unittest.main()
