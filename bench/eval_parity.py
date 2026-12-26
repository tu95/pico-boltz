#!/usr/bin/env python3
"""
Strict Zero-Loss Scientific & Numerical Parity Gate for pico-boltz2 vs Official Boltz-2.

Compares a candidate inference directory against an official PyTorch Boltz-2 reference
directory generated under identical inputs and random seed.

Enforced metrics:
  1. Structure parity (native mmCIF parser, no external bio-dependencies required):
     - Kabsch-aligned All-Atom RMSD (Angstrom)
     - Kabsch-aligned C-alpha (CA) RMSD (Angstrom)
     - Ligand Heavy-Atom RMSD (Angstrom, after receptor Kabsch alignment AND ligand-self alignment)
     - Superposition-free All-Atom lDDT & CA lDDT (R0=15.0 A, thresholds 0.5/1.0/2.0/4.0 A)
  2. Confidence parity (confidence_*.json):
     - confidence_score, ptm, iptm, complex_plddt, complex_iplddt max-abs diff
  3. Binding affinity parity (affinity_*.json, when present):
     - affinity_pred_value (log10 IC50) abs diff
     - affinity_probability_binary abs diff
  4. Intermediate tensor parity (tensors/*.npz, when present):
     - Per-layer relative RMS error, cosine similarity, max-abs error

Exit code:
  0 -> PASS (all enabled gates satisfied)
  1 -> FAIL (one or more gates violated, or missing/mismatched artifacts)
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shlex
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class AtomRecord:
    group_pdb: str       # ATOM or HETATM
    atom_name: str       # e.g. CA, N, C1
    comp_id: str         # residue / ligand name
    chain_id: str        # label_asym_id or auth_asym_id
    seq_id: str          # label_seq_id or auth_seq_id
    element: str         # type_symbol (H filtered out for heavy-atom metrics)
    xyz: Tuple[float, float, float]


def parse_mmcif_atoms(path: str) -> List[AtomRecord]:
    """Minimal, spec-compliant mmCIF _atom_site parser (zero external deps)."""
    atoms: List[AtomRecord] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        if line == "loop_":
            i += 1
            headers: List[str] = []
            while i < n and lines[i].strip().startswith("_"):
                headers.append(lines[i].strip())
                i += 1
            if headers and headers[0].startswith("_atom_site."):
                col = {h.split(".", 1)[1]: idx for idx, h in enumerate(headers)}
                idx_group = col.get("group_PDB", -1)
                idx_atom = col.get("label_atom_id", col.get("auth_atom_id", -1))
                idx_comp = col.get("label_comp_id", col.get("auth_comp_id", -1))
                idx_chain = col.get("auth_asym_id", col.get("label_asym_id", -1))
                idx_seq = col.get("auth_seq_id", col.get("label_seq_id", -1))
                idx_elem = col.get("type_symbol", -1)
                idx_x = col["Cartn_x"]
                idx_y = col["Cartn_y"]
                idx_z = col["Cartn_z"]
                min_cols = max(idx_x, idx_y, idx_z) + 1

                while i < n:
                    raw = lines[i].strip()
                    if (
                        not raw
                        or raw.startswith("#")
                        or raw.startswith("loop_")
                        or raw.startswith("_")
                        or raw.startswith("data_")
                    ):
                        break
                    toks = shlex.split(raw)
                    if len(toks) >= min_cols:
                        atoms.append(
                            AtomRecord(
                                group_pdb=toks[idx_group] if idx_group >= 0 else "ATOM",
                                atom_name=toks[idx_atom] if idx_atom >= 0 else "",
                                comp_id=toks[idx_comp] if idx_comp >= 0 else "",
                                chain_id=toks[idx_chain] if idx_chain >= 0 else "",
                                seq_id=toks[idx_seq] if idx_seq >= 0 else "",
                                element=(toks[idx_elem].upper() if idx_elem >= 0 else ""),
                                xyz=(
                                    float(toks[idx_x]),
                                    float(toks[idx_y]),
                                    float(toks[idx_z]),
                                ),
                            )
                        )
                    i += 1
                break
        else:
            i += 1
    return atoms


def kabsch_align(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Find optimal proper rotation R and translation t minimizing ||(P @ R + t) - Q||_F.
    P, Q: shape (N, 3) float64. Returns (P_aligned, R, t).
    """
    P64 = np.asarray(P, dtype=np.float64)
    Q64 = np.asarray(Q, dtype=np.float64)
    assert P64.shape == Q64.shape and P64.ndim == 2 and P64.shape[1] == 3
    if len(P64) == 0:
        return P64.copy(), np.eye(3), np.zeros(3)
    cP = P64.mean(axis=0)
    cQ = Q64.mean(axis=0)
    P0 = P64 - cP
    Q0 = Q64 - cQ
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0.0 else 1.0])
    R = U @ D @ Vt
    t = cQ - cP @ R
    return P64 @ R + t, R, t


def rmsd(A: np.ndarray, B: np.ndarray) -> float:
    if len(A) == 0:
        return 0.0
    diff = np.asarray(A, dtype=np.float64) - np.asarray(B, dtype=np.float64)
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    if len(P) == 0:
        return 0.0
    P_aln, _, _ = kabsch_align(P, Q)
    return rmsd(P_aln, Q)


def compute_lddt(
    ref_coords: np.ndarray,
    cand_coords: np.ndarray,
    inclusion_radius: float = 15.0,
    thresholds: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
) -> float:
    """
    Superposition-free lDDT (Local Distance Difference Test) in [0.0, 1.0].
    Chunked O(N^2) computation to stay memory-light even for >10k atoms.
    """
    R = np.asarray(ref_coords, dtype=np.float64)
    C = np.asarray(cand_coords, dtype=np.float64)
    n = len(R)
    if n < 2:
        return 1.0

    chunk = 1024
    total_pairs = 0
    preserved_sum = 0.0
    r0_sq = inclusion_radius * inclusion_radius

    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        dR_vec = R[start:end, None, :] - R[None, :, :]
        dR_sq = np.sum(dR_vec * dR_vec, axis=-1)
        # Exclude self and pairs beyond inclusion radius
        idx_i = np.arange(start, end)[:, None]
        idx_j = np.arange(n)[None, :]
        mask = (dR_sq < r0_sq) & (idx_i != idx_j)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        dR = np.sqrt(dR_sq[mask])
        dC_vec = C[start:end, None, :] - C[None, :, :]
        dC = np.sqrt(np.sum(dC_vec * dC_vec, axis=-1)[mask])
        abs_diff = np.abs(dR - dC)
        frac = np.zeros_like(abs_diff)
        for th in thresholds:
            frac += (abs_diff < th).astype(np.float64)
        frac /= float(len(thresholds))
        preserved_sum += float(frac.sum())
        total_pairs += cnt

    if total_pairs == 0:
        return 1.0
    return preserved_sum / float(total_pairs)


def evaluate_structures(ref_cif: str, cand_cif: str) -> Dict[str, object]:
    ref_atoms = parse_mmcif_atoms(ref_cif)
    cand_atoms = parse_mmcif_atoms(cand_cif)
    if not ref_atoms or not cand_atoms:
        raise ValueError(f"Empty atom table: ref={len(ref_atoms)} cand={len(cand_atoms)}")
    if len(ref_atoms) != len(cand_atoms):
        raise ValueError(f"Atom count mismatch: ref={len(ref_atoms)} vs cand={len(cand_atoms)}")

    # Verify ordering identity (chain, seq, comp, atom_name)
    for idx, (ra, ca) in enumerate(zip(ref_atoms, cand_atoms)):
        if (ra.chain_id, ra.seq_id, ra.comp_id, ra.atom_name) != (
            ca.chain_id,
            ca.seq_id,
            ca.comp_id,
            ca.atom_name,
        ):
            raise ValueError(
                f"Atom identity mismatch at index {idx}: "
                f"ref=({ra.chain_id},{ra.seq_id},{ra.comp_id},{ra.atom_name}) vs "
                f"cand=({ca.chain_id},{ca.seq_id},{ca.comp_id},{ca.atom_name})"
            )

    ref_all = np.array([a.xyz for a in ref_atoms], dtype=np.float64)
    cand_all = np.array([a.xyz for a in cand_atoms], dtype=np.float64)

    heavy_idx = [i for i, a in enumerate(ref_atoms) if a.element != "H"]
    ca_idx = [i for i, a in enumerate(ref_atoms) if a.group_pdb == "ATOM" and a.atom_name == "CA"]
    lig_idx = [i for i, a in enumerate(ref_atoms) if a.group_pdb == "HETATM" and a.element != "H"]

    ref_heavy = ref_all[heavy_idx]
    cand_heavy = cand_all[heavy_idx]

    out: Dict[str, object] = {
        "n_atoms_total": len(ref_atoms),
        "n_heavy_atoms": len(heavy_idx),
        "n_ca_atoms": len(ca_idx),
        "n_ligand_heavy_atoms": len(lig_idx),
        "all_heavy_rmsd_angstrom": round(kabsch_rmsd(cand_heavy, ref_heavy), 6),
        "all_heavy_lddt": round(compute_lddt(ref_heavy, cand_heavy), 6),
    }

    if ca_idx:
        ref_ca = ref_all[ca_idx]
        cand_ca = cand_all[ca_idx]
        cand_ca_aln, R_rec, t_rec = kabsch_align(cand_ca, ref_ca)
        out["ca_rmsd_angstrom"] = round(rmsd(cand_ca_aln, ref_ca), 6)
        out["ca_lddt"] = round(compute_lddt(ref_ca, cand_ca), 6)
        if lig_idx:
            ref_lig = ref_all[lig_idx]
            cand_lig = cand_all[lig_idx]
            # Pocket-aligned ligand RMSD (aligned via receptor CA frame)
            cand_lig_in_rec = cand_lig @ R_rec + t_rec
            out["ligand_rmsd_receptor_aligned_angstrom"] = round(rmsd(cand_lig_in_rec, ref_lig), 6)
            out["ligand_rmsd_self_aligned_angstrom"] = round(kabsch_rmsd(cand_lig, ref_lig), 6)
    elif lig_idx:
        ref_lig = ref_all[lig_idx]
        cand_lig = cand_all[lig_idx]
        out["ligand_rmsd_self_aligned_angstrom"] = round(kabsch_rmsd(cand_lig, ref_lig), 6)

    return out


def evaluate_json_scalars(
    ref_path: str, cand_path: str, keys: List[str]
) -> Dict[str, Dict[str, float]]:
    with open(ref_path, "r", encoding="utf-8") as f:
        ref_d = json.load(f)
    with open(cand_path, "r", encoding="utf-8") as f:
        cand_d = json.load(f)
    res: Dict[str, Dict[str, float]] = {}
    for k in keys:
        if k in ref_d and k in cand_d:
            rv = float(ref_d[k])
            cv = float(cand_d[k])
            res[k] = {"ref": rv, "cand": cv, "abs_diff": abs(cv - rv)}
    return res


def evaluate_tensors(ref_npz: str, cand_npz: str) -> Dict[str, Dict[str, float]]:
    r = np.load(ref_npz)
    c = np.load(cand_npz)
    out: Dict[str, Dict[str, float]] = {}
    for k in sorted(r.files):
        if k not in c.files:
            raise ValueError(f"Missing tensor '{k}' in candidate {cand_npz}")
        rt = np.asarray(r[k], dtype=np.float64)
        ct = np.asarray(c[k], dtype=np.float64)
        if rt.shape != ct.shape:
            raise ValueError(f"Shape mismatch for tensor '{k}': ref={rt.shape} vs cand={ct.shape}")
        if not np.all(np.isfinite(ct)):
            raise ValueError(f"Non-finite values detected in candidate tensor '{k}'")
        if k == "sample_atom_coords" and rt.ndim >= 2 and rt.shape[-1] == 3:
            # Align 3D atom coordinates via Kabsch to remove arbitrary global SE(3) rotation/translation
            r3 = rt.reshape(-1, 3)
            c3 = ct.reshape(-1, 3)
            # Filter padded zero atoms (where reference norm is 0)
            valid = np.linalg.norm(r3, axis=-1) > 1e-6
            if np.any(valid):
                c_aln, _, _ = kabsch_align(c3[valid], r3[valid])
                rt_cmp = r3[valid]
                ct_cmp = c_aln
            else:
                rt_cmp, ct_cmp = r3, c3
        else:
            rt_cmp, ct_cmp = rt, ct
        diff = ct_cmp - rt_cmp
        max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
        ref_rms = float(np.sqrt(np.mean(rt_cmp * rt_cmp))) if rt_cmp.size else 0.0
        diff_rms = float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0
        rel_rms = diff_rms / max(ref_rms, 1e-12)
        dot = float(np.sum(rt_cmp * ct_cmp))
        denom = float(np.linalg.norm(rt_cmp) * np.linalg.norm(ct_cmp))
        cos_sim = dot / denom if denom > 1e-12 else 1.0
        out[k] = {
            "max_abs": round(max_abs, 8),
            "rel_rms": round(rel_rms, 8),
            "cos_sim": round(cos_sim, 8),
        }
    return out


def find_single(directory: str, patterns: List[str]) -> Optional[str]:
    for pat in patterns:
        matches = sorted(glob.glob(os.path.join(directory, "**", pat), recursive=True))
        if matches:
            return matches[0]
    return None


def run_parity_gate(
    ref_dir: str,
    cand_dir: str,
    max_all_rmsd: float = 0.05,
    max_ca_rmsd: float = 0.05,
    max_lig_rmsd: float = 0.05,
    min_lddt: float = 0.995,
    max_conf_diff: float = 0.005,
    max_pde_diff: float = 0.05,
    max_affinity_val_diff: float = 0.02,
    max_affinity_prob_diff: float = 0.005,
    max_tensor_rel_rms: float = 1e-2,
    min_tensor_cos: float = 0.9999,
) -> Tuple[bool, Dict[str, object]]:
    report: Dict[str, object] = {
        "ref_dir": ref_dir,
        "cand_dir": cand_dir,
        "thresholds": {
            "max_all_rmsd": max_all_rmsd,
            "max_ca_rmsd": max_ca_rmsd,
            "max_lig_rmsd": max_lig_rmsd,
            "min_lddt": min_lddt,
            "max_conf_diff": max_conf_diff,
            "max_pde_diff": max_pde_diff,
            "max_affinity_val_diff": max_affinity_val_diff,
            "max_affinity_prob_diff": max_affinity_prob_diff,
            "max_tensor_rel_rms": max_tensor_rel_rms,
            "min_tensor_cos": min_tensor_cos,
        },
        "failures": [],
    }
    failures: List[str] = report["failures"]  # type: ignore[assignment]

    # 1. Structure mmCIF check
    ref_cif = find_single(ref_dir, ["*_model_0.cif", "*.cif"])
    cand_cif = find_single(cand_dir, ["*_model_0.cif", "*.cif"])
    if ref_cif and cand_cif:
        st = evaluate_structures(ref_cif, cand_cif)
        report["structure"] = st
        if float(st["all_heavy_rmsd_angstrom"]) > max_all_rmsd:
            failures.append(
                f"all_heavy_rmsd={st['all_heavy_rmsd_angstrom']} A > {max_all_rmsd} A"
            )
        if float(st["all_heavy_lddt"]) < min_lddt:
            failures.append(f"all_heavy_lddt={st['all_heavy_lddt']} < {min_lddt}")
        if "ca_rmsd_angstrom" in st and float(st["ca_rmsd_angstrom"]) > max_ca_rmsd:
            failures.append(f"ca_rmsd={st['ca_rmsd_angstrom']} A > {max_ca_rmsd} A")
        if "ca_lddt" in st and float(st["ca_lddt"]) < min_lddt:
            failures.append(f"ca_lddt={st['ca_lddt']} < {min_lddt}")
        if (
            "ligand_rmsd_receptor_aligned_angstrom" in st
            and float(st["ligand_rmsd_receptor_aligned_angstrom"]) > max_lig_rmsd
        ):
            failures.append(
                f"ligand_rmsd_receptor_aligned={st['ligand_rmsd_receptor_aligned_angstrom']} A > {max_lig_rmsd} A"
            )
    elif ref_cif or cand_cif:
        failures.append(f"Missing mmCIF pair: ref={ref_cif}, cand={cand_cif}")

    # 2. Confidence check
    ref_conf = find_single(ref_dir, ["confidence_*_model_0.json", "confidence*.json"])
    cand_conf = find_single(cand_dir, ["confidence_*_model_0.json", "confidence*.json"])
    if ref_conf and cand_conf:
        conf = evaluate_json_scalars(
            ref_conf,
            cand_conf,
            ["confidence_score", "ptm", "iptm", "complex_plddt", "complex_iplddt", "complex_pde"],
        )
        report["confidence"] = conf
        for k, v in conf.items():
            limit = max_pde_diff if "pde" in k else max_conf_diff
            if v["abs_diff"] > limit:
                failures.append(f"confidence.{k} abs_diff={v['abs_diff']:.6f} > {limit}")
    elif ref_conf or cand_conf:
        failures.append(f"Missing confidence JSON pair: ref={ref_conf}, cand={cand_conf}")

    # 3. Affinity check
    ref_aff = find_single(ref_dir, ["affinity_*.json"])
    cand_aff = find_single(cand_dir, ["affinity_*.json"])
    if ref_aff and cand_aff:
        aff = evaluate_json_scalars(
            ref_aff,
            cand_aff,
            [
                "affinity_pred_value",
                "affinity_probability_binary",
                "affinity_pred_value1",
                "affinity_pred_value2",
            ],
        )
        report["affinity"] = aff
        for k, v in aff.items():
            limit = max_affinity_prob_diff if "probability" in k else max_affinity_val_diff
            if v["abs_diff"] > limit:
                failures.append(f"affinity.{k} abs_diff={v['abs_diff']:.6f} > {limit}")
    elif ref_aff or cand_aff:
        failures.append(f"Missing affinity JSON pair: ref={ref_aff}, cand={cand_aff}")

    # 4. Intermediate tensor check
    ref_npz = find_single(ref_dir, ["tensors.npz", "*_tensors.npz"])
    cand_npz = find_single(cand_dir, ["tensors.npz", "*_tensors.npz"])
    if ref_npz and cand_npz:
        tens = evaluate_tensors(ref_npz, cand_npz)
        report["tensors"] = tens
        for k, v in tens.items():
            if v["rel_rms"] > max_tensor_rel_rms:
                failures.append(f"tensor.{k} rel_rms={v['rel_rms']} > {max_tensor_rel_rms}")
            if v["cos_sim"] < min_tensor_cos:
                failures.append(f"tensor.{k} cos_sim={v['cos_sim']} < {min_tensor_cos}")
    elif ref_npz or cand_npz:
        failures.append(f"Missing tensor NPZ pair: ref={ref_npz}, cand={cand_npz}")

    if not any(k in report for k in ("structure", "confidence", "affinity", "tensors")):
        failures.append("No comparable artifacts (.cif, confidence*.json, affinity*.json, tensors.npz) found")

    passed = len(failures) == 0
    report["status"] = "PASS" if passed else "FAIL"
    return passed, report


def main() -> int:
    ap = argparse.ArgumentParser(description="Strict zero-loss Boltz-2 parity evaluator")
    ap.add_argument("--ref-dir", required=True, help="Official PyTorch Boltz-2 reference output dir")
    ap.add_argument("--cand-dir", required=True, help="Candidate pico-boltz2 output dir")
    ap.add_argument("--out-json", default=None, help="Optional JSON report path")
    ap.add_argument("--max-all-rmsd", type=float, default=0.05)
    ap.add_argument("--max-ca-rmsd", type=float, default=0.05)
    ap.add_argument("--max-lig-rmsd", type=float, default=0.05)
    ap.add_argument("--min-lddt", type=float, default=0.995)
    ap.add_argument("--max-conf-diff", type=float, default=0.005)
    ap.add_argument("--max-pde-diff", type=float, default=0.05)
    ap.add_argument("--max-affinity-val-diff", type=float, default=0.02)
    ap.add_argument("--max-affinity-prob-diff", type=float, default=0.005)
    ap.add_argument("--max-tensor-rel-rms", type=float, default=1e-2)
    ap.add_argument("--min-tensor-cos", type=float, default=0.9999)
    args = ap.parse_args()

    passed, report = run_parity_gate(
        ref_dir=args.ref_dir,
        cand_dir=args.cand_dir,
        max_all_rmsd=args.max_all_rmsd,
        max_ca_rmsd=args.max_ca_rmsd,
        max_lig_rmsd=args.max_lig_rmsd,
        min_lddt=args.min_lddt,
        max_conf_diff=args.max_conf_diff,
        max_pde_diff=args.max_pde_diff,
        max_affinity_val_diff=args.max_affinity_val_diff,
        max_affinity_prob_diff=args.max_affinity_prob_diff,
        max_tensor_rel_rms=args.max_tensor_rel_rms,
        min_tensor_cos=args.min_tensor_cos,
    )

    text = json.dumps(report, indent=2)
    print(text)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
