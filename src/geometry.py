"""PDB parsing, local backbone frames, Foldseek 3Di utilities, and SE(3)-invariant 3D k-NN graphs."""

from __future__ import annotations

import gzip
import math
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .utils import TDI_MASK_ID, TDI_TO_ID

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "U",
}


def fast_parse_pdb(path: Path | str) -> Tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """Parse the first chain of a PDB or gzipped PDB file -> (seq, bb [L,4,3], cb [L,3], plddt [L])."""
    p = str(path)
    opener = gzip.open if p.endswith(".gz") else open
    res_order: List[Tuple[str, str]] = []
    res_map: Dict[Tuple[str, str], dict] = {}
    first_chain: Optional[str] = None

    with opener(p, "rt", errors="ignore") as f:
        for line in f:
            if not line.startswith("ATOM  "):
                continue
            chain_id = line[21]
            if first_chain is None:
                first_chain = chain_id
            elif chain_id != first_chain:
                continue
            if line[16] not in (" ", "A"):
                continue
            aname = line[12:16].strip()
            if aname not in ("N", "CA", "C", "O", "CB"):
                continue
            rkey = (line[22:27], line[17:20])
            rec = res_map.get(rkey)
            if rec is None:
                rec = {"aa": AA3_TO_1.get(line[17:20], "X"), "atoms": {}, "bf": 0.0}
                res_map[rkey] = rec
                res_order.append(rkey)
            if aname not in rec["atoms"]:
                rec["atoms"][aname] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                if aname == "CA":
                    try:
                        rec["bf"] = float(line[60:66])
                    except ValueError:
                        rec["bf"] = 0.0

    L = len(res_order)
    seq_chars = []
    bb = np.full((L, 4, 3), np.nan, dtype=np.float32)
    cb = np.full((L, 3), np.nan, dtype=np.float32)
    plddt = np.zeros(L, dtype=np.float32)
    for i, rkey in enumerate(res_order):
        rec = res_map[rkey]
        seq_chars.append(rec["aa"])
        atoms = rec["atoms"]
        for ai, an in enumerate(("N", "CA", "C", "O")):
            if an in atoms:
                bb[i, ai] = atoms[an]
        if "CB" in atoms:
            cb[i] = atoms["CB"]
        elif "CA" in atoms:
            cb[i] = atoms["CA"]
        plddt[i] = rec["bf"]

    if L > 0 and float(np.nanmax(plddt)) <= 1.05:
        plddt = plddt * 100.0
    return "".join(seq_chars), bb, cb, plddt


def compute_local_frames(
    bb: np.ndarray,
    cb: np.ndarray,
    plddt: np.ndarray,
    valid_3d: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (u_vec [L,3], c_vec [L,3], cb_clean [L,3], plddt_clean [L]) in float16."""
    L = len(valid_3d)
    u_vec = np.zeros((L, 3), dtype=np.float32)
    c_vec = np.zeros((L, 3), dtype=np.float32)
    cb_out = np.asarray(cb, dtype=np.float32).copy()
    pl_out = np.where(valid_3d & np.isfinite(plddt), np.asarray(plddt, dtype=np.float32), 0.0)
    cb_out[~valid_3d] = np.nan

    def _norm(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        return np.where(n > 1e-6, v / np.maximum(n, 1e-6), 0.0)

    n_xyz, ca_xyz, c_xyz = bb[:, 0, :], bb[:, 1, :], bb[:, 2, :]
    has_bb = valid_3d & np.isfinite(n_xyz).all(-1) & np.isfinite(ca_xyz).all(-1) & np.isfinite(c_xyz).all(-1)
    if has_bb.any():
        c_dir = _norm(np.where(has_bb[:, None], c_xyz - ca_xyz, 0.0))
        n_dir = _norm(np.where(has_bb[:, None], n_xyz - ca_xyz, 0.0))
        bis = _norm(c_dir + n_dir)
        perp = _norm(np.cross(c_dir, n_dir))
        u_raw = -bis * math.sqrt(1.0 / 3.0) - perp * math.sqrt(2.0 / 3.0)
        u_vec = np.where(has_bb[:, None], _norm(u_raw), 0.0)

    has_ca = valid_3d & np.isfinite(ca_xyz).all(-1)
    if L >= 2:
        tan = np.zeros((L, 3), dtype=np.float32)
        if L >= 3:
            ok_mid = has_ca[2:] & has_ca[:-2]
            tan[1:-1] = np.where(ok_mid[:, None], _norm(ca_xyz[2:] - ca_xyz[:-2]), 0.0)
        if has_ca[0] and has_ca[1]:
            tan[0] = _norm(ca_xyz[1] - ca_xyz[0])
        if has_ca[-2] and has_ca[-1]:
            tan[-1] = _norm(ca_xyz[-1] - ca_xyz[-2])
        c_vec = np.where(has_ca[:, None], tan, 0.0)

    return u_vec.astype(np.float16), c_vec.astype(np.float16), cb_out.astype(np.float16), pl_out.astype(np.float16)


def mask_tdi(tdi_raw: str, plddt: np.ndarray, valid_3d: np.ndarray, plddt_thresh: float = 70.0) -> str:
    """Replace low-confidence (< plddt_thresh) or invalid residues with Foldseek mask character `#`."""
    return "".join(
        c.lower() if (valid_3d[i] and float(plddt[i]) >= plddt_thresh and c.lower() in TDI_TO_ID) else "#"
        for i, c in enumerate(tdi_raw)
    )


def encode_tdi_ids(tdi_masked: str, valid_3d: np.ndarray) -> np.ndarray:
    arr = np.full(len(tdi_masked), TDI_MASK_ID, dtype=np.uint8)
    for i, ch in enumerate(tdi_masked):
        if valid_3d[i] and ch in TDI_TO_ID:
            arr[i] = TDI_TO_ID[ch]
    return arr


def run_foldseek_3di(
    pdb_paths: List[Path],
    foldseek_bin: Path | str,
    tmp_dir: Path,
    label_fn=None,
    threads: int = 2,
    chunk_size: int = 400,
) -> Dict[str, Tuple[str, str]]:
    """Run `foldseek structureto3didescriptor` in bounded chunks -> {key: (aa_seq, tdi_seq)}."""
    if not pdb_paths:
        return {}
    if label_fn is None:
        label_fn = lambda name: name
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Tuple[str, str]] = {}
    try:
        for i0 in range(0, len(pdb_paths), chunk_size):
            chunk = pdb_paths[i0 : i0 + chunk_size]
            tsv = tmp_dir / f"c_{i0}.tsv"
            cmd = [
                str(foldseek_bin),
                "structureto3didescriptor",
                "-v",
                "0",
                "--threads",
                str(threads),
                *[str(p) for p in chunk],
                str(tsv),
            ]
            subprocess.run(cmd, check=True)
            with open(tsv, "r") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 3:
                        continue
                    key = label_fn(Path(parts[0].split()[0]).name)
                    out[key] = (parts[1].strip(), parts[2].strip())
            for ex in tmp_dir.glob(f"c_{i0}*"):
                ex.unlink()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return out


def collate_geom_batch(
    keys: Sequence[str],
    geom_dict: dict,
    max_res_len: int,
    device: str | torch.device = "cuda",
) -> Dict[str, torch.Tensor]:
    """Collate precomputed per-window geometry dictionaries into padded GPU batch tensors."""
    B = len(keys)
    cb = torch.full((B, max_res_len, 3), float("nan"), dtype=torch.float32)
    u_vec = torch.zeros((B, max_res_len, 3), dtype=torch.float32)
    c_vec = torch.zeros((B, max_res_len, 3), dtype=torch.float32)
    plddt = torch.zeros((B, max_res_len), dtype=torch.float32)
    valid_3d = torch.zeros((B, max_res_len), dtype=torch.bool)
    res_mask = torch.zeros((B, max_res_len), dtype=torch.bool)
    tdi_ids = torch.full((B, max_res_len), TDI_MASK_ID, dtype=torch.long)
    sst_ids = torch.full((B, max_res_len), -1, dtype=torch.long)

    for bi, k in enumerate(keys):
        g = geom_dict[k]
        L = min(max_res_len, int(g["valid_3d"].shape[0]))
        cb[bi, :L] = g["cb"][:L].float()
        u_vec[bi, :L] = g["u_vec"][:L].float()
        c_vec[bi, :L] = g["c_vec"][:L].float()
        plddt[bi, :L] = g["plddt"][:L].float()
        valid_3d[bi, :L] = g["valid_3d"][:L].bool()
        res_mask[bi, :L] = True
        tdi_ids[bi, :L] = g["tdi_ids"][:L].long()
        sst_ids[bi, :L] = g["sst_ids"][:L].long()

    return {
        "cb": cb.to(device),
        "u_vec": u_vec.to(device),
        "c_vec": c_vec.to(device),
        "plddt": plddt.to(device),
        "valid_3d": valid_3d.to(device),
        "res_mask": res_mask.to(device),
        "tdi_ids": tdi_ids.to(device),
        "sst_ids": sst_ids.to(device),
    }


@torch.no_grad()
def build_3d_knn_graph(
    geom: Dict[str, torch.Tensor],
    k: int = 16,
    drop_3d_mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Build a batched SE(3)-invariant 3D C-beta spatial k-NN graph (cutoff 14 A).
    Edge descriptors (32 dims): 16 Gaussian RBFs, 4 frame orientation dot products,
    6 sequence-separation encodings, and 6 confidence/burial/long-range contact flags.
    """
    cb = geom["cb"]
    u_vec = geom["u_vec"]
    c_vec = geom["c_vec"]
    plddt = geom["plddt"]
    valid_3d = geom["valid_3d"]
    res_mask = geom["res_mask"]

    if drop_3d_mask is not None:
        valid_3d = valid_3d & (~drop_3d_mask.unsqueeze(1))

    B, M, _ = cb.shape
    dev = cb.device
    v3d = valid_3d & res_mask & torch.isfinite(cb.sum(dim=-1))
    cb_safe = torch.where(v3d.unsqueeze(-1), cb, torch.zeros_like(cb))
    pl_safe = torch.where(v3d & torch.isfinite(plddt), plddt, torch.zeros_like(plddt))

    q = v3d.float() * torch.sigmoid(((pl_safe - 70.0) / 8.0).clamp(-20.0, 20.0))

    dist = torch.cdist(cb_safe, cb_safe, p=2.0)
    idx = torch.arange(M, device=dev)
    sep = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs()
    not_self = sep > 0

    pair_v3d = v3d.unsqueeze(2) & v3d.unsqueeze(1) & not_self.unsqueeze(0)
    nbr_folded = (pl_safe >= 70.0) & v3d
    burial_hits = pair_v3d & (dist < 10.0) & (sep.unsqueeze(0) >= 4) & nbr_folded.unsqueeze(1)
    b = (burial_hits.sum(dim=-1).float() / 16.0).clamp(0.0, 1.0) * v3d.float()

    long_hits = pair_v3d & (dist < 10.0) & (sep.unsqueeze(0) >= 6)
    c_long = long_hits.sum(dim=-1).float() * v3d.float()

    dist_masked = torch.where(pair_v3d & (dist < 14.0), dist, torch.full_like(dist, 1e5))
    k_cur = min(k, M)
    d_k, nbr_idx = torch.topk(dist_masked, k=k_cur, dim=-1, largest=False)
    nbr_valid = (d_k < 14.0) & v3d.unsqueeze(-1)

    if k_cur < k:
        pad_n = k - k_cur
        d_k = F.pad(d_k, (0, pad_n), value=1e5)
        nbr_idx = F.pad(nbr_idx, (0, pad_n), value=0)
        nbr_valid = F.pad(nbr_valid, (0, pad_n), value=False)

    b_idx = torch.arange(B, device=dev).view(B, 1, 1).expand(B, M, k)
    cb_j = cb_safe[b_idx, nbr_idx]
    u_j = u_vec[b_idx, nbr_idx]
    c_j = c_vec[b_idx, nbr_idx]
    q_j = q[b_idx, nbr_idx] * nbr_valid.float()
    b_j = b[b_idx, nbr_idx] * nbr_valid.float()

    r_vec = cb_j - cb_safe.unsqueeze(2)
    r_hat = r_vec / d_k.clamp(min=0.5, max=14.0).unsqueeze(-1)

    rbf_centers = torch.linspace(2.0, 14.0, 16, device=dev).view(1, 1, 1, 16)
    e_rbf = torch.exp(-0.5 * ((d_k.unsqueeze(-1) - rbf_centers) / 1.0) ** 2)

    u_i_exp = u_vec.unsqueeze(2)
    c_i_exp = c_vec.unsqueeze(2)
    e_ori = torch.cat([
        (u_i_exp * u_j).sum(dim=-1, keepdim=True),
        (u_i_exp * r_hat).sum(dim=-1, keepdim=True),
        (u_j * (-r_hat)).sum(dim=-1, keepdim=True),
        (c_i_exp * c_j).sum(dim=-1, keepdim=True),
    ], dim=-1)

    i_grid = idx.view(1, M, 1).expand(B, M, k)
    delta = (nbr_idx - i_grid).float()
    abs_d = delta.abs()
    e_seq = torch.stack([
        torch.sign(delta) * torch.log1p(abs_d) / 5.0,
        abs_d.clamp(max=32.0) / 32.0,
        (abs_d == 1.0).float(),
        ((abs_d >= 2.0) & (abs_d < 6.0)).float(),
        ((abs_d >= 6.0) & (abs_d < 24.0)).float(),
        (abs_d >= 24.0).float(),
    ], dim=-1)

    q_i_exp = q.unsqueeze(-1).expand(B, M, k)
    b_i_exp = b.unsqueeze(-1).expand(B, M, k)
    e_bio = torch.stack([
        q_i_exp,
        q_j,
        q_i_exp * q_j,
        b_i_exp,
        b_j,
        ((d_k < 8.0) & (abs_d >= 6.0) & nbr_valid).float(),
    ], dim=-1)

    edge_feat = torch.cat([e_rbf, e_ori, e_seq, e_bio], dim=-1) * nbr_valid.float().unsqueeze(-1)
    edge_feat = torch.nan_to_num(edge_feat, nan=0.0, posinf=0.0, neginf=0.0)

    f_bio = torch.stack([
        q,
        b,
        q * b,
        (c_long / 12.0).clamp(0.0, 1.0),
        v3d.float(),
        (1.0 - b) * q,
    ], dim=-1)
    u_dot_c = (u_vec * c_vec).sum(dim=-1, keepdim=True) * v3d.float().unsqueeze(-1)

    return {
        "q": q,
        "b": b,
        "valid_3d": v3d,
        "f_bio": f_bio,
        "nbr_idx": nbr_idx,
        "nbr_valid": nbr_valid,
        "edge_feat": edge_feat,
        "q_nbr": q_j,
        "u_dot_c": u_dot_c,
    }
