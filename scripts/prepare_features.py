#!/usr/bin/env python3
"""
Extract 3D structural geometry (C-beta frames, Foldseek 3Di, ProSST-2048 structure tokens)
and quantized multi-expert features (ProSST-2048 L11, SaProt-650M L31, SaProt-1.3B L61)
for training, evaluation, or proteome-scale scoring with 3D-VESM.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import ctypes
import gc
import gzip
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer, EsmForMaskedLM

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.geometry import (  # noqa: E402
    compute_local_frames,
    encode_tdi_ids,
    fast_parse_pdb,
    mask_tdi,
    run_foldseek_3di,
)
from src.prosst_quantizer import ProSSTQuantizer  # noqa: E402
from src.stores import append_quantized_seq  # noqa: E402
from src.utils import (  # noqa: E402
    AA20,
    AA_TO_IDX,
    build_saprot_aa_group_ids,
    keep_rotary_fp32,
)


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def load_fasta(path: Path) -> Dict[str, str]:
    opener = gzip.open if str(path).endswith(".gz") else open
    seqs: Dict[str, str] = {}
    cur_id: str | None = None
    buf: List[str] = []
    with opener(path, "rt", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None and buf:
                    seqs[cur_id] = "".join(buf)
                header = line[1:].split()[0]
                cur_id = header.split("|")[1] if "|" in header and len(header.split("|")) >= 2 else header
                buf = []
            else:
                buf.append(line)
    if cur_id is not None and buf:
        seqs[cur_id] = "".join(buf)
    return seqs


def resolve_pdb_path(pdb_dir: Path, prot_id: str) -> Path | None:
    for cand in (
        pdb_dir / f"{prot_id}.pdb",
        pdb_dir / f"{prot_id}.pdb.gz",
        pdb_dir / f"AF-{prot_id}-F1-model_v4.pdb",
        pdb_dir / f"AF-{prot_id}-F1-model_v4.pdb.gz",
        pdb_dir / f"AF-{prot_id}-F1-model_v6.pdb",
        pdb_dir / f"AF-{prot_id}-F1-model_v6.pdb.gz",
    ):
        if cand.exists():
            return cand
    return None


def tile_sequence(seq: str, window: int = 1022, stride: int = 512) -> List[Tuple[str, str]]:
    if len(seq) <= window:
        return [(seq, seq)]
    out: List[Tuple[str, str]] = []
    s = 0
    while s < len(seq):
        e = min(len(seq), s + window)
        out.append((seq[s:e], f"{s}:{e}"))
        if e == len(seq):
            break
        s += stride
    return out


def build_geometry_dict(
    seqs: Dict[str, str],
    pdb_dir: Path,
    foldseek_bin: Path,
    prosst_static_dir: Path,
    tmp_dir: Path,
    device: str = "cuda",
) -> Dict[str, dict]:
    """Parse PDB files, extract Foldseek 3Di strings, quantize ProSST-2048 tokens, and pack frames."""
    pdb_map: Dict[str, Path] = {}
    for pid in seqs:
        p = resolve_pdb_path(pdb_dir, pid)
        if p is not None:
            pdb_map[pid] = p
    print(f"Found PDB files for {len(pdb_map)}/{len(seqs)} proteins.", flush=True)

    path_to_id = {p.name: pid for pid, p in pdb_map.items()}
    tdi_map = run_foldseek_3di(
        list(pdb_map.values()),
        foldseek_bin=foldseek_bin,
        tmp_dir=tmp_dir,
        label_fn=lambda name: path_to_id[name],
        threads=2,
    )
    quant = ProSSTQuantizer(static_dir=prosst_static_dir, device=device)

    geom_by_wseq: Dict[str, dict] = {}
    for pid, full_seq in seqs.items():
        L_full = len(full_seq)
        if pid in pdb_map:
            _, full_bb, full_cb, full_pl = fast_parse_pdb(pdb_map[pid])
            raw_tdi = tdi_map.get(pid, ("", "#" * len(full_bb)))[1]
            L_use = min(L_full, full_bb.shape[0])
            bb = np.full((L_full, 4, 3), np.nan, dtype=np.float32)
            cb = np.full((L_full, 3), np.nan, dtype=np.float32)
            pl = np.zeros(L_full, dtype=np.float32)
            valid = np.zeros(L_full, dtype=bool)
            bb[:L_use] = full_bb[:L_use]
            cb[:L_use] = full_cb[:L_use]
            pl[:L_use] = full_pl[:L_use]
            valid[:L_use] = np.isfinite(cb[:L_use]).all(axis=1) & np.isfinite(bb[:L_use, 1, :]).all(axis=1)
            tdi_padded = (raw_tdi[:L_use] + "#" * max(0, L_full - len(raw_tdi[:L_use])))[:L_full]
            tdi_m = mask_tdi(tdi_padded, pl, valid)
            sst = quant.quantize_backbone(bb).astype(np.int16) if valid.any() else np.full(L_full, -1, dtype=np.int16)
            sst[~valid] = -1
        else:
            bb = np.full((L_full, 4, 3), np.nan, dtype=np.float32)
            cb = np.full((L_full, 3), np.nan, dtype=np.float32)
            pl = np.zeros(L_full, dtype=np.float32)
            valid = np.zeros(L_full, dtype=bool)
            tdi_m = "#" * L_full
            sst = np.full(L_full, -1, dtype=np.int16)

        for wseq, span in tile_sequence(full_seq):
            if wseq in geom_by_wseq:
                continue
            if span == wseq:
                s0, s1 = 0, L_full
            else:
                s0, s1 = (int(x) for x in span.split(":"))
            u_vec, c_vec, cb16, pl16 = compute_local_frames(bb[s0:s1], cb[s0:s1], pl[s0:s1], valid[s0:s1])
            geom_by_wseq[wseq] = {
                "cb": torch.from_numpy(cb16),
                "u_vec": torch.from_numpy(u_vec),
                "c_vec": torch.from_numpy(c_vec),
                "plddt": torch.from_numpy(pl16),
                "valid_3d": torch.from_numpy(valid[s0:s1].copy()),
                "tdi_ids": torch.from_numpy(encode_tdi_ids(tdi_m[s0:s1], valid[s0:s1])),
                "tdi_masked": tdi_m[s0:s1],
                "sst_ids": torch.from_numpy(sst[s0:s1].copy()),
            }
    del quant
    free_memory()
    return geom_by_wseq


@torch.no_grad()
def extract_prosst_features(
    wseqs: List[str],
    geom_dict: Dict[str, dict],
    model_dir: str,
    out_dir: Path,
    prefix: str,
    device: str = "cuda",
    local_files_only: bool = True,
) -> Dict[str, float]:
    """Extract ProSST-2048 layer-11 hidden states (int8+fp16 store) and [L, 20] LLRs."""
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=local_files_only)
    model = AutoModelForMaskedLM.from_pretrained(
        model_dir, trust_remote_code=True, local_files_only=local_files_only
    ).to(torch.bfloat16).to(device).eval()
    vocab = tok.get_vocab()
    aa_ids = torch.tensor([vocab[aa] for aa in AA20], device=device, dtype=torch.long)

    h_pref = f"{prefix}_prosst_l11"
    q8_p, sc_p, meta_p = out_dir / f"{h_pref}_q8.bin", out_dir / f"{h_pref}_scale.bin", out_dir / f"{h_pref}_meta.json"
    llrs: Dict[str, np.ndarray] = {}
    offsets: Dict[str, Tuple[int, int]] = {}
    cur = 0
    order = sorted(wseqs, key=len)

    ch_sum = torch.zeros(768, dtype=torch.float64)
    ch_sq = torch.zeros(768, dtype=torch.float64)
    ch_n = 0
    llr_sum, llr_sq, llr_n = 0.0, 0.0, 0

    with open(q8_p, "wb") as fq, open(sc_p, "wb") as fs:
        idx = 0
        while idx < len(order):
            max_l = len(order[min(idx + 7, len(order) - 1)])
            bs = 4 if max_l > 650 else 8
            sub = order[idx : idx + bs]
            B = len(sub)
            ml = max(len(k) for k in sub) + 2
            ids = torch.full((B, ml), tok.pad_token_id, dtype=torch.long)
            ss = torch.zeros((B, ml), dtype=torch.long)
            am = torch.zeros((B, ml), dtype=torch.long)
            for bi, k in enumerate(sub):
                L = len(k)
                g = geom_dict[k]
                sst = g["sst_ids"].numpy()
                v3d = g["valid_3d"].numpy()
                ss[bi, : L + 2] = torch.tensor(
                    [1] + [int(sst[i]) + 3 if (v3d[i] and sst[i] >= 0) else 0 for i in range(L)] + [2]
                )
                ids[bi, : L + 2] = torch.tensor(
                    [tok.cls_token_id] + [vocab.get(aa, tok.unk_token_id) for aa in k] + [tok.eos_token_id]
                )
                am[bi, : L + 2] = 1
            out = model(input_ids=ids.to(device), attention_mask=am.to(device), ss_input_ids=ss.to(device), output_hidden_states=True)
            hid = out.hidden_states[11]
            logits = out.logits
            for bi, k in enumerate(sub):
                L = len(k)
                g = geom_dict[k]
                if not bool(g["valid_3d"].any()):
                    h_cpu = torch.zeros((L, 768), dtype=torch.float32)
                    llr_np = np.zeros((L, 20), dtype=np.float16)
                else:
                    h_cpu = hid[bi, 1 : 1 + L, :].float().cpu()
                    lp20 = torch.log_softmax(logits[bi, 1 : 1 + L, :].float(), dim=-1)[:, aa_ids]
                    wi = torch.tensor([AA_TO_IDX.get(c, 0) for c in k], device=device, dtype=torch.long).unsqueeze(-1)
                    llr_np = (lp20 - lp20.gather(-1, wi)).cpu().numpy().astype(np.float16)
                    v_aa = np.array([c in AA_TO_IDX for c in k], dtype=bool)
                    if not v_aa.all():
                        llr_np[~v_aa] = 0.0
                    v3m = g["valid_3d"].bool()
                    if v3m.any():
                        hv = h_cpu[v3m].double()
                        ch_sum += hv.sum(dim=0)
                        ch_sq += hv.pow(2).sum(dim=0)
                        ch_n += int(hv.shape[0])
                        lv = llr_np[v3m.numpy()].astype(np.float64)
                        llr_sum += float(lv.sum())
                        llr_sq += float((lv * lv).sum())
                        llr_n += int(lv.size)
                cur = append_quantized_seq(fq, fs, offsets, cur, k, h_cpu)
                llrs[k] = llr_np
            idx += len(sub)

    meta_p.write_text(json.dumps({"n_tot_tok": cur, "d_emb": 768, "offsets": offsets}))
    torch.save(llrs, out_dir / f"{prefix}_llrs_prosst.pt")
    del model, tok
    free_memory()
    mu = (ch_sum / max(1, ch_n)).float()
    sd = torch.sqrt((ch_sq / max(1, ch_n) - (ch_sum / max(1, ch_n)).pow(2)).clamp(min=1e-6)).float()
    lm = llr_sum / max(1, llr_n)
    ls = float(np.sqrt(max(1e-6, llr_sq / max(1, llr_n) - lm * lm)))
    return {"mean": mu, "std": sd, "llr_mean": torch.tensor(lm), "llr_std": torch.tensor(ls)}


@torch.no_grad()
def extract_saprot_features(
    wseqs: List[str],
    geom_dict: Dict[str, dict],
    model_dir: str,
    out_dir: Path,
    prefix: str,
    exp_name: str,
    short_name: str,
    layer_idx: int,
    device: str = "cuda",
    local_files_only: bool = True,
) -> Dict[str, torch.Tensor]:
    """Extract SaProt hidden layer (int8+fp16 store) and strided AA-masked marginal [L, 20] LLRs."""
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=local_files_only)
    model = keep_rotary_fp32(
        EsmForMaskedLM.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=local_files_only
        )
    ).to(device).eval()
    vocab = tok.get_vocab()
    cls_id, eos_id, pad_id, unk_id, mask_id = (
        tok.cls_token_id,
        tok.eos_token_id,
        tok.pad_token_id,
        tok.unk_token_id,
        tok.mask_token_id,
    )
    gid = build_saprot_aa_group_ids(tok, include_hash=True).to(device)
    flat_gid = gid.reshape(-1)
    d_emb = int(model.config.hidden_size)

    h_pref = f"{prefix}_{exp_name}"
    q8_p, sc_p, meta_p = out_dir / f"{h_pref}_q8.bin", out_dir / f"{h_pref}_scale.bin", out_dir / f"{h_pref}_meta.json"
    llrs: Dict[str, np.ndarray] = {}
    offsets: Dict[str, Tuple[int, int]] = {}
    cur = 0
    order = sorted(wseqs, key=len)

    ch_sum = torch.zeros(d_emb, dtype=torch.float64)
    ch_sq = torch.zeros(d_emb, dtype=torch.float64)
    ch_n = 0
    llr_sum, llr_sq, llr_n = 0.0, 0.0, 0

    with open(q8_p, "wb") as fq, open(sc_p, "wb") as fs:
        for k in order:
            L = len(k)
            g = geom_dict[k]
            if not bool(g["valid_3d"].any()):
                h_cpu = torch.zeros((L, d_emb), dtype=torch.float32)
                llr_np = np.zeros((L, 20), dtype=np.float16)
            else:
                tdi = g["tdi_masked"]
                ids_row = [cls_id] + [vocab.get(aa + s, vocab.get(aa + "#", unk_id)) for aa, s in zip(k, tdi)] + [eos_id]
                ids_t = torch.tensor([ids_row], dtype=torch.long, device=device)
                am_t = torch.ones_like(ids_t)
                out_h = model.esm(input_ids=ids_t, attention_mask=am_t, output_hidden_states=True)
                h_cpu = out_h.hidden_states[layer_idx][0, 1 : 1 + L, :].float().cpu()

                # Strided AA-masked marginal LLRs (stride K=8)
                K = min(8, L)
                aa_lp = torch.zeros((L, 20), device=device, dtype=torch.float32)
                for off in range(K):
                    m_ids = ids_t.clone()
                    pos_list = list(range(off, L, K))
                    for p in pos_list:
                        m_ids[0, p + 1] = mask_id
                    lg = model(input_ids=m_ids, attention_mask=am_t).logits[0].float()
                    idx_t = torch.tensor([p + 1 for p in pos_list], device=device, dtype=torch.long)
                    lp_sub = torch.log_softmax(lg[idx_t], dim=-1)
                    probs_g = lp_sub[:, flat_gid].view(len(pos_list), 20, 21)
                    aa_lp[torch.tensor(pos_list, device=device)] = torch.logsumexp(probs_g, dim=-1)
                wi = torch.tensor([AA_TO_IDX.get(c, 0) for c in k], device=device, dtype=torch.long).unsqueeze(-1)
                llr_np = (aa_lp - aa_lp.gather(-1, wi)).cpu().numpy().astype(np.float16)
                v_aa = np.array([c in AA_TO_IDX for c in k], dtype=bool)
                if not v_aa.all():
                    llr_np[~v_aa] = 0.0

                v3m = g["valid_3d"].bool()
                if v3m.any():
                    hv = h_cpu[v3m].double()
                    ch_sum += hv.sum(dim=0)
                    ch_sq += hv.pow(2).sum(dim=0)
                    ch_n += int(hv.shape[0])
                    lv = llr_np[v3m.numpy()].astype(np.float64)
                    llr_sum += float(lv.sum())
                    llr_sq += float((lv * lv).sum())
                    llr_n += int(lv.size)
            cur = append_quantized_seq(fq, fs, offsets, cur, k, h_cpu)
            llrs[k] = llr_np

    meta_p.write_text(json.dumps({"n_tot_tok": cur, "d_emb": d_emb, "offsets": offsets}))
    torch.save(llrs, out_dir / f"{prefix}_llrs_{short_name}.pt")
    del model, tok
    free_memory()
    mu = (ch_sum / max(1, ch_n)).float()
    sd = torch.sqrt((ch_sq / max(1, ch_n) - (ch_sum / max(1, ch_n)).pow(2)).clamp(min=1e-6)).float()
    lm = llr_sum / max(1, llr_n)
    ls = float(np.sqrt(max(1e-6, llr_sq / max(1, llr_n) - lm * lm)))
    return {"mean": mu, "std": sd, "llr_mean": torch.tensor(lm), "llr_std": torch.tensor(ls)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare 3D geometry and multi-expert stores for 3D-VESM.")
    ap.add_argument("--input-fasta", type=Path, required=True)
    ap.add_argument("--pdb-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--prefix", type=str, default="dataset")
    ap.add_argument("--foldseek-bin", type=Path, required=True)
    ap.add_argument("--prosst-static-dir", type=Path, required=True)
    ap.add_argument("--prosst-dir", type=str, required=True)
    ap.add_argument("--saprot650-dir", type=str, required=True)
    ap.add_argument("--saprot13b-dir", type=str, required=True)
    ap.add_argument("--compute-stats", action="store_true")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--allow-hf-download", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    local_only = not args.allow_hf_download

    seqs = load_fasta(args.input_fasta)
    print(f"Loaded {len(seqs)} sequences from {args.input_fasta}", flush=True)
    t0 = time.time()
    geom_dict = build_geometry_dict(
        seqs,
        pdb_dir=args.pdb_dir,
        foldseek_bin=args.foldseek_bin,
        prosst_static_dir=args.prosst_static_dir,
        tmp_dir=args.output_dir / "_tmp_foldseek",
        device=args.device,
    )
    torch.save(geom_dict, args.output_dir / f"{args.prefix}_geom.pt")
    wseqs = sorted(geom_dict.keys())
    print(f"Saved {len(wseqs)} window geometries in {time.time() - t0:.1f}s", flush=True)

    stats = {}
    stats["prosst_l11"] = extract_prosst_features(
        wseqs, geom_dict, args.prosst_dir, args.output_dir, args.prefix, args.device, local_only
    )
    stats["saprot650_l31"] = extract_saprot_features(
        wseqs, geom_dict, args.saprot650_dir, args.output_dir, args.prefix,
        "saprot650_l31", "saprot650", 31, args.device, local_only,
    )
    stats["saprot13b_l61"] = extract_saprot_features(
        wseqs, geom_dict, args.saprot13b_dir, args.output_dir, args.prefix,
        "saprot13b_l61", "saprot13b", 61, args.device, local_only,
    )
    if args.compute_stats:
        torch.save(stats, args.output_dir / "expert_normalization_stats.pt")
        print(f"Saved {args.output_dir / 'expert_normalization_stats.pt'}", flush=True)
    print(f"Feature preparation finished in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
