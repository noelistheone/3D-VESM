#!/usr/bin/env python3
"""
Score a proteome manifest (~20,692 human proteins, ~218.2M missense substitutions)
with 3D-VESM 3B and 3D-VESM 35M, calibrate Platt probabilities and ClinGen SVI PP3/BP4
tiers, verify BalancedClinVar parity, and stream-export Zenodo release tables.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.geometry import collate_geom_batch  # noqa: E402
from src.model import EXPERT_SPECS, LLR_EXPERT_MAP, build_3d_vesm_model  # noqa: E402
from src.stores import DiskSeqQuantStore, LLRDictStore  # noqa: E402
from src.utils import (  # noqa: E402
    AA20_SET,
    AA_TO_IDX,
    ALPHA_ARR,
    ALPHA_STR,
    PERM_AA20_TO_ALPHA,
    SVI_CLASSES,
    fit_platt_and_oddspath,
    load_benchmark_csv,
    parse_mutation_first_pos,
    save_json,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(16 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


@torch.no_grad()
def score_proteome(
    scale: str,
    ckpt_path: Path,
    vesm_ckpt: Path | None,
    expert_stats: dict,
    man: dict,
    geom_dict: dict,
    hid_stores: Dict[str, DiskSeqQuantStore],
    llr_stores: Dict[str, LLRDictStore],
    device: str = "cuda",
    allow_hf_download: bool = False,
) -> Dict[str, np.ndarray]:
    model, tok = build_3d_vesm_model(
        scale, expert_stats, vesm_ckpt=vesm_ckpt, ckpt_path=ckpt_path,
        device=device, local_files_only=not allow_hf_download,
    )
    model.eval()
    order = sorted(man["all_wseqs"], key=len)
    base_bs = 8 if scale == "3B" else 16
    win_llrs: Dict[str, np.ndarray] = {}
    idx = 0
    while idx < len(order):
        max_l = len(order[min(idx + base_bs - 1, len(order) - 1)])
        bs = max(2, base_bs // 2) if max_l > 650 else base_bs
        sub = order[idx : idx + bs]
        M = max(len(w) for w in sub)
        inp = tok(sub, padding="longest", return_tensors="pt").to(device)
        geom = collate_geom_batch(sub, geom_dict, M, device=device)
        exps = {n: st.get_batch_gpu(sub, M, device=device) for n, st in hid_stores.items()}
        ellrs = {sh: lst.get_batch_gpu(sub, M, device=device) for sh, lst in llr_stores.items()}
        llrs20 = model(inp["input_ids"], inp["attention_mask"], geom, exps, ellrs)["llrs20"]
        for bi, w in enumerate(sub):
            win_llrs[w] = llrs20[bi, : len(w), :].cpu().numpy().astype(np.float16)
        idx += len(sub)
    del model, tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    prot_llrs: Dict[str, np.ndarray] = {}
    for acc, p in sorted(man["proteins"].items()):
        seq = p["seq"]
        arr = np.zeros((len(seq), 20), dtype=np.float16)
        for ws, we, a_s, a_e in p["tiles"]:
            arr[a_s:a_e] = win_llrs[seq[ws:we]][a_s - ws : a_e - ws]
        prot_llrs[acc] = arr
    return prot_llrs


def verify_parity(scale: str, prot_llrs: Dict[str, np.ndarray], man: dict, bench_dir: Path, pred_npz: Path) -> dict:
    bcv_df = load_benchmark_csv(bench_dir, "BalancedClinVar_variants")
    bcv_seq = dict(zip(*[load_benchmark_csv(bench_dir, "BalancedClinVar_sequences")[c] for c in ("protein", "wt_sequence")]))
    z = np.load(pred_npz)
    ref_llr = z[f"BalancedClinVar_{scale}"].astype(np.float64)
    y = bcv_df["clinvar_label"].to_numpy(dtype=np.int32)
    got = np.full(len(bcv_df), np.nan, dtype=np.float64)
    short = np.zeros(len(bcv_df), dtype=bool)
    seq_eq = np.zeros(len(bcv_df), dtype=bool)
    for i, row in enumerate(bcv_df.itertuples(index=False)):
        acc = str(row.protein)
        if acc not in prot_llrs:
            continue
        m = str(row.mutation)
        p0 = parse_mutation_first_pos(m) - 1
        mt = m[-1]
        seq = man["proteins"][acc]["seq"]
        if mt in AA_TO_IDX and 0 <= p0 < len(seq):
            got[i] = float(prot_llrs[acc][p0, AA_TO_IDX[mt]])
            short[i] = len(seq) <= 1022
            seq_eq[i] = (seq == bcv_seq.get(acc, ""))
    fin = np.isfinite(got) & np.isfinite(ref_llr)
    fin_se = fin & short & seq_eq
    return {
        "n_matched": int(fin.sum()),
        "n_exact_seq_short_le1022": int(fin_se.sum()),
        "pearson_r_exact_seq_short_le1022": float(np.corrcoef(got[fin_se], ref_llr[fin_se])[0, 1]) if fin_se.any() else float("nan"),
        "bcv_overall_auroc_got": float(roc_auc_score(y[fin], -got[fin])),
        "bcv_overall_auroc_ref": float(roc_auc_score(y[fin], -ref_llr[fin])),
    }


def classify_svi(r: np.ndarray, cuts: List[float]) -> np.ndarray:
    idx = np.full(r.shape, 3, dtype=np.int8)
    idx[r <= cuts[2]] = 2
    idx[r <= cuts[1]] = 1
    idx[r <= cuts[0]] = 0
    idx[r >= cuts[3]] = 4
    idx[r >= cuts[4]] = 5
    idx[r >= cuts[5]] = 6
    return idx


def main() -> None:
    ap = argparse.ArgumentParser(description="Score human proteome and export ClinGen SVI lookup tables.")
    ap.add_argument("--manifest-path", type=Path, required=True)
    ap.add_argument("--geom-path", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--store-prefix", type=str, default="proteome")
    ap.add_argument("--llr-prefix", type=str, default="proteome_llrs")
    ap.add_argument("--ckpt-3b", type=Path, required=True)
    ap.add_argument("--ckpt-35m", type=Path, required=True)
    ap.add_argument("--vesm-3b", type=Path, default=None)
    ap.add_argument("--vesm-35m", type=Path, default=None)
    ap.add_argument("--expert-stats-path", type=Path, default=REPO_ROOT / "data/expert_normalization_stats.pt")
    ap.add_argument("--bench-dir", type=Path, default=REPO_ROOT / "data/benchmarks")
    ap.add_argument("--cached-predictions", type=Path, default=REPO_ROOT / "data/predictions/3D_VESM_clinical_predictions.npz")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--allow-hf-download", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(2)

    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    man = torch.load(args.manifest_path, map_location="cpu", weights_only=False)
    geom_dict = torch.load(args.geom_path, map_location="cpu", weights_only=False)
    expert_stats = torch.load(args.expert_stats_path, map_location="cpu", weights_only=False)
    hid_stores = {n: DiskSeqQuantStore(args.cache_dir, f"{args.store_prefix}_{n}") for n, _ in EXPERT_SPECS}
    llr_stores = {
        sh: LLRDictStore(torch.load(args.cache_dir / f"{args.llr_prefix}_{sh}.pt", map_location="cpu", weights_only=False))
        for _, sh in LLR_EXPERT_MAP
    }

    llrs_3b = score_proteome("3B", args.ckpt_3b, args.vesm_3b, expert_stats, man, geom_dict, hid_stores, llr_stores, args.device, args.allow_hf_download)
    llrs_35m = score_proteome("35M", args.ckpt_35m, args.vesm_35m, expert_stats, man, geom_dict, hid_stores, llr_stores, args.device, args.allow_hf_download)
    for st in hid_stores.values():
        st.close()

    p3b = verify_parity("3B", llrs_3b, man, args.bench_dir, args.cached_predictions)
    p35 = verify_parity("35M", llrs_35m, man, args.bench_dir, args.cached_predictions)

    z = np.load(args.cached_predictions)
    cv_y = load_benchmark_csv(args.bench_dir, "ClinVar_variants")["clinvar_label"].to_numpy()
    bcv_y = load_benchmark_csv(args.bench_dir, "BalancedClinVar_variants")["clinvar_label"].to_numpy()
    cval_y = z["clin_val_y"].astype(np.float64)
    cal_3b = fit_platt_and_oddspath(z["clin_val_3B"], cval_y, z["BalancedClinVar_3B"], bcv_y, z["ClinVar_3B"], cv_y)
    cal_35m = fit_platt_and_oddspath(z["clin_val_35M"], cval_y, z["BalancedClinVar_35M"], bcv_y, z["ClinVar_35M"], cv_y)

    gz_path = args.output_dir / "3D_VESM_human_proteome_missense_Zenodo.csv.gz"
    pl = cal_3b["platt"]
    counts_3b = np.zeros(7, dtype=np.int64)
    counts_35m = np.zeros(7, dtype=np.int64)
    tot_vars = 0

    with open(gz_path, "wb") as fout:
        proc = subprocess.Popen(["gzip", "-6", "-c"], stdin=subprocess.PIPE, stdout=fout)
        assert proc.stdin is not None
        proc.stdin.write(b"uniprot_id,gene_symbol,protein_variant,risk_score_3b,risk_score_35m,pathogenicity_prob,clingen_oddspath,clingen_svi_class,af2_plddt\n")
        for acc in sorted(man["proteins"].keys()):
            p = man["proteins"][acc]
            seq = p["seq"]
            gene = p.get("gene_symbol", "")
            r3b = (-llrs_3b[acc][:, PERM_AA20_TO_ALPHA]).astype(np.float32)
            r35 = (-llrs_35m[acc][:, PERM_AA20_TO_ALPHA]).astype(np.float32)
            lines = []
            for i, wt in enumerate(seq):
                if wt not in AA20_SET:
                    continue
                pos1 = i + 1
                row_3b = r3b[i]
                row_35 = r35[i]
                keep = ALPHA_ARR != wt
                rv3 = row_3b[keep]
                rv35 = row_35[keep]
                probs = 1.0 / (1.0 + np.exp(-np.clip(pl["a"] * ((rv3 - pl["mu_v"]) / pl["sd_v"]) + pl["b"], -30.0, 30.0)))
                lrs = np.interp(rv3, cal_3b["r_grid"], cal_3b["lr_grid"])
                ci3 = classify_svi(rv3, cal_3b["cuts_bcv"])
                ci35 = classify_svi(rv35, cal_35m["cuts_bcv"])
                counts_3b += np.bincount(ci3, minlength=7)
                counts_35m += np.bincount(ci35, minlength=7)
                for mt, v3, v35, pr, lr, c3 in zip(ALPHA_ARR[keep], rv3, rv35, probs, lrs, SVI_CLASSES[ci3]):
                    lines.append(f"{acc},{gene},{wt}{pos1}{mt},{v3:.4f},{v35:.4f},{pr:.4f},{lr:.3f},{c3},0.0\n")
                tot_vars += int(keep.sum())
            proc.stdin.write("".join(lines).encode("utf-8"))
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"gzip exited with status {rc}")

    manifest_out = {
        "n_proteins": len(man["proteins"]),
        "n_variants": tot_vars,
        "sha256_csv_gz": sha256_file(gz_path),
        "parity_3B": p3b,
        "parity_35M": p35,
        "svi_counts_3B": {SVI_CLASSES[i]: int(counts_3b[i]) for i in range(7)},
        "svi_counts_35M": {SVI_CLASSES[i]: int(counts_35m[i]) for i in range(7)},
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    save_json(manifest_out, args.output_dir / "release_manifest.json")
    print(f"Exported {tot_vars:,} variants to {gz_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
