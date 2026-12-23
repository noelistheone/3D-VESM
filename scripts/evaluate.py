#!/usr/bin/env python3
"""
Evaluate 3D-VESM models either instantaneously from cached benchmark predictions (`--from-cached-predictions`)
or directly from a model checkpoint (`--ckpt <path> --scale <35M|150M|650M|3B>`) on benchmarks or a single protein.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.geometry import collate_geom_batch  # noqa: E402
from src.model import (  # noqa: E402
    EXPERT_SPECS,
    LLR_EXPERT_MAP,
    build_3d_vesm_model,
    make_benchmark_scorer,
)
from src.stores import DiskSeqQuantStore, LLRDictStore  # noqa: E402
from src.utils import (  # noqa: E402
    ALPHA_STR,
    PERM_AA20_TO_ALPHA,
    compute_clinical_metrics,
    eval_benchmarks_from_scorer,
    fit_platt_and_oddspath,
    load_benchmark_csv,
    save_json,
)


def evaluate_cached_predictions(args: argparse.Namespace) -> None:
    pred_path = args.cached_predictions
    bench_dir = args.bench_dir
    z = np.load(pred_path, allow_pickle=True)

    cv_var = load_benchmark_csv(bench_dir, "ClinVar_variants")
    bcv_var = load_benchmark_csv(bench_dir, "BalancedClinVar_variants")
    cv_y, cv_p = cv_var["clinvar_label"].to_numpy(), cv_var["protein"].to_numpy()
    bcv_y, bcv_p = bcv_var["clinvar_label"].to_numpy(), bcv_var["protein"].to_numpy()
    cval_y = z["clin_val_y"].astype(np.float64)

    print("=== 3D-VESM Clinical Benchmark Evaluation (from cached predictions) ===", flush=True)
    print(f"{'Model':<14} {'ClinVar OV':>11} {'ClinVar PP':>11} {'BCV OV':>11} {'BCV PP':>11}", flush=True)
    out = {}
    for sc in ("35M", "150M", "650M", "3B"):
        cv_llr = z[f"ClinVar_{sc}"].astype(np.float64)
        bcv_llr = z[f"BalancedClinVar_{sc}"].astype(np.float64)
        cval_llr = z[f"clin_val_{sc}"].astype(np.float64)
        m_cv = compute_clinical_metrics(cv_y, cv_llr, cv_p)
        m_bcv = compute_clinical_metrics(bcv_y, bcv_llr, bcv_p)
        print(
            f"3D-VESM {sc:<6} {m_cv['overall_auroc']:>11.5f} {m_cv['per_protein_auroc']:>11.5f} "
            f"{m_bcv['overall_auroc']:>11.5f} {m_bcv['per_protein_auroc']:>11.5f}",
            flush=True,
        )
        cal = fit_platt_and_oddspath(cval_llr, cval_y, bcv_llr, bcv_y, cv_llr, cv_y)
        out[f"3D_VESM_{sc}"] = {
            "ClinVar": m_cv,
            "BalancedClinVar": m_bcv,
            "platt_clin_val": cal["platt"],
            "oddspath_cutoffs_bcv": cal["cuts_bcv"],
            "svi_tiers": cal["tier_stats"],
        }

    for sc in ("3B", "35M"):
        info = out[f"3D_VESM_{sc}"]
        pl = info["platt_clin_val"]
        print(
            f"\n--- ClinGen SVI PP3/BP4 Calibration: 3D-VESM {sc} "
            f"(Platt n={pl['n_clin_val']}: mu={pl['mu_v']:.4f}, sd={pl['sd_v']:.4f}, a={pl['a']:.4f}, b={pl['b']:.4f}) ---",
            flush=True,
        )
        print(f"{'Tier':<19} {'Risk Range':<22} {'BCV Prec/NPV':>12} {'CV Tail Yield%':>15}", flush=True)
        for t in info["svi_tiers"]:
            rmin = "-inf" if not np.isfinite(t["risk_score_min"]) else f"{t['risk_score_min']:.4f}"
            rmax = "+inf" if not np.isfinite(t["risk_score_max"]) else f"{t['risk_score_max']:.4f}"
            print(
                f"{t['clingen_svi_class']:<19} [{rmin:>7}, {rmax:>7}] "
                f"{t['bcv_tier_precision_or_npv']:>12.4f} {t['clinvar_cumulative_tail_yield_pct']:>14.2f}%",
                flush=True,
            )

    if args.out_json is not None:
        save_json(out, args.out_json)
        print(f"\nSaved evaluation report to {args.out_json}", flush=True)


@torch.no_grad()
def evaluate_checkpoint(args: argparse.Namespace) -> None:
    expert_stats = torch.load(args.expert_stats_path, map_location="cpu", weights_only=False)
    model, tok = build_3d_vesm_model(
        args.scale,
        expert_stats,
        vesm_ckpt=args.vesm_ckpt,
        ckpt_path=args.ckpt,
        device=args.device,
        local_files_only=not args.allow_hf_download,
    )
    model.eval()

    if args.fasta is not None:
        if args.geom_path is None or args.cache_dir is None:
            raise ValueError(
                "For single-protein inference from --fasta, first run scripts/prepare_features.py "
                "and pass --geom-path and --cache-dir."
            )
        geom_dict = torch.load(args.geom_path, map_location="cpu", weights_only=False)
        hid_stores = {n: DiskSeqQuantStore(args.cache_dir, f"{args.store_prefix}_{n}") for n, _ in EXPERT_SPECS}
        llr_stores = {
            sh: LLRDictStore(torch.load(args.cache_dir / f"{args.store_prefix}_llrs_{sh}.pt", map_location="cpu", weights_only=False))
            for _, sh in LLR_EXPERT_MAP
        }
        rows = []
        seq_lines = [l.strip() for l in args.fasta.read_text().splitlines() if l.strip()]
        pid = seq_lines[0][1:].split()[0] if seq_lines[0].startswith(">") else "protein"
        seq = "".join(seq_lines[1:] if seq_lines[0].startswith(">") else seq_lines)
        wseq = seq[:1022]
        inp = tok([wseq], return_tensors="pt").to(args.device)
        M = len(wseq)
        geom = collate_geom_batch([wseq], geom_dict, M, device=args.device)
        exps = {n: st.get_batch_gpu([wseq], M, device=args.device) for n, st in hid_stores.items()}
        ellrs = {sh: lst.get_batch_gpu([wseq], M, device=args.device) for sh, lst in llr_stores.items()}
        llrs20 = model(inp["input_ids"], inp["attention_mask"], geom, exps, ellrs)["llrs20"][0].cpu().numpy()
        llrs_a = llrs20[:, PERM_AA20_TO_ALPHA]
        for i, wt in enumerate(wseq):
            for j, mt in enumerate(ALPHA_STR):
                if mt == wt:
                    continue
                rows.append({"protein_id": pid, "variant": f"{wt}{i + 1}{mt}", "risk_score": float(-llrs_a[i, j])})
        for st in hid_stores.values():
            st.close()
        df = pd.DataFrame(rows)
        if args.out_csv is not None:
            args.out_csv.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(args.out_csv, index=False)
            print(f"Wrote {len(df)} variant scores to {args.out_csv}", flush=True)
        else:
            print(df.head(10).to_string(index=False), flush=True)
        return

    if args.geom_path is None or args.cache_dir is None:
        raise ValueError("Benchmark evaluation requires --geom-path and --cache-dir (or use --from-cached-predictions).")

    geom_dict = torch.load(args.geom_path, map_location="cpu", weights_only=False)
    hid_stores = {n: DiskSeqQuantStore(args.cache_dir, f"{args.store_prefix}_{n}") for n, _ in EXPERT_SPECS}
    llr_stores: Dict[str, LLRDictStore] = {
        sh: LLRDictStore(torch.load(args.cache_dir / f"{args.llr_prefix}_{sh}.pt", map_location="cpu", weights_only=False))
        for _, sh in LLR_EXPERT_MAP
    }
    scorer = make_benchmark_scorer(
        model, tok, geom_dict, hid_stores, llr_stores,
        batch_size=10 if args.scale != "3B" else 6, device=args.device,
    )
    datasets = tuple(args.datasets.split(","))
    res = eval_benchmarks_from_scorer(
        scorer, bench_dir=args.bench_dir, tag=f"3D_VESM_{args.scale}",
        datasets=datasets, dms_variants_path=args.dms_variants_path,
    )
    for st in hid_stores.values():
        st.close()
    print(res, flush=True)
    if args.out_json is not None:
        save_json(res, args.out_json)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate 3D-VESM benchmarks or predict single-protein variants.")
    ap.add_argument("--from-cached-predictions", action="store_true")
    ap.add_argument("--cached-predictions", type=Path, default=REPO_ROOT / "data/predictions/3D_VESM_clinical_predictions.npz")
    ap.add_argument("--bench-dir", type=Path, default=REPO_ROOT / "data/benchmarks")
    ap.add_argument("--dms-variants-path", type=Path, default=None)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--vesm-ckpt", type=Path, default=None)
    ap.add_argument("--scale", choices=["35M", "150M", "650M", "3B"], default="3B")
    ap.add_argument("--expert-stats-path", type=Path, default=REPO_ROOT / "data/expert_normalization_stats.pt")
    ap.add_argument("--geom-path", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--store-prefix", type=str, default="bench")
    ap.add_argument("--llr-prefix", type=str, default="bench_llrs")
    ap.add_argument("--datasets", type=str, default="ClinVar,BalancedClinVar")
    ap.add_argument("--fasta", type=Path, default=None)
    ap.add_argument("--out-csv", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--allow-hf-download", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(2)

    if args.from_cached_predictions:
        evaluate_cached_predictions(args)
    else:
        if args.ckpt is None:
            raise ValueError("Specify either --from-cached-predictions or --ckpt <path>.")
        evaluate_checkpoint(args)


if __name__ == "__main__":
    main()
