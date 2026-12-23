"""Shared sequence, mutation, benchmark evaluation, and calibration utilities for 3D-VESM."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

# Canonical 20 amino acid ordering matching ESM-2 vocabulary indices 4..23
AA20 = [
    "L", "A", "G", "V", "S", "E", "R", "T", "I", "D",
    "P", "K", "Q", "N", "F", "Y", "M", "H", "W", "C",
]
AA20_SET = set(AA20)
AA_TO_IDX = {aa: i for i, aa in enumerate(AA20)}

# Alphabetical ordering used for public variant export tables
ALPHA_STR = "ACDEFGHIKLMNPQRSTVWY"
ALPHA_ARR = np.array(list(ALPHA_STR))
PERM_AA20_TO_ALPHA = np.array([AA_TO_IDX[c] for c in ALPHA_STR], dtype=np.int64)

FOLDSEEK_3DI_20 = "pynwrqhgdlvtmfsaeikc"
TDI_TO_ID = {c: i for i, c in enumerate(FOLDSEEK_3DI_20)}
TDI_MASK_ID = 20

SVI_CLASSES = np.array([
    "BP4_Strong",
    "BP4_Moderate",
    "BP4_Supporting",
    "Indeterminate_VUS",
    "PP3_Supporting",
    "PP3_Moderate",
    "PP3_Strong",
])
SVI_CRITERIA = [
    ("BP4_Strong", "Benign", "LR- >= 18.7 (LR <= 0.0535)"),
    ("BP4_Moderate", "Benign", "4.33 <= LR- < 18.7 (0.0535 < LR <= 0.2309)"),
    ("BP4_Supporting", "Benign", "2.08 <= LR- < 4.33 (0.2309 < LR <= 0.4808)"),
    ("Indeterminate_VUS", "Indeterminate", "0.4808 < LR < 2.08"),
    ("PP3_Supporting", "Pathogenic", "2.08 <= LR+ < 4.33"),
    ("PP3_Moderate", "Pathogenic", "4.33 <= LR+ < 18.7"),
    ("PP3_Strong", "Pathogenic", "LR+ >= 18.7"),
]


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def keep_rotary_fp32(model: nn.Module) -> nn.Module:
    """Keep rotary positional embedding parameters and buffers in fp32 when running bf16 backbones."""
    for name, mod in model.named_modules():
        if "rotary" in name.lower() or "rotary" in mod.__class__.__name__.lower():
            mod.float()
    for name, buf in model.named_buffers():
        if "inv_freq" in name and buf.is_floating_point():
            buf.data = buf.data.float()
    return model


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def get_interval(one_based_position: int, seq_length: int, model_window: int = 1022) -> List[int]:
    """Return [start, end) 0-based sliding window covering a 1-based residue position."""
    half_window = model_window // 2
    if seq_length <= model_window:
        return [0, model_window]
    p = one_based_position - 1
    k = (p // half_window) * half_window
    if k < half_window:
        return [0, model_window]
    if k + half_window > seq_length:
        return [max(0, k - half_window), seq_length]
    if p - k < k + half_window - p:
        s = max(0, k - half_window)
        e = min(seq_length, k + half_window)
    else:
        s = k
        e = min(seq_length, k + model_window)
    return [s, e]


def parse_mutation_first_pos(mut_str: str) -> int:
    """Parse the 1-based position of the first substitution in a single/multi-mutant string."""
    first = mut_str.split(":")[0]
    return int(first[1:-1])


def score_mutation_from_window_llr20(llr20: np.ndarray, mut_str: str, window_start: int = 0) -> float:
    """Sum substitution LLRs over `mut_str` against a window [L_w, 20] matrix in canonical AA20 order."""
    total = 0.0
    for mut in mut_str.split(":"):
        pos = int(mut[1:-1]) - window_start
        mt = mut[-1]
        if pos < 1 or pos > llr20.shape[0] or mt not in AA_TO_IDX:
            continue
        total += float(llr20[pos - 1, AA_TO_IDX[mt]])
    return total


def read_table_auto(path: Path) -> pd.DataFrame:
    """Read a plain CSV or gzip-compressed CSV seamlessly."""
    return pd.read_csv(path, compression="infer")


def load_benchmark_csv(bench_dir: Path, stem: str) -> pd.DataFrame:
    """Load `<stem>.csv.gz` if present, otherwise `<stem>.csv`."""
    gz = bench_dir / f"{stem}.csv.gz"
    if gz.exists():
        return pd.read_csv(gz)
    return pd.read_csv(bench_dir / f"{stem}.csv")


def nonwt_z_and_moments(llr: np.ndarray, seq: str) -> Tuple[np.ndarray, float, float, np.ndarray]:
    """Return per-protein zero-mean unit-std z-profile (WT=0), raw (mu_p, sd_p), and non-WT bool mask."""
    L = len(seq)
    arr = llr.astype(np.float32)
    mask = np.ones((L, 20), dtype=bool)
    wi = np.array([AA_TO_IDX.get(c, -1) for c in seq], dtype=np.int64)
    for i in range(L):
        if wi[i] >= 0:
            mask[i, wi[i]] = False
    vals = arr[mask]
    mu = float(vals.mean())
    sd = max(1e-4, float(vals.std()))
    z = (arr - mu) / sd
    for i in range(L):
        if wi[i] >= 0:
            z[i, wi[i]] = 0.0
    return z, mu, sd, mask


def nonwt_z_normalize(llr: np.ndarray, seq: str) -> np.ndarray:
    return nonwt_z_and_moments(llr, seq)[0]


def compute_target_stats(
    targets: Dict[str, np.ndarray],
    seq_lookup: Dict[str, str],
    fit_accs: Sequence[str],
) -> Tuple[float, float]:
    """Compute global non-WT mean and standard deviation across training accessions."""
    s1, s2, cnt = 0.0, 0.0, 0
    for a in fit_accs:
        arr = targets[a].astype(np.float64)
        seq = seq_lookup[a]
        wi = np.array([AA_TO_IDX.get(ch, 0) for ch in seq], dtype=np.int64)
        valid = np.array([ch in AA_TO_IDX for ch in seq], dtype=bool)
        rows = np.arange(len(seq))[valid]
        mask = np.zeros_like(arr, dtype=bool)
        mask[valid, :] = True
        mask[rows, wi[valid]] = False
        vals = arr[mask]
        s1 += float(vals.sum())
        s2 += float((vals * vals).sum())
        cnt += int(vals.size)
    mu = s1 / max(1, cnt)
    sig = math.sqrt(max(1e-6, (s2 / max(1, cnt)) - mu * mu))
    return float(mu), float(sig)


def make_length_bucketed_batches(
    accs: Sequence[str],
    seq_lookup: Dict[str, str],
    batch_size: int,
    seed: int = 42,
) -> List[List[str]]:
    """Build randomized length-bucketed mini-batches to minimize padding overhead."""
    rng = np.random.RandomState(seed)
    perm = [accs[i] for i in rng.permutation(len(accs))]
    batches: List[List[str]] = []
    for s in range(0, len(perm), 128):
        blk = sorted(perm[s : s + 128], key=lambda a: len(seq_lookup[a]))
        for j in range(0, len(blk), batch_size):
            batches.append(blk[j : j + batch_size])
    rng.shuffle(batches)
    return batches


def build_saprot_aa_group_ids(tok, include_hash: bool = True) -> torch.Tensor:
    """Return [20, 20 or 21] token-ID table mapping each AA20 residue across all Foldseek 3Di tokens."""
    vocab = tok.get_vocab()
    chars = list(FOLDSEEK_3DI_20) + (["#"] if include_hash else [])
    mat = [[vocab[aa + c] for c in chars] for aa in AA20]
    return torch.tensor(mat, dtype=torch.long)


def compute_clinical_metrics(
    y_true: np.ndarray,
    llrs: np.ndarray,
    proteins: np.ndarray,
) -> dict:
    """Compute Overall & Per-Protein AUROC for a clinical variant benchmark (risk = -LLR)."""
    y = np.asarray(y_true, dtype=np.float64)
    r = -np.asarray(llrs, dtype=np.float64)
    fin = np.isfinite(y) & np.isfinite(r)
    y, r, p = y[fin], r[fin], np.asarray(proteins)[fin]
    overall_auc = float(roc_auc_score(y, r))
    df = pd.DataFrame({"protein": p, "y": y, "risk": r})
    per_aucs = []
    for _, grp in df.groupby("protein"):
        yt = grp["y"].to_numpy()
        if len(np.unique(yt)) == 2:
            per_aucs.append(float(roc_auc_score(yt, grp["risk"].to_numpy())))
    return {
        "n_variants": int(len(y)),
        "n_proteins": int(df["protein"].nunique()),
        "overall_auroc": overall_auc,
        "per_protein_auroc": float(np.mean(per_aucs)) if per_aucs else overall_auc,
        "n_proteins_both_classes": int(len(per_aucs)),
    }


def eval_benchmarks_from_scorer(
    score_dataset_fn: Callable[[Dict[str, str], pd.DataFrame, str], np.ndarray],
    bench_dir: Path,
    tag: str,
    datasets: Sequence[str] = ("ClinVar", "BalancedClinVar", "DMS"),
    dms_variants_path: Optional[Path] = None,
) -> Dict[str, dict]:
    """Evaluate any variant scorer on ClinVar, BalancedClinVar, and optionally ProteinGym DMS."""
    out: Dict[str, dict] = {"tag": tag}
    for ds in datasets:
        if ds in ("ClinVar", "BalancedClinVar"):
            prefix = "Balanced" if ds == "BalancedClinVar" else ""
            seq_df = load_benchmark_csv(bench_dir, f"{prefix}ClinVar_sequences")
            var_df = load_benchmark_csv(bench_dir, f"{prefix}ClinVar_variants")
            seq_dct = dict(zip(seq_df["protein"], seq_df["wt_sequence"]))
            llrs = score_dataset_fn(seq_dct, var_df, ds)
            out[ds] = compute_clinical_metrics(
                var_df["clinvar_label"].to_numpy(),
                llrs,
                var_df["protein"].to_numpy(),
            )
        elif ds == "DMS":
            dms_ref = load_benchmark_csv(bench_dir, "DMS_ref_positions")
            var_path = dms_variants_path or (bench_dir / "DMS_variant_data.csv")
            if not var_path.exists():
                gz_alt = var_path.with_suffix(".csv.gz")
                if gz_alt.exists():
                    var_path = gz_alt
                else:
                    raise FileNotFoundError(
                        f"DMS_variant_data.csv not found at {var_path}. "
                        "Download from ProteinGym / VESM benchmarks to evaluate DMS."
                    )
            dms_var = read_table_auto(var_path)
            seq_dct = dict(zip(dms_ref["DMS_id"], dms_ref["target_seq"]))
            human_dms = set(
                dms_ref.loc[dms_ref["UniProt_ID"].astype(str).str.endswith("_HUMAN"), "DMS_id"]
            )
            var_renamed = dms_var.rename(columns={"DMS_id": "protein"})
            llrs = score_dataset_fn(seq_dct, var_renamed, "DMS")
            tmp = pd.DataFrame({
                "DMS_id": dms_var["DMS_id"].to_numpy(),
                "pred": llrs,
                "DMS_score": dms_var["DMS_score"].to_numpy(),
                "DMS_score_bin": dms_var["DMS_score_bin"].to_numpy(),
            })
            sp_all, asp_all, auc_all, sp_human, auc_human = [], [], [], [], []
            for dms_id, grp in tmp.groupby("DMS_id"):
                r = spearmanr(grp["pred"].to_numpy(), grp["DMS_score"].to_numpy()).statistic
                yb = grp["DMS_score_bin"].to_numpy()
                a = roc_auc_score(yb, grp["pred"].to_numpy()) if len(np.unique(yb)) == 2 else None
                if not np.isnan(r):
                    sp_all.append(float(r))
                    asp_all.append(float(abs(r)))
                    if dms_id in human_dms:
                        sp_human.append(float(r))
                if a is not None:
                    auc_all.append(float(a))
                    if dms_id in human_dms:
                        auc_human.append(float(a))
            out["DMS"] = {
                "n_variants": int(len(dms_var)),
                "n_assays": int(len(sp_all)),
                "mean_spearman": float(np.mean(sp_all)),
                "mean_abs_spearman": float(np.mean(asp_all)),
                "mean_bin_auroc": float(np.mean(auc_all)),
                "n_human_assays": int(len(sp_human)),
                "human_mean_spearman": float(np.mean(sp_human)),
                "human_mean_bin_auroc": float(np.mean(auc_human)),
            }
    return out


def fit_platt_and_oddspath(
    clin_val_llr: np.ndarray,
    clin_val_y: np.ndarray,
    bcv_llr: np.ndarray,
    bcv_y: np.ndarray,
    cv_llr: np.ndarray,
    cv_y: np.ndarray,
) -> dict:
    """
    Fit:
      1. Out-of-sample 2-parameter Platt logistic calibration on disjoint `clin_val`.
      2. Monotonic Pejaver et al. (AJHG 2022) local OddsPath LR_local(r) thresholds on BalancedClinVar.
    """
    val_risk = -np.asarray(clin_val_llr, dtype=np.float64)
    val_y = np.asarray(clin_val_y, dtype=np.float64)
    fin_v = np.isfinite(val_risk) & np.isfinite(val_y)
    vr, vy = val_risk[fin_v], val_y[fin_v]
    mu_v, sd_v = float(np.mean(vr)), float(max(1e-6, np.std(vr)))
    vr_z = (vr - mu_v) / sd_v

    def _nll(params):
        a, b = params
        zz = np.clip(a * vr_z + b, -30.0, 30.0)
        p = np.clip(1.0 / (1.0 + np.exp(-zz)), 1e-7, 1.0 - 1e-7)
        return -float(np.mean(vy * np.log(p) + (1.0 - vy) * np.log(1.0 - p)))

    res = minimize(_nll, x0=[1.5, 0.0], method="BFGS")
    a_opt, b_opt = float(res.x[0]), float(res.x[1])

    def risk_to_prob(r: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(a_opt * ((r - mu_v) / sd_v) + b_opt, -30.0, 30.0)))

    def _fit_local_lr(risk_raw: np.ndarray, y_raw: np.ndarray, window_frac: float = 0.05):
        m = np.isfinite(risk_raw)
        r, y = risk_raw[m], y_raw[m].astype(np.float64)
        ord_i = np.argsort(r, kind="mergesort")
        rs, ys = r[ord_i], y[ord_i]
        n = len(ys)
        pi = float(ys.mean())
        prior_odds = pi / (1.0 - pi)
        hw = max(50, int(0.5 * window_frac * n))
        csum = np.concatenate([[0.0], np.cumsum(ys)])
        i0 = np.maximum(0, np.arange(n) - hw)
        i1 = np.minimum(n, np.arange(n) + hw + 1)
        local_p = (csum[i1] - csum[i0]) / np.maximum(1, i1 - i0)
        iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, increasing=True)
        p_mono = iso.fit_transform(rs, local_p)
        lr_local = (p_mono / (1.0 - p_mono)) / prior_odds
        cuts = [
            float(rs[lr_local <= 1.0 / 18.7].max()) if np.any(lr_local <= 1.0 / 18.7) else float("-inf"),
            float(rs[lr_local <= 1.0 / 4.33].max()) if np.any(lr_local <= 1.0 / 4.33) else float("-inf"),
            float(rs[lr_local <= 1.0 / 2.08].max()) if np.any(lr_local <= 1.0 / 2.08) else float("-inf"),
            float(rs[lr_local >= 2.08].min()) if np.any(lr_local >= 2.08) else float("inf"),
            float(rs[lr_local >= 4.33].min()) if np.any(lr_local >= 4.33) else float("inf"),
            float(rs[lr_local >= 18.7].min()) if np.any(lr_local >= 18.7) else float("inf"),
        ]
        r_uniq, lr_uniq = [], []
        s_idx = 0
        while s_idx < n:
            e_idx = s_idx + 1
            while e_idx < n and rs[e_idx] == rs[s_idx]:
                e_idx += 1
            r_uniq.append(float(rs[s_idx]))
            lr_uniq.append(float(np.mean(lr_local[s_idx:e_idx])))
            s_idx = e_idx
        r_u = np.array(r_uniq, dtype=np.float64)
        lr_u = np.maximum.accumulate(np.array(lr_uniq, dtype=np.float64))
        r_grid = np.linspace(float(r_u[0]), float(r_u[-1]), 10000, dtype=np.float64)
        lr_grid = np.interp(r_grid, r_u, lr_u)
        return cuts, r_grid, lr_grid, rs, ys

    bcv_r = -np.asarray(bcv_llr, dtype=np.float64)
    cv_r = -np.asarray(cv_llr, dtype=np.float64)
    cuts_bcv, r_grid, lr_grid, bcv_rs, bcv_ys = _fit_local_lr(bcv_r, np.asarray(bcv_y, dtype=np.int32), 0.05)
    cuts_cv_ref, _, _, _, _ = _fit_local_lr(cv_r, np.asarray(cv_y, dtype=np.int32), 0.05)
    cuts_cval_ref, _, _, _, _ = _fit_local_lr(val_risk, val_y, 0.08)

    def classify_idx(r: np.ndarray) -> np.ndarray:
        c = cuts_bcv
        idx = np.full(r.shape, 3, dtype=np.int8)
        idx[r <= c[2]] = 2
        idx[r <= c[1]] = 1
        idx[r <= c[0]] = 0
        idx[r >= c[3]] = 4
        idx[r >= c[4]] = 5
        idx[r >= c[5]] = 6
        return idx

    bcv_cls = classify_idx(bcv_rs)
    cv_fin = np.isfinite(cv_r)
    cv_rf, cv_yf = cv_r[cv_fin], np.asarray(cv_y, dtype=np.int32)[cv_fin]
    cv_cls = classify_idx(cv_rf)
    n_cv_pos = max(1, int((cv_yf == 1).sum()))
    n_cv_neg = max(1, int((cv_yf == 0).sum()))

    tier_stats = []
    for ti, (tname, direction, crit) in enumerate(SVI_CRITERIA):
        m_b = bcv_cls == ti
        n_b = int(m_b.sum())
        if direction == "Pathogenic":
            prec_or_npv = float(bcv_ys[m_b].mean()) if n_b > 0 else float("nan")
            cum_yield = float(100.0 * (cv_yf[cv_cls >= ti] == 1).sum() / n_cv_pos)
        elif direction == "Benign":
            prec_or_npv = float((1.0 - bcv_ys[m_b]).mean()) if n_b > 0 else float("nan")
            cum_yield = float(100.0 * (cv_yf[cv_cls <= ti] == 0).sum() / n_cv_neg)
        else:
            prec_or_npv = float(bcv_ys[m_b].mean()) if n_b > 0 else float("nan")
            cum_yield = float(100.0 * (cv_cls == 3).sum() / len(cv_yf))
        r_min = float("-inf") if ti == 0 else float(cuts_bcv[ti - 1])
        r_max = float("inf") if ti == 6 else float(cuts_bcv[ti])
        tier_stats.append({
            "clingen_svi_class": tname,
            "acmg_direction": direction,
            "oddspath_lr_criterion": crit,
            "risk_score_min": r_min,
            "risk_score_max": r_max,
            "pathogenicity_prob_min": 0.0 if not np.isfinite(r_min) else float(risk_to_prob(np.array([r_min]))[0]),
            "pathogenicity_prob_max": 1.0 if not np.isfinite(r_max) else float(risk_to_prob(np.array([r_max]))[0]),
            "bcv_tier_n": n_b,
            "bcv_tier_precision_or_npv": prec_or_npv,
            "clinvar_cumulative_tail_yield_pct": cum_yield,
        })

    return {
        "platt": {"mu_v": mu_v, "sd_v": sd_v, "a": a_opt, "b": b_opt, "n_clin_val": int(len(vy))},
        "cuts_bcv": cuts_bcv,
        "cuts_clinvar_ref": cuts_cv_ref,
        "cuts_clin_val_ref": cuts_cval_ref,
        "r_grid": r_grid,
        "lr_grid": lr_grid,
        "tier_stats": tier_stats,
    }
