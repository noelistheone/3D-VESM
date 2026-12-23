#!/usr/bin/env python3
"""
Train 3D-VESM with two-phase interleaved co-distillation and disjoint clinical ranking,
followed by top-down cascade distillation (3B -> 650M -> 150M -> 35M).
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import ctypes
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.geometry import collate_geom_batch  # noqa: E402
from src.losses import (  # noqa: E402
    ClinVariantQueue,
    build_padded_tgt,
    compute_aux_denoise_loss,
    compute_clinical_loss,
    compute_distill_loss,
    compute_nonlocal_gram_loss,
    make_sc_masked_inputs,
)
from src.model import (  # noqa: E402
    EXPERT_SPECS,
    LLR_EXPERT_MAP,
    SCALE_CONFIGS,
    CrossDimProjector,
    ThreeDVESM,
    build_3d_vesm_model,
)
from src.stores import DiskSeqQuantStore, LLRDictStore, append_quantized_seq  # noqa: E402
from src.utils import compute_target_stats, make_length_bucketed_batches, set_seed  # noqa: E402


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def make_protein_grouped_clin_batches(
    wins: Sequence[dict],
    max_wins_per_batch: int = 8,
    seed: int = 42,
) -> List[List[dict]]:
    by_p: Dict[str, List[dict]] = {}
    for w in wins:
        by_p.setdefault(w["base_acc"], []).append(w)

    groups = [(max(len(ws["win_seq"]) for ws in lst), lst) for lst in by_p.values()]
    groups.sort(key=lambda x: x[0])
    n_bkt = min(12, max(1, len(groups) // 30))
    bkt_sz = max(1, math.ceil(len(groups) / n_bkt))
    rng = np.random.RandomState(seed)

    batches: List[List[dict]] = []
    for s in range(0, len(groups), bkt_sz):
        sub_g = [g[1] for g in groups[s : s + bkt_sz]]
        for pi in rng.permutation(len(sub_g)):
            g_wins = sub_g[pi]
            lim = max(3, max_wins_per_batch // 2) if max(len(w["win_seq"]) for w in g_wins) > 650 else max_wins_per_batch
            cur: List[dict] = []
            for j0 in range(0, len(g_wins), lim):
                chunk = g_wins[j0 : j0 + lim]
                if cur and len(cur) + len(chunk) > lim:
                    batches.append(cur)
                    cur = []
                cur.extend(chunk)
            if cur:
                batches.append(cur)
    rng.shuffle(batches)
    return batches


def build_optimizer(
    model: ThreeDVESM,
    lr_backbone: float,
    lr_adapter: float,
    lr_calib: float,
    extra_params: Sequence[nn.Parameter] = (),
):
    """Anchor-safe AdamW: zero weight decay on pretrained backbone parameters."""
    bb_params, ad_params, cal_params = [], [], list(extra_params)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("esm_model."):
            bb_params.append(p)
        elif name.startswith("calib_head."):
            cal_params.append(p)
        else:
            ad_params.append(p)
    groups = []
    if bb_params:
        groups.append({"params": bb_params, "lr": lr_backbone, "weight_decay": 0.0})
    if ad_params:
        groups.append({"params": ad_params, "lr": lr_adapter, "weight_decay": 0.01})
    if cal_params:
        groups.append({"params": cal_params, "lr": lr_calib, "weight_decay": 0.03})
    return torch.optim.AdamW(groups), bb_params + ad_params + cal_params


@torch.no_grad()
def evaluate_corpus_val(
    model: ThreeDVESM,
    tok,
    val_accs: Sequence[str],
    corpus_geom: dict,
    hid_stores: Dict[str, DiskSeqQuantStore],
    llr_stores: Dict[str, LLRDictStore],
    targets: dict,
    mu_tea: float,
    sig_tea: float,
    batch_size: int = 8,
    cal_weight_head: float = 0.0,
    targets_seq: Optional[dict] = None,
    mu_seq: Optional[float] = None,
    sig_seq: Optional[float] = None,
) -> Tuple[float, float]:
    model.eval()
    batches = make_length_bucketed_batches(val_accs, {a: corpus_geom[a]["seq"] for a in val_accs}, batch_size, seed=1)
    l_sum, p_sum, n_b = 0.0, 0.0, 0
    for sub in batches:
        seqs = [corpus_geom[a]["seq"] for a in sub]
        inp = tok(seqs, padding="longest", return_tensors="pt").to("cuda")
        M = inp["input_ids"].shape[1] - 2
        geom = collate_geom_batch(sub, corpus_geom, M, device="cuda")
        exps = {n: st.get_batch_gpu(sub, M, device="cuda") for n, st in hid_stores.items()}
        ellrs = {sh: lst.get_batch_gpu(sub, M, device="cuda") for sh, lst in llr_stores.items()}
        tgt = build_padded_tgt(sub, targets, inp["input_ids"].shape[1], device="cuda")[:, 1 : 1 + M, :]
        tgt_s = None if targets_seq is None else build_padded_tgt(sub, targets_seq, inp["input_ids"].shape[1], device="cuda")[:, 1 : 1 + M, :]
        out = model(inp["input_ids"], inp["attention_mask"], geom, exps, ellrs)
        loss, pcorr = compute_distill_loss(
            out, tgt, mu_tea, sig_tea,
            cal_weight_head=cal_weight_head, tgt_seq=tgt_s, mu_seq=mu_seq, sig_seq=sig_seq,
        )
        l_sum += float(loss.item())
        p_sum += pcorr
        n_b += 1
    return l_sum / max(1, n_b), p_sum / max(1, n_b)


@torch.no_grad()
def evaluate_clin_val(
    model: ThreeDVESM,
    tok,
    clin_val_wins: Sequence[dict],
    clin_geom: dict,
    hid_stores: Dict[str, DiskSeqQuantStore],
    llr_stores: Dict[str, LLRDictStore],
    batch_size: int = 8,
) -> Dict[str, float]:
    model.eval()
    ord_w = sorted(clin_val_wins, key=lambda w: len(w["win_seq"]))
    ys, risks, bases = [], [], []
    idx = 0
    while idx < len(ord_w):
        max_l = len(ord_w[min(idx + batch_size - 1, len(ord_w) - 1)]["win_seq"])
        bs = max(2, batch_size // 2) if max_l > 650 else batch_size
        sub = ord_w[idx : idx + bs]
        seqs = [w["win_seq"] for w in sub]
        inp = tok(seqs, padding="longest", return_tensors="pt").to("cuda")
        M = inp["input_ids"].shape[1] - 2
        geom = collate_geom_batch(seqs, clin_geom, M, device="cuda")
        exps = {n: st.get_batch_gpu(seqs, M, device="cuda") for n, st in hid_stores.items()}
        ellrs = {sh: lst.get_batch_gpu(seqs, M, device="cuda") for sh, lst in llr_stores.items()}
        llrs20 = model(inp["input_ids"], inp["attention_mask"], geom, exps, ellrs)["llrs20"]
        for bi, w in enumerate(sub):
            for pos0, mt, y in w["variants"]:
                risks.append(float(-llrs20[bi, pos0, mt].item()))
                ys.append(float(y))
                bases.append(w["base_acc"])
        idx += len(sub)

    y_np = np.asarray(ys, dtype=np.float32)
    r_np = np.asarray(risks, dtype=np.float32)
    cv_ov = float(roc_auc_score(y_np, r_np))
    df = pd.DataFrame({"p": bases, "y": y_np, "r": r_np})
    pps, b_y, b_r, b_w = [], [], [], []
    for _, grp in df.groupby("p"):
        yg, rg = grp["y"].to_numpy(), grp["r"].to_numpy()
        if len(np.unique(yg)) == 2:
            pps.append(float(roc_auc_score(yg, rg)))
            w = np.where(yg > 0.5, 0.5 / (yg > 0.5).sum(), 0.5 / (yg <= 0.5).sum())
            b_y.append(yg)
            b_r.append(rg)
            b_w.append(w)
    pp = float(np.mean(pps)) if pps else cv_ov
    bcv_ov = float(roc_auc_score(np.concatenate(b_y), np.concatenate(b_r), sample_weight=np.concatenate(b_w))) if b_y else cv_ov
    return {"cv_ov": cv_ov, "bcv_ov": bcv_ov, "pp": pp}


@torch.no_grad()
def fit_crossdim_ridge(
    student: ThreeDVESM,
    tok,
    scale: str,
    corpus_geom: dict,
    c_hid: Dict[str, DiskSeqQuantStore],
    c_llr: Dict[str, LLRDictStore],
    teacher_h_store: DiskSeqQuantStore,
    train_accs: Sequence[str],
) -> CrossDimProjector:
    l_mid = int(SCALE_CONFIGS[scale]["mid_layer"])
    d_in = int(SCALE_CONFIGS[scale]["hidden_size"])
    d_out = int(teacher_h_store.d_emb)
    student.eval()
    sub_accs = list(train_accs[:600])
    seq_map = {a: corpus_geom[a]["seq"] for a in sub_accs}
    batches = make_length_bucketed_batches(sub_accs, seq_map, batch_size=8 if scale != "150M" else 12, seed=42)
    xs, ys = [], []
    rng = np.random.RandomState(42)
    for sub in batches:
        inp = tok([seq_map[a] for a in sub], padding="longest", return_tensors="pt").to("cuda")
        M = inp["input_ids"].shape[1] - 2
        geom = collate_geom_batch(sub, corpus_geom, M, device="cuda")
        exps = {n: st.get_batch_gpu(sub, M, device="cuda") for n, st in c_hid.items()}
        ellrs = {sh: lst.get_batch_gpu(sub, M, device="cuda") for sh, lst in c_llr.items()}
        h_s = student(inp["input_ids"], inp["attention_mask"], geom, exps, ellrs, return_layer_idx=l_mid)["h_layer"]
        h_t = teacher_h_store.get_batch_gpu(sub, M, device="cuda")
        for bi, a in enumerate(sub):
            L = len(seq_map[a])
            pick = torch.from_numpy(np.sort(rng.choice(L, size=min(32, L), replace=False))).long().cuda()
            xs.append(h_s[bi, pick].float())
            ys.append(h_t[bi, pick].float())
    X = torch.cat(xs, dim=0)
    Y = torch.cat(ys, dim=0)
    X_aug = torch.cat([X, torch.ones((X.shape[0], 1), device="cuda")], dim=1)
    reg = 10.0 * torch.eye(d_in + 1, device="cuda", dtype=torch.float64)
    reg[-1, -1] = 0.0
    W = torch.linalg.solve(X_aug.double().T @ X_aug.double() + reg, X_aug.double().T @ Y.double())[:d_in, :].T.float().cpu()
    return CrossDimProjector(d_in, d_out, W).cuda()


@torch.no_grad()
def export_teacher_corpus(
    model_3b: ThreeDVESM,
    tok,
    corpus_geom: dict,
    c_hid: Dict[str, DiskSeqQuantStore],
    c_llr: Dict[str, LLRDictStore],
    corpus_accs: Sequence[str],
    out_dir: Path,
) -> None:
    model_3b.eval()
    order = sorted(corpus_accs, key=lambda a: len(corpus_geom[a]["seq"]))
    llrs_out: Dict[str, np.ndarray] = {}
    offsets: Dict[str, Tuple[int, int]] = {}
    cur = 0
    pref = "teacher3b_h32"
    with open(out_dir / f"{pref}_q8.bin", "wb") as fq, open(out_dir / f"{pref}_scale.bin", "wb") as fs:
        idx = 0
        while idx < len(order):
            max_l = len(corpus_geom[order[min(idx + 7, len(order) - 1)]]["seq"])
            bs = 4 if max_l > 650 else 8
            sub = order[idx : idx + bs]
            seqs = [corpus_geom[a]["seq"] for a in sub]
            inp = tok(seqs, padding="longest", return_tensors="pt").to("cuda")
            M = inp["input_ids"].shape[1] - 2
            geom = collate_geom_batch(sub, corpus_geom, M, device="cuda")
            exps = {n: st.get_batch_gpu(sub, M, device="cuda") for n, st in c_hid.items()}
            ellrs = {sh: lst.get_batch_gpu(sub, M, device="cuda") for sh, lst in c_llr.items()}
            out = model_3b(inp["input_ids"], inp["attention_mask"], geom, exps, ellrs, return_layer_idx=32)
            for bi, a in enumerate(sub):
                L = len(seqs[bi])
                llrs_out[a] = out["llrs20"][bi, :L, :].cpu().numpy().astype(np.float16)
                cur = append_quantized_seq(fq, fs, offsets, cur, a, out["h_layer"][bi, :L, :])
            idx += len(sub)
    torch.save(llrs_out, out_dir / "teacher3b_llrs.pt")
    (out_dir / f"{pref}_meta.json").write_text(json.dumps({"n_tot_tok": cur, "d_emb": 2560, "offsets": offsets}))


def train_scale(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    cache_dir = args.cache_dir
    out_ckpt = args.out_ckpt
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    splits = torch.load(args.splits_path, map_location="cpu", weights_only=False)
    corpus_geom = torch.load(args.corpus_geom_path, map_location="cpu", weights_only=False)
    clin_geom = torch.load(args.clin_geom_path, map_location="cpu", weights_only=False)
    expert_stats = torch.load(args.expert_stats_path, map_location="cpu", weights_only=False)
    targets = torch.load(args.targets_path, map_location="cpu", weights_only=False)["targets"]

    tr_accs = splits["corpus_train_accs"]
    va_accs = splits["corpus_val_accs"]
    clin_tr = splits["clin_train_wins"]
    clin_va = splits["clin_val_wins"]
    seq_map = {a: corpus_geom[a]["seq"] for a in tr_accs}
    mu_tea, sig_tea = compute_target_stats(targets, seq_map, tr_accs)

    is_student = args.scale != "3B" and args.teacher_llrs_path is not None and args.teacher_h_prefix is not None
    teacher_llrs = None
    mu_apex, sig_apex = mu_tea, sig_tea
    if is_student:
        teacher_llrs = torch.load(args.teacher_llrs_path, map_location="cpu", weights_only=False)
        mu_apex, sig_apex = compute_target_stats(teacher_llrs, seq_map, tr_accs)

    model, tok = build_3d_vesm_model(
        args.scale,
        expert_stats,
        vesm_ckpt=args.vesm_ckpt,
        ckpt_path=args.init_ckpt,
        device="cuda",
        use_grad_ckpt=(args.scale != "35M"),
        local_files_only=not args.allow_hf_download,
    )
    free_memory()

    c_hid = {n: DiskSeqQuantStore(cache_dir, f"{args.corpus_prefix}_{n}") for n, _ in EXPERT_SPECS}
    c_llr = {sh: LLRDictStore(torch.load(cache_dir / f"{args.corpus_llr_prefix}_{sh}.pt", map_location="cpu", weights_only=False)) for _, sh in LLR_EXPERT_MAP}
    cl_hid = {n: DiskSeqQuantStore(cache_dir, f"{args.clin_prefix}_{n}") for n, _ in EXPERT_SPECS}
    cl_llr = {sh: LLRDictStore(torch.load(cache_dir / f"{args.clin_llr_prefix}_{sh}.pt", map_location="cpu", weights_only=False)) for _, sh in LLR_EXPERT_MAP}

    proj = None
    teacher_h_store = None
    if is_student:
        teacher_h_store = DiskSeqQuantStore(cache_dir, args.teacher_h_prefix)
        proj = fit_crossdim_ridge(model, tok, args.scale, corpus_geom, c_hid, c_llr, teacher_h_store, tr_accs)

    hp = {
        "3B": dict(sa=2, sb=2, lr_bb=1.2e-5, lr_ad=1.3e-4, lr_cal=1.8e-4, bs_c=4, bs_cl=6, ga=2),
        "650M": dict(sa=0 if args.init_ckpt else 2, sb=2, lr_bb=1.0e-5, lr_ad=1.0e-4, lr_cal=1.2e-4, bs_c=6, bs_cl=8, ga=1),
        "150M": dict(sa=2, sb=3, lr_bb=2.5e-5, lr_ad=1.6e-4, lr_cal=2.0e-4, bs_c=8, bs_cl=10, ga=1),
        "35M": dict(sa=2, sb=3, lr_bb=4.0e-5, lr_ad=1.8e-4, lr_cal=2.2e-4, bs_c=12, bs_cl=12, ga=1),
    }[args.scale]

    stage_a_ep = args.stage_a_epochs if args.stage_a_epochs is not None else hp["sa"]
    stage_b_ep = args.stage_b_epochs if args.stage_b_epochs is not None else hp["sb"]
    total_ep = stage_a_ep + stage_b_ep
    l_mid = int(SCALE_CONFIGS[args.scale]["mid_layer"])
    cal_alpha = nn.Parameter(torch.tensor(1.0, device="cuda"))
    cal_tau = nn.Parameter(torch.tensor(6.0, device="cuda"))
    extra_p = (list(proj.parameters()) if proj is not None else []) + [cal_alpha, cal_tau]

    n_corp = len(make_length_bucketed_batches(tr_accs, seq_map, hp["bs_c"], seed=42))
    n_clin = len(make_protein_grouped_clin_batches(clin_tr, hp["bs_cl"], seed=42))
    corp_steps = math.ceil(n_corp / hp["ga"])

    if stage_a_ep > 0:
        model.freeze_backbone_only_adapters()
        opt, params = build_optimizer(model, 0.0, 4.0e-4, 4.0e-4, extra_params=extra_p)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=stage_a_ep * (corp_steps + n_clin) + 40, eta_min=4e-5)
    else:
        model.freeze_for_training()
        model.capture_backbone_anchor()
        opt, params = build_optimizer(model, hp["lr_bb"], hp["lr_ad"], hp["lr_cal"], extra_params=extra_p)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=stage_b_ep * (corp_steps + n_clin) + 60, eta_min=1.5e-6)

    mask_id = int(tok.mask_token_id)
    best_vscore = -1e9
    clin_queue = ClinVariantQueue(max_size=768)

    for ep in range(1, total_ep + 1):
        if stage_a_ep > 0 and ep == stage_a_ep + 1:
            del opt, params, sched
            free_memory()
            model.freeze_for_training()
            model.capture_backbone_anchor()
            opt, params = build_optimizer(model, hp["lr_bb"], hp["lr_ad"], hp["lr_cal"], extra_params=extra_p)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=stage_b_ep * (corp_steps + n_clin) + 60, eta_min=1.5e-6)

        is_b = (stage_a_ep == 0) or (ep > stage_a_ep)
        w_mid = 0.14 - 0.10 * ((ep - 1) / max(1, total_ep - 1))
        t_ep = time.time()

        corp_batches = make_length_bucketed_batches(tr_accs, seq_map, hp["bs_c"], seed=300 + ep)
        clin_batches = make_protein_grouped_clin_batches(clin_tr, hp["bs_cl"], seed=400 + ep)
        n_cyc = 24
        c_idx = [list(a) for a in np.array_split(np.arange(len(corp_batches)), n_cyc)]
        cl_idx = [list(a) for a in np.array_split(np.arange(len(clin_batches)), n_cyc)]
        clin_queue.reset()

        for ci, cli in zip(c_idx, cl_idx):
            model.train()
            if proj is not None:
                proj.train()
            opt.zero_grad(set_to_none=True)
            for step_c, bi_c in enumerate(ci, 1):
                sub = corp_batches[bi_c]
                chunks = [sub[:2], sub[2:]] if (max(len(seq_map[a]) for a in sub) > 700 and len(sub) > 2) else [sub]
                for ch in chunks:
                    wt_ch = (len(ch) / float(len(sub))) / float(hp["ga"])
                    inp = tok([seq_map[a] for a in ch], padding="longest", return_tensors="pt").to("cuda")
                    clean_ids, attn_m = inp["input_ids"], inp["attention_mask"]
                    M = clean_ids.shape[1] - 2
                    geom = collate_geom_batch(ch, corpus_geom, M, device="cuda")
                    exps = {n: st.get_batch_gpu(ch, M, device="cuda") for n, st in c_hid.items()}
                    ellrs = {sh: lst.get_batch_gpu(ch, M, device="cuda") for sh, lst in c_llr.items()}
                    drop_3d = torch.rand(len(ch), device="cuda") < 0.05

                    if is_student:
                        tgt_t = build_padded_tgt(ch, teacher_llrs, clean_ids.shape[1], device="cuda")[:, 1 : 1 + M, :]
                        tgt_s = build_padded_tgt(ch, targets, clean_ids.shape[1], device="cuda")[:, 1 : 1 + M, :]
                        out_c = model(clean_ids, attn_m, geom, exps, ellrs, drop_3d_mask=drop_3d, return_layer_idx=l_mid)
                        loss_d, _ = compute_distill_loss(out_c, tgt_t, mu_apex, sig_apex, cal_weight_head=0.60, tgt_seq=tgt_s, mu_seq=mu_tea, sig_seq=sig_tea)
                        h_t = teacher_h_store.get_batch_gpu(ch, M, device="cuda")
                        h_p = proj(out_c["h_layer"].float())
                        vm = geom["valid_3d"] & (~drop_3d.unsqueeze(1))
                        if vm.any():
                            cos_l = (1.0 - F.cosine_similarity(h_p[vm], h_t[vm], dim=-1)).mean()
                            mse_h = F.smooth_l1_loss(h_p[vm], h_t[vm], beta=1.0)
                            gt = [compute_nonlocal_gram_loss(h_p[b][vm[b]], h_t[b][vm[b]]) for b in range(h_p.shape[0]) if int(vm[b].sum().item()) >= 16]
                            gl = torch.stack(gt).mean() if gt else torch.zeros((), device="cuda")
                            loss_d = loss_d + w_mid * (cos_l + 0.15 * mse_h + 0.35 * gl)
                    else:
                        tgt_s = build_padded_tgt(ch, targets, clean_ids.shape[1], device="cuda")[:, 1 : 1 + M, :]
                        out_c = model(clean_ids, attn_m, geom, exps, ellrs, drop_3d_mask=drop_3d)
                        loss_d, _ = compute_distill_loss(out_c, tgt_s, mu_tea, sig_tea, cal_weight_head=0.0)
                    if is_b:
                        loss_d = loss_d + args.anchor_weight * model.compute_anchor_loss()
                    (loss_d * wt_ch).backward()
                    del out_c

                    if step_c % 2 == 1:
                        masked_ids, m_full, m_res = make_sc_masked_inputs(clean_ids, mask_id, mask_prob=0.15)
                        tgt_full = build_padded_tgt(ch, targets, clean_ids.shape[1], device="cuda")
                        out_s = model(masked_ids, attn_m, geom, exps, ellrs, clean_ids_for_wt=clean_ids, use_pure_self=m_res, return_aux_denoise=True)
                        loss_s = 0.20 * compute_aux_denoise_loss(out_s["aux_aa_logits"], clean_ids, m_full, tgt_full, -9.22027, mu_tea, sig_tea)
                        (loss_s * wt_ch).backward()
                        del out_s

                if (step_c % hp["ga"] == 0) or (step_c == len(ci)):
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

            model.train()
            for bi_cl in cli:
                w_sub = clin_batches[bi_cl]
                seqs = [w["win_seq"] for w in w_sub]
                inp = tok(seqs, padding="longest", return_tensors="pt").to("cuda")
                M = inp["input_ids"].shape[1] - 2
                geom = collate_geom_batch(seqs, clin_geom, M, device="cuda")
                exps = {n: st.get_batch_gpu(seqs, M, device="cuda") for n, st in cl_hid.items()}
                ellrs = {sh: lst.get_batch_gpu(seqs, M, device="cuda") for sh, lst in cl_llr.items()}
                opt.zero_grad(set_to_none=True)
                out_cl = model(inp["input_ids"], inp["attention_mask"], geom, exps, ellrs)
                loss_cl = compute_clinical_loss(
                    out_cl, w_sub, cal_alpha, cal_tau,
                    clin_queue=clin_queue, w_within=args.w_within, w_bal=args.w_bal, w_glob=args.w_glob,
                )
                if is_b:
                    loss_cl = loss_cl + args.anchor_weight * model.compute_anchor_loss()
                loss_cl.backward()
                del out_cl
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()

        cm = evaluate_clin_val(model, tok, clin_va, clin_geom, cl_hid, cl_llr, batch_size=min(10, hp["bs_cl"]))
        if is_student:
            vl, vp = evaluate_corpus_val(
                model, tok, va_accs, corpus_geom, c_hid, c_llr, teacher_llrs, mu_apex, sig_apex,
                batch_size=min(10, hp["bs_c"]), cal_weight_head=0.60, targets_seq=targets, mu_seq=mu_tea, sig_seq=sig_tea,
            )
        else:
            vl, vp = evaluate_corpus_val(model, tok, va_accs, corpus_geom, c_hid, c_llr, targets, mu_tea, sig_tea, batch_size=min(10, hp["bs_c"]))

        vscore = 0.30 * cm["cv_ov"] + 0.35 * cm["bcv_ov"] + 0.35 * cm["pp"] + 0.25 * vp
        print(
            f"[3D-VESM {args.scale} ep {ep}/{total_ep}] corp_val={vp:.4f} (L={vl:.4f}) | "
            f"clin_val CV_ov={cm['cv_ov']:.4f} BCV_ov={cm['bcv_ov']:.4f} PP={cm['pp']:.4f} | score={vscore:.4f} ({time.time() - t_ep:.1f}s)",
            flush=True,
        )
        if vscore > best_vscore:
            best_vscore = vscore
            model.save_trainable_state(out_ckpt, extra_meta={"ep": ep, "vscore": vscore, "clin_val": cm, "corp_val_pcorr": vp})

    if args.export_teacher_dir is not None and args.scale == "3B":
        ck = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        model.esm_model.load_state_dict(ck["vesm_delta"], strict=False)
        model.bridge.load_state_dict(ck["bridge"], strict=True)
        model.adapters.load_state_dict(ck["adapters"], strict=True)
        model.calib_head.load_state_dict(ck["calib_head"], strict=True)
        args.export_teacher_dir.mkdir(parents=True, exist_ok=True)
        export_teacher_corpus(model, tok, corpus_geom, c_hid, c_llr, tr_accs + va_accs, args.export_teacher_dir)
        print(f"Exported 3B teacher targets and L32 hidden store to {args.export_teacher_dir}", flush=True)

    for st in list(c_hid.values()) + list(cl_hid.values()):
        st.close()
    if teacher_h_store is not None:
        teacher_h_store.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Train 3D-VESM apex 3B model or cascade-distilled students.")
    ap.add_argument("--scale", choices=["3B", "650M", "150M", "35M"], required=True)
    ap.add_argument("--vesm-ckpt", type=Path, required=True)
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--out-ckpt", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--splits-path", type=Path, required=True)
    ap.add_argument("--corpus-geom-path", type=Path, required=True)
    ap.add_argument("--clin-geom-path", type=Path, required=True)
    ap.add_argument("--targets-path", type=Path, required=True)
    ap.add_argument("--expert-stats-path", type=Path, default=REPO_ROOT / "data/expert_normalization_stats.pt")
    ap.add_argument("--corpus-prefix", type=str, default="corpus")
    ap.add_argument("--corpus-llr-prefix", type=str, default="corpus_llrs")
    ap.add_argument("--clin-prefix", type=str, default="clin")
    ap.add_argument("--clin-llr-prefix", type=str, default="clin_llrs")
    ap.add_argument("--teacher-llrs-path", type=Path, default=None)
    ap.add_argument("--teacher-h-prefix", type=str, default=None)
    ap.add_argument("--export-teacher-dir", type=Path, default=None)
    ap.add_argument("--stage-a-epochs", type=int, default=None)
    ap.add_argument("--stage-b-epochs", type=int, default=None)
    ap.add_argument("--anchor-weight", type=float, default=800.0)
    ap.add_argument("--w-within", type=float, default=0.45)
    ap.add_argument("--w-bal", type=float, default=0.35)
    ap.add_argument("--w-glob", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-hf-download", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(2)
    train_scale(args)


if __name__ == "__main__":
    main()
