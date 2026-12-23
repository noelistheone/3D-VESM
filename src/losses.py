"""Training objectives for 3D-VESM co-distillation, SC-Denoise, and queued clinical ranking."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def build_padded_tgt(
    sub_accs: Sequence[str],
    targets: dict,
    max_seq_len: int,
    device: str | torch.device = "cuda",
) -> torch.Tensor:
    out = torch.zeros((len(sub_accs), max_seq_len, 20), device=device, dtype=torch.float32)
    for bi, a in enumerate(sub_accs):
        t = targets[a]
        L = t.shape[0]
        out[bi, 1 : 1 + L, :] = torch.from_numpy(t.astype(np.float32)).to(device)
    return out


def make_sc_masked_inputs(
    clean_ids: torch.Tensor,
    mask_token_id: int,
    mask_prob: float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Randomly replace valid amino-acid tokens with `<mask>` for structure-conditioned denoising."""
    aa_valid = (clean_ids >= 4) & (clean_ids < 24)
    rand = torch.rand_like(clean_ids, dtype=torch.float32)
    m_full = aa_valid & (rand < mask_prob)
    for bi in range(clean_ids.shape[0]):
        if not m_full[bi].any() and aa_valid[bi].any():
            first = torch.nonzero(aa_valid[bi], as_tuple=True)[0][0]
            m_full[bi, first] = True
    masked_ids = torch.where(m_full, torch.full_like(clean_ids, mask_token_id), clean_ids)
    M = clean_ids.shape[1] - 2
    return masked_ids, m_full, m_full[:, 1 : 1 + M]


def compute_nonlocal_gram_loss(hz: torch.Tensor, ez: torch.Tensor) -> torch.Tensor:
    """MSE between non-local (|i-j| >= 6) cosine Gram matrices of projected student and teacher features."""
    L = hz.shape[0]
    if L < 12:
        return torch.zeros((), device=hz.device, dtype=torch.float32)
    hn = F.normalize(hz, dim=-1)
    en = F.normalize(ez, dim=-1)
    idx = torch.arange(L, device=hz.device)
    mask = (idx[:, None] + 6) <= idx[None, :]
    return F.mse_loss((hn @ hn.T)[mask], (en @ en.T)[mask])


class ClinVariantQueue:
    """Detached ring buffer of recent clinical risks for global and protein-balanced pairwise ranking."""

    def __init__(self, max_size: int = 768):
        self.max_size = int(max_size)
        self.r_buf: Optional[torch.Tensor] = None
        self.y_buf: Optional[torch.Tensor] = None
        self.w_buf: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self.r_buf = None
        self.y_buf = None
        self.w_buf = None

    def push(self, rn: torch.Tensor, y_t: torch.Tensor, bal_w: torch.Tensor) -> None:
        rn_d, y_d, w_d = rn.detach(), y_t.detach(), bal_w.detach()
        if self.r_buf is None:
            self.r_buf = rn_d[-self.max_size :]
            self.y_buf = y_d[-self.max_size :]
            self.w_buf = w_d[-self.max_size :]
        else:
            self.r_buf = torch.cat([self.r_buf, rn_d], dim=0)[-self.max_size :]
            self.y_buf = torch.cat([self.y_buf, y_d], dim=0)[-self.max_size :]
            self.w_buf = torch.cat([self.w_buf, w_d], dim=0)[-self.max_size :]


def compute_distill_loss(
    out: dict,
    tgt: torch.Tensor,
    mu_tea: float,
    sig_tea: float,
    cal_weight_head: float = 0.0,
    tgt_seq: Optional[torch.Tensor] = None,
    mu_seq: Optional[float] = None,
    sig_seq: Optional[float] = None,
) -> Tuple[torch.Tensor, float]:
    """Decoupled 3D-evolutionary co-distillation loss on sequence readout `y_seq` and `GeoCalibHead`."""
    llrs20 = out["llrs20"]
    y_seq = out["y_seq"]
    mask = out["non_wt20"]
    aa_mask = out["aa_valid"]
    denom = mask.sum().clamp(min=1.0)
    dev = llrs20.device

    t_seq = tgt if tgt_seq is None else tgt_seq
    m_s = mu_tea if mu_seq is None else mu_seq
    s_s = sig_tea if sig_seq is None else sig_seq

    def _calib_err(pred_mat: torch.Tensor, tgt_mat: torch.Tensor, sig_v: float) -> torch.Tensor:
        d = (pred_mat - tgt_mat) / sig_v
        return ((0.65 * d.pow(2) + 0.35 * F.smooth_l1_loss(d, torch.zeros_like(d), reduction="none", beta=0.5)) * mask).sum() / denom

    def _prot_and_site(pred_n: torch.Tensor, tgt_n: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float]:
        prot_losses, prot_corrs = [], []
        for bi in range(pred_n.shape[0]):
            mb = mask[bi] > 0.5
            pv = pred_n[bi][mb]
            tv = tgt_n[bi][mb]
            if pv.numel() >= 38:
                c = F.cosine_similarity((pv - pv.mean()).unsqueeze(0), (tv - tv.mean()).unsqueeze(0), dim=-1, eps=1e-6).squeeze(0)
                prot_losses.append(1.0 - c)
                prot_corrs.append(float(c.detach().item()))
        l_prot = torch.stack(prot_losses).mean() if prot_losses else torch.zeros((), device=dev)
        pcorr = float(sum(prot_corrs) / len(prot_corrs)) if prot_corrs else 0.0

        if aa_mask.any():
            m19 = mask[aa_mask]
            px = pred_n[aa_mask] * m19
            tx = tgt_n[aa_mask] * m19
            px = (px - px.sum(dim=-1, keepdim=True) / 19.0) * m19
            tx = (tx - tx.sum(dim=-1, keepdim=True) / 19.0) * m19
            l_site = (1.0 - F.cosine_similarity(px, tx, dim=-1, eps=1e-6)).mean()
        else:
            l_site = torch.zeros((), device=dev)
        return l_prot, l_site, pcorr

    lp_seq, ls_seq, _ = _prot_and_site((y_seq - m_s) / s_s, (t_seq - m_s) / s_s)
    loss_seq = 0.35 * _calib_err(y_seq, t_seq, s_s) + 0.65 * lp_seq + 0.45 * ls_seq

    lp_h, ls_h, pcorr_h = _prot_and_site((llrs20 - mu_tea) / sig_tea, (tgt - mu_tea) / sig_tea)
    m_bool = mask > 0.5
    std_pen_h = (
        0.05 * ((llrs20[m_bool].std(unbiased=False) / sig_tea) - 1.0).pow(2)
        if int(m_bool.sum().item()) >= 2
        else torch.zeros((), device=dev)
    )
    loss_head = 0.65 * lp_h + 0.45 * ls_h + std_pen_h
    if cal_weight_head > 0.0:
        loss_head = loss_head + cal_weight_head * _calib_err(llrs20, tgt, sig_tea)

    v3d = out["graph"]["valid_3d"]
    if v3d.any():
        w = out["soup_w"][v3d].clamp(min=1e-6)
        l_gate = 0.02 * (w * torch.log(w * 3.0)).sum(dim=-1).mean()
    else:
        l_gate = torch.zeros((), device=dev)

    return loss_seq + loss_head + l_gate, pcorr_h


def compute_aux_denoise_loss(
    aux_aa_logits: torch.Tensor,
    clean_ids: torch.Tensor,
    mask_positions: torch.Tensor,
    tgt: torch.Tensor,
    mu_base: float,
    mu_tea: float,
    sig_tea: float,
) -> torch.Tensor:
    """Decoupled structure-conditioned denoising loss applied to `aux_denoise_head` on masked residues."""
    logp = torch.log_softmax(aux_aa_logits.float(), dim=-1)
    aa_mask = ((clean_ids >= 4) & (clean_ids < 24)).float()
    wt_idx20 = (clean_ids - 4).clamp(0, 19)
    non_wt20 = (1 - F.one_hot(wt_idx20, num_classes=20)).float()
    llrs20 = logp - logp.gather(-1, wt_idx20.unsqueeze(-1))

    m_res = aa_mask * mask_positions.float()
    m = m_res.unsqueeze(-1) * non_wt20
    denom = m.sum().clamp(min=1.0)
    pred_n = (llrs20 - mu_base) / sig_tea
    tgt_n = (tgt - mu_tea) / sig_tea
    l_calib = (
        0.7 * ((pred_n - tgt_n).pow(2) * m).sum() / denom
        + 0.3 * (F.smooth_l1_loss(pred_n, tgt_n, reduction="none", beta=0.5) * m).sum() / denom
    )

    valid_pos = m_res > 0.5
    if valid_pos.any():
        m19 = non_wt20[valid_pos]
        px = pred_n[valid_pos] * m19
        tx = tgt_n[valid_pos] * m19
        px = (px - px.sum(dim=-1, keepdim=True) / 19.0) * m19
        tx = (tx - tx.sum(dim=-1, keepdim=True) / 19.0) * m19
        l_site = (1.0 - F.cosine_similarity(px, tx, dim=-1, eps=1e-6)).mean()
        l_ce = F.cross_entropy(aux_aa_logits.float()[valid_pos], wt_idx20[valid_pos])
    else:
        l_site = torch.zeros((), device=aux_aa_logits.device)
        l_ce = torch.zeros((), device=aux_aa_logits.device)
    return l_calib + 0.20 * l_site + 0.15 * l_ce


def compute_clinical_loss(
    out: dict,
    win_batch: Sequence[dict],
    cal_alpha: torch.Tensor,
    cal_tau: torch.Tensor,
    clin_queue: Optional[ClinVariantQueue] = None,
    w_within: float = 0.45,
    w_bal: float = 0.35,
    w_glob: float = 0.25,
    w_bce: float = 0.15,
    w_seq_keep: float = 0.25,
) -> torch.Tensor:
    """Dual within-protein, protein-balanced, and global queued clinical ranking loss with DMS anchor."""
    llrs20 = out["llrs20"]
    dev = llrs20.device
    risks, ys, p_strs = [], [], []
    for bi, w in enumerate(win_batch):
        b_acc = w["base_acc"]
        vs = w["variants"]
        pos_t = torch.tensor([v[0] for v in vs], device=dev, dtype=torch.long)
        mt_t = torch.tensor([v[1] for v in vs], device=dev, dtype=torch.long)
        risks.append(-llrs20[bi, pos_t, mt_t])
        for v in vs:
            ys.append(float(v[2]))
            p_strs.append(b_acc)

    r_all = torch.cat(risks, dim=0)
    y_np = np.asarray(ys, dtype=np.float32)
    y_t = torch.tensor(y_np, device=dev, dtype=torch.float32)
    rn = r_all / 4.0

    by_p: Dict[str, List[int]] = {}
    for idx_v, pa in enumerate(p_strs):
        by_p.setdefault(pa, []).append(idx_v)

    within_terms = []
    bal_w = np.zeros(len(y_np), dtype=np.float32)
    for idxs in by_p.values():
        idxs_arr = np.asarray(idxs, dtype=np.int64)
        yp = y_np[idxs_arr]
        pos_i = idxs_arr[yp > 0.5]
        neg_i = idxs_arr[yp <= 0.5]
        if len(pos_i) > 0 and len(neg_i) > 0:
            rp = rn[torch.tensor(pos_i, device=dev, dtype=torch.long)][:, None]
            rn_p = rn[torch.tensor(neg_i, device=dev, dtype=torch.long)][None, :]
            within_terms.append(F.softplus(-2.2 * (rp - rn_p)).mean())
            bal_w[pos_i] = 1.0 / len(pos_i)
            bal_w[neg_i] = 1.0 / len(neg_i)
        else:
            bal_w[idxs_arr] = 0.5 / len(idxs_arr)

    l_within = torch.stack(within_terms).mean() if within_terms else torch.zeros((), device=dev)
    bal_w_t = torch.tensor(bal_w, device=dev, dtype=torch.float32)

    is_pos = y_t > 0.5
    is_neg = ~is_pos
    margin_chunks, weight_chunks = [], []

    if clin_queue is not None and clin_queue.r_buf is not None:
        rq, yq, wq = clin_queue.r_buf, clin_queue.y_buf, clin_queue.w_buf
        q_pos = yq > 0.5
        q_neg = ~q_pos
        all_neg_r = torch.cat([rn[is_neg], rq[q_neg]], dim=0)
        all_neg_w = torch.cat([bal_w_t[is_neg], wq[q_neg]], dim=0)
        n_pos_pool = float(is_pos.sum().item() + q_pos.sum().item())
        n_neg_pool = float(is_neg.sum().item() + q_neg.sum().item())
    else:
        q_pos = None
        all_neg_r = rn[is_neg]
        all_neg_w = bal_w_t[is_neg]
        n_pos_pool = float(is_pos.sum().item())
        n_neg_pool = float(is_neg.sum().item())

    if is_pos.any() and all_neg_r.numel() > 0:
        margin_chunks.append((rn[is_pos][:, None] - all_neg_r[None, :]).reshape(-1))
        weight_chunks.append((bal_w_t[is_pos][:, None] * all_neg_w[None, :]).reshape(-1))
    if q_pos is not None and q_pos.any() and is_neg.any():
        margin_chunks.append((clin_queue.r_buf[q_pos][:, None] - rn[is_neg][None, :]).reshape(-1))
        weight_chunks.append((clin_queue.w_buf[q_pos][:, None] * bal_w_t[is_neg][None, :]).reshape(-1))

    if margin_chunks:
        pair_loss = F.softplus(-2.0 * torch.cat(margin_chunks, dim=0))
        all_w = torch.cat(weight_chunks, dim=0)
        l_glob = pair_loss.mean()
        l_bal = (pair_loss * all_w).sum() / all_w.sum().clamp(min=1e-6)
    else:
        l_glob = torch.zeros((), device=dev)
        l_bal = torch.zeros((), device=dev)

    if n_pos_pool > 0.5 and n_neg_pool > 0.5:
        alpha_v = F.softplus(cal_alpha) + 0.2
        pos_wt = torch.tensor(n_neg_pool / max(1.0, n_pos_pool), device=dev, dtype=torch.float32)
        l_bce = F.binary_cross_entropy_with_logits(alpha_v * (r_all - cal_tau), y_t, pos_weight=pos_wt)
    else:
        l_bce = torch.zeros((), device=dev)

    if clin_queue is not None:
        clin_queue.push(rn, y_t, bal_w_t)

    def _z_win(v: torch.Tensor) -> torch.Tensor:
        return (v - v.mean()) / v.std(unbiased=False).clamp(min=1e-4)

    seq_keep_terms = []
    m_nw = out["non_wt20"]
    y_seq_ref = out["y_seq"].detach()
    r_3d_ref = out["r_3d"].detach()
    for bi in range(llrs20.shape[0]):
        mb = m_nw[bi] > 0.5
        pv = llrs20[bi][mb]
        if pv.numel() >= 38:
            yv = y_seq_ref[bi][mb]
            rv = r_3d_ref[bi][mb]
            sv = (_z_win(yv) + 0.45 * _z_win(rv)) if float(rv.norm().item()) >= 1e-4 else _z_win(yv)
            c = F.cosine_similarity((pv - pv.mean()).unsqueeze(0), (sv - sv.mean()).unsqueeze(0), dim=-1, eps=1e-6).squeeze(0)
            seq_keep_terms.append(1.0 - c)
    l_keep = torch.stack(seq_keep_terms).mean() if seq_keep_terms else torch.zeros((), device=dev)

    return w_within * l_within + w_bal * l_bal + w_glob * l_glob + w_bce * l_bce + w_seq_keep * l_keep
