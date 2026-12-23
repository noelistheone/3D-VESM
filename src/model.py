"""Core 3D-VESM multimodal architecture (exact state-dict compatibility with released checkpoints)."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_utils
from transformers import AutoTokenizer, EsmForMaskedLM

from .geometry import build_3d_knn_graph, collate_geom_batch
from .stores import LLRDictStore
from .utils import (
    AA20,
    get_interval,
    keep_rotary_fp32,
    parse_mutation_first_pos,
    score_mutation_from_window_llr20,
)

SCALE_CONFIGS = {
    "35M": {
        "hf_id": "facebook/esm2_t12_35M_UR50D",
        "n_layers": 12,
        "hidden_size": 480,
        "fuse_layers": [7, 9, 11, 12],
        "d_attn": 192,
        "unfreeze_from": 5,
        "mid_layer": 10,
    },
    "150M": {
        "hf_id": "facebook/esm2_t30_150M_UR50D",
        "n_layers": 30,
        "hidden_size": 640,
        "fuse_layers": [22, 24, 26, 28, 30],
        "d_attn": 256,
        "unfreeze_from": 18,
        "mid_layer": 26,
    },
    "650M": {
        "hf_id": "facebook/esm2_t33_650M_UR50D",
        "n_layers": 33,
        "hidden_size": 1280,
        "fuse_layers": [25, 27, 29, 31, 33],
        "d_attn": 256,
        "unfreeze_from": 23,
        "mid_layer": 29,
    },
    "3B": {
        "hf_id": "facebook/esm2_t36_3B_UR50D",
        "n_layers": 36,
        "hidden_size": 2560,
        "fuse_layers": [28, 30, 32, 34, 36],
        "d_attn": 384,
        "unfreeze_from": 30,
        "mid_layer": 32,
    },
}

EXPERT_SPECS = [
    ("prosst_l11", 768),
    ("saprot650_l31", 1280),
    ("saprot13b_l61", 1280),
]

LLR_EXPERT_MAP = [
    ("prosst_l11", "prosst"),
    ("saprot650_l31", "saprot650"),
    ("saprot13b_l61", "saprot13b"),
]


class GeoCrossAdapter(nn.Module):
    """Multi-head SE(3)-invariant 3D spatial cross-attention + gated structural FFN block."""

    def __init__(self, d_vesm: int, d_s: int = 384, d_attn: int = 256, n_heads: int = 8, e_dim: int = 32):
        super().__init__()
        assert d_attn % n_heads == 0
        self.d_vesm = d_vesm
        self.d_attn = d_attn
        self.n_heads = n_heads
        self.d_head = d_attn // n_heads

        self.ln_h = nn.LayerNorm(d_vesm)
        self.q_proj = nn.Linear(d_vesm + d_s, d_attn)
        self.k_h_proj = nn.Linear(d_vesm, d_attn, bias=False)
        self.v_h_proj = nn.Linear(d_vesm, d_attn, bias=False)
        self.k_s_proj = nn.Linear(d_s, d_attn, bias=False)
        self.v_s_proj = nn.Linear(d_s, d_attn, bias=False)

        self.edge_k = nn.Linear(e_dim, d_attn, bias=False)
        self.edge_v = nn.Linear(e_dim, d_attn, bias=False)
        self.edge_bias = nn.Sequential(
            nn.Linear(e_dim, 64),
            nn.SiLU(),
            nn.Linear(64, n_heads),
        )
        self.out_proj = nn.Linear(d_attn, d_vesm)

        self.ln_ffn = nn.LayerNorm(d_vesm)
        self.ffn_down = nn.Linear(d_vesm + d_s, d_attn)
        self.ffn_up = nn.Linear(d_attn, d_vesm)

        self.gamma_attn = nn.Parameter(torch.ones(d_vesm))
        self.gamma_ffn = nn.Parameter(torch.ones(d_vesm))
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.zeros_(self.ffn_up.weight)
        nn.init.zeros_(self.ffn_up.bias)
        nn.init.zeros_(self.edge_bias[-1].bias)

    def forward(
        self,
        h_res: torch.Tensor,
        s_full: torch.Tensor,
        s_pure: torch.Tensor,
        graph: Dict[str, torch.Tensor],
        use_pure_self: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        in_dtype = h_res.dtype
        B, M, _ = h_res.shape
        nbr_idx = graph["nbr_idx"]
        nbr_valid = graph["nbr_valid"]
        edge_feat = graph["edge_feat"]
        q_res = graph["q"]
        q_nbr = graph["q_nbr"]
        k = nbr_idx.shape[-1]

        hf = h_res.float()
        hn = self.ln_h(hf)

        s_full_drop = F.dropout(s_full, p=0.10, training=self.training)
        if use_pure_self is not None:
            s_self = torch.where(use_pure_self.unsqueeze(-1), s_pure, s_full_drop)
        else:
            s_self = s_full_drop

        q = self.q_proj(torch.cat([hn, s_self], dim=-1)).view(B, M, self.n_heads, self.d_head)

        k_h_node = self.k_h_proj(hn)
        v_h_node = self.v_h_proj(hn)
        k_s_full_node = self.k_s_proj(s_full)
        v_s_full_node = self.v_s_proj(s_full)

        b_idx = torch.arange(B, device=hf.device).view(B, 1, 1).expand(B, M, k)
        k_nbr = k_h_node[b_idx, nbr_idx] + k_s_full_node[b_idx, nbr_idx] + self.edge_k(edge_feat)
        v_nbr = v_h_node[b_idx, nbr_idx] + v_s_full_node[b_idx, nbr_idx] + self.edge_v(edge_feat)

        k_self = (k_h_node + self.k_s_proj(s_self)).unsqueeze(2)
        v_self = (v_h_node + self.v_s_proj(s_self)).unsqueeze(2)

        K_all = torch.cat([k_self, k_nbr], dim=2).view(B, M, 1 + k, self.n_heads, self.d_head)
        V_all = torch.cat([v_self, v_nbr], dim=2).view(B, M, 1 + k, self.n_heads, self.d_head)

        att = torch.einsum("bmhd,bmnhd->bmhn", q, K_all) / math.sqrt(self.d_head)
        e_bias = self.edge_bias(edge_feat).permute(0, 1, 3, 2)
        zero_self = torch.zeros((B, M, self.n_heads, 1), device=hf.device, dtype=att.dtype)
        full_bias = torch.cat([zero_self, e_bias], dim=-1)

        q_slots = torch.log(torch.cat([q_res.unsqueeze(-1).clamp(min=1e-4), q_nbr.clamp(min=1e-4)], dim=-1)).unsqueeze(2)
        slot_valid = torch.cat([torch.ones((B, M, 1), device=hf.device, dtype=torch.bool), nbr_valid], dim=-1)

        att = (att + full_bias + q_slots).masked_fill(~slot_valid.unsqueeze(2), -1e4)
        probs = torch.softmax(att, dim=-1) * slot_valid.unsqueeze(2).float()

        ctx = torch.einsum("bmhn,bmnhd->bmhd", probs, V_all).reshape(B, M, self.d_attn)
        g_q = q_res.unsqueeze(-1)
        hf = hf + g_q * self.gamma_attn * self.out_proj(ctx)
        f_out = self.ffn_up(F.silu(self.ffn_down(torch.cat([self.ln_ffn(hf), s_self], dim=-1))))
        hf = hf + g_q * self.gamma_ffn * f_out

        return hf.to(in_dtype), (probs.detach() if return_attn else None)


class MultiExpert3DBridge(nn.Module):
    """Fuses hidden embeddings and 20-way substitution profiles + site moments from 3 structural experts."""

    def __init__(self, expert_stats: Dict[str, Dict[str, torch.Tensor]], d_s: int = 384, temp: float = 2.0):
        super().__init__()
        self.d_s = d_s
        self.temp = float(temp)
        for name, _ in EXPERT_SPECS:
            st = expert_stats[name]
            self.register_buffer(f"mu_{name}", st["mean"].float().clone())
            self.register_buffer(f"sd_{name}", st["std"].float().clamp(min=1e-5).clone())
            self.register_buffer(f"llrmu_{name}", st["llr_mean"].float().clone())
            self.register_buffer(f"llrsd_{name}", st["llr_std"].float().clamp(min=1e-4).clone())

        def _proj(d_in: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(d_in + 23, d_s),
                nn.LayerNorm(d_s),
                nn.SiLU(),
                nn.Linear(d_s, d_s),
            )

        self.proj_prosst_l11 = _proj(768)
        self.proj_saprot650_l31 = _proj(1280)
        self.proj_saprot13b_l61 = _proj(1280)

        self.gate_net = nn.Sequential(
            nn.Linear(3 * d_s + 6, 128),
            nn.SiLU(),
            nn.Linear(128, 3),
        )
        self.cat_mix = nn.Linear(3 * d_s, d_s)
        self.norm_full = nn.LayerNorm(d_s)

        self.emb_tdi = nn.Embedding(21, 64)
        self.emb_sst = nn.Embedding(2049, 16)
        self.sst_drop = nn.Dropout(0.25)
        self.pure_net = nn.Sequential(
            nn.Linear(64 + 16 + 32 + 6 + 1, d_s),
            nn.LayerNorm(d_s),
            nn.SiLU(),
            nn.Linear(d_s, d_s),
            nn.LayerNorm(d_s),
        )

    @staticmethod
    def _encode_llr_and_moments(
        raw_llr: torch.Tensor,
        mu: torch.Tensor,
        sd: torch.Tensor,
        non_wt20: torch.Tensor,
        v3d_b: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = ((raw_llr.float() - mu) / sd) * non_wt20 * v3d_b.unsqueeze(-1)
        cnt = non_wt20.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mean_z = z.sum(dim=-1, keepdim=True) / cnt
        var_z = (((z - mean_z) * non_wt20).pow(2).sum(dim=-1, keepdim=True)) / cnt
        std_z = torch.sqrt(var_z + 1e-5)
        min_z = z.masked_fill(non_wt20 < 0.5, 1e4).amin(dim=-1, keepdim=True) * (non_wt20.sum(dim=-1, keepdim=True) > 0.5).float()
        moments = torch.cat([mean_z, std_z, min_z], dim=-1) * v3d_b.unsqueeze(-1)
        return z, moments

    def forward(
        self,
        exp_feats: Dict[str, torch.Tensor],
        exp_llrs: Dict[str, torch.Tensor],
        non_wt20: torch.Tensor,
        graph: Dict[str, torch.Tensor],
        tdi_ids: torch.Tensor,
        sst_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        v3d_b = graph["valid_3d"].float()
        v3d_f = v3d_b.unsqueeze(-1)

        def _prep_one(name: str, short: str):
            xh = ((exp_feats[name].float() - getattr(self, f"mu_{name}")) / getattr(self, f"sd_{name}")) * v3d_f
            lz, lmom = self._encode_llr_and_moments(
                exp_llrs[short], getattr(self, f"llrmu_{name}"), getattr(self, f"llrsd_{name}"), non_wt20, v3d_b
            )
            return torch.cat([xh, lz, lmom], dim=-1), lz

        in1, lz1 = _prep_one("prosst_l11", "prosst")
        in2, lz2 = _prep_one("saprot650_l31", "saprot650")
        in3, lz3 = _prep_one("saprot13b_l61", "saprot13b")

        p1 = self.proj_prosst_l11(in1)
        p2 = self.proj_saprot650_l31(in2)
        p3 = self.proj_saprot13b_l61(in3)

        f_bio = graph["f_bio"]
        cat_p = torch.cat([p1, p2, p3], dim=-1)
        w = torch.softmax(self.gate_net(torch.cat([cat_p, f_bio], dim=-1)) / self.temp, dim=-1)
        s_ada = w[..., 0:1] * p1 + w[..., 1:2] * p2 + w[..., 2:3] * p3
        s_full = self.norm_full(self.cat_mix(cat_p) + s_ada) * v3d_f

        lz_stack = torch.stack([lz1, lz2, lz3], dim=-1)
        r_3d = (0.15 * lz1 + 0.40 * lz2 + 0.45 * lz3) * non_wt20 * v3d_f

        e_t = self.emb_tdi(tdi_ids.clamp(0, 20))
        sst_safe = torch.where(sst_ids >= 0, sst_ids + 1, torch.zeros_like(sst_ids)).clamp(0, 2048)
        e_s = self.sst_drop(self.emb_sst(sst_safe))
        nv_cnt = graph["nbr_valid"].float().sum(dim=2, keepdim=True).clamp(min=1.0)
        edge_mean = (graph["edge_feat"] * graph["nbr_valid"].float().unsqueeze(-1)).sum(dim=2) / nv_cnt
        s_pure = self.pure_net(torch.cat([e_t, e_s, edge_mean, f_bio, graph["u_dot_c"]], dim=-1)) * v3d_f

        return s_full, s_pure, r_3d, lz_stack, w


class GeoCalibHead(nn.Module):
    """Zero-initialized structure-conditioned calibrated substitution readout head."""

    def __init__(self, d_vesm: int, d_s: int = 384, d_u: int = 256, dropout: float = 0.25):
        super().__init__()
        self.ln_hid = nn.LayerNorm(d_vesm)
        self.wt_emb = nn.Embedding(21, 32)

        in_main = d_vesm + d_s + 18
        self.trunk = nn.Sequential(
            nn.Linear(in_main, d_u),
            nn.LayerNorm(d_u),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_u, d_u),
            nn.LayerNorm(d_u),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.shift_net = nn.Sequential(
            nn.Linear(d_s + 18, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        self.evo_scale = nn.Linear(d_u, 1)
        self.z_seq_scale = nn.Linear(d_u, 1)
        self.gate_3d = nn.Linear(d_u, 3)
        self.gate_3dz = nn.Linear(d_u, 3)
        self.delta_20 = nn.Linear(d_u + 32, 20)
        self.shift_head = nn.Linear(64, 1)
        self.shift_skip = nn.Linear(18, 1)

        for layer in (
            self.evo_scale,
            self.z_seq_scale,
            self.gate_3d,
            self.gate_3dz,
            self.delta_20,
            self.shift_head,
            self.shift_skip,
        ):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    @staticmethod
    def _site_moments(mat: torch.Tensor, non_wt20: torch.Tensor) -> torch.Tensor:
        cnt = non_wt20.sum(dim=-1, keepdim=True).clamp(min=1.0)
        m_v = (mat * non_wt20).sum(dim=-1, keepdim=True) / cnt
        s_v = torch.sqrt((((mat - m_v) * non_wt20).pow(2).sum(dim=-1, keepdim=True)) / cnt + 1e-5)
        has_n = (non_wt20.sum(dim=-1, keepdim=True) > 0.5).float()
        mn_v = mat.masked_fill(non_wt20 < 0.5, 1e4).amin(dim=-1, keepdim=True) * has_n
        mx_v = mat.masked_fill(non_wt20 < 0.5, -1e4).amax(dim=-1, keepdim=True) * has_n
        return torch.cat([m_v, s_v, mn_v, mx_v], dim=-1)

    def forward(
        self,
        y_seq: torch.Tensor,
        hid_top: torch.Tensor,
        s_full: torch.Tensor,
        r_3d: torch.Tensor,
        lz_stack: torch.Tensor,
        non_wt20: torch.Tensor,
        wt_idx21: torch.Tensor,
        aa_valid: torch.Tensor,
        graph: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        B, M, _ = y_seq.shape
        q = graph["q"]
        b = graph["b"]
        v3d = graph["valid_3d"]

        ms_seq = self._site_moments(y_seq, non_wt20)
        ms_seq_scaled = torch.cat([
            ms_seq[..., 0:1] / 10.0,
            ms_seq[..., 1:2] / 5.0,
            ms_seq[..., 2:3] / 15.0,
            ms_seq[..., 3:4] / 10.0,
        ], dim=-1)
        ms_3d = self._site_moments(r_3d, non_wt20)
        m_i = torch.cat([ms_seq_scaled, ms_3d, q.unsqueeze(-1), b.unsqueeze(-1)], dim=-1)

        res_f = aa_valid.float()
        n_res = res_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        mask20 = non_wt20 * res_f.unsqueeze(-1)
        n_nw = mask20.sum(dim=(1, 2), keepdim=False).unsqueeze(-1).clamp(min=1.0)

        mu_seq_p = (y_seq * mask20).sum(dim=(1, 2)).unsqueeze(-1) / n_nw
        sd_seq_p = torch.sqrt((((y_seq - mu_seq_p.unsqueeze(-1)) * mask20).pow(2).sum(dim=(1, 2)).unsqueeze(-1)) / n_nw + 1e-4)

        mask20_3d = mask20 * v3d.float().unsqueeze(-1)
        n_nw3 = mask20_3d.sum(dim=(1, 2)).unsqueeze(-1).clamp(min=1.0)
        has_3d_p = (mask20_3d.sum(dim=(1, 2)).unsqueeze(-1) > 0.5).float()
        mu_3d_p = ((r_3d * mask20_3d).sum(dim=(1, 2)).unsqueeze(-1) / n_nw3) * has_3d_p
        sd_3d_p = torch.sqrt((((r_3d - mu_3d_p.unsqueeze(-1)) * mask20_3d).pow(2).sum(dim=(1, 2)).unsqueeze(-1)) / n_nw3 + 1e-4) * has_3d_p

        z_seq_p = ((y_seq - mu_seq_p.unsqueeze(-1)) / sd_seq_p.unsqueeze(-1).clamp(min=0.5)) * non_wt20
        mask20_3d_e = mask20_3d.unsqueeze(-1)
        n_nw3_e = n_nw3.view(B, 1, 1, 1)
        has_3d_e = has_3d_p.view(B, 1, 1, 1)
        mu_3de = ((lz_stack * mask20_3d_e).sum(dim=(1, 2), keepdim=True) / n_nw3_e) * has_3d_e
        sd_3de = torch.sqrt(
            (((lz_stack - mu_3de) * mask20_3d_e).pow(2).sum(dim=(1, 2), keepdim=True)) / n_nw3_e + 1e-4
        ).clamp(min=0.25)
        z_3d_stack = ((lz_stack - mu_3de) / sd_3de) * (non_wt20 * v3d.float().unsqueeze(-1)).unsqueeze(-1)

        mean_c_p = (q * res_f).sum(dim=1, keepdim=True) / n_res
        mean_b_p = (b * res_f).sum(dim=1, keepdim=True) / n_res
        frac_fold = ((q > 0.5).float() * res_f).sum(dim=1, keepdim=True) / n_res
        log_l = torch.log(n_res / 300.0)

        g_p = torch.cat([
            mu_seq_p / 10.0,
            sd_seq_p / 5.0,
            mu_3d_p,
            sd_3d_p,
            mean_c_p,
            mean_b_p,
            frac_fold,
            log_l,
        ], dim=-1)
        ctx_18 = torch.cat([m_i, g_p.unsqueeze(1).expand(B, M, 8)], dim=-1)

        hn = self.ln_hid(hid_top.float())
        u_i = self.trunk(torch.cat([hn, s_full, ctx_18], dim=-1))
        u_sh = self.shift_net(torch.cat([s_full, ctx_18], dim=-1))

        delta_evo = 0.6 * torch.tanh(self.evo_scale(u_i))
        alpha_z = 3.5 * torch.tanh(self.z_seq_scale(u_i))
        v3d_mod = ((0.5 + 0.5 * q) * v3d.float()).unsqueeze(-1)
        g_3d = v3d_mod * (4.0 * torch.tanh(self.gate_3d(u_i)))
        g_3dz = v3d_mod * (3.5 * torch.tanh(self.gate_3dz(u_i)))
        contrib_3d = (lz_stack * g_3d.unsqueeze(2) + z_3d_stack * g_3dz.unsqueeze(2)).sum(dim=-1)

        raw_d = self.delta_20(torch.cat([u_i, self.wt_emb(wt_idx21)], dim=-1))
        safe_wi = wt_idx21.clamp(0, 19).unsqueeze(-1)
        wt_d = torch.where(aa_valid.unsqueeze(-1), raw_d.gather(-1, safe_wi), torch.zeros_like(raw_d[..., :1]))
        delta_aa = (raw_d - wt_d) * non_wt20

        eta_i = self.shift_head(u_sh) + self.shift_skip(ctx_18)
        y_hat = (1.0 + delta_evo) * y_seq + alpha_z * z_seq_p + contrib_3d + delta_aa + eta_i * non_wt20
        return y_hat * non_wt20


class CrossDimProjector(nn.Module):
    """Training-only Ridge-initialized linear + zero-init residual projector between student and 3B teacher."""

    def __init__(self, d_in: int, d_out: int, w0_T: torch.Tensor):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out, bias=True)
        with torch.no_grad():
            self.lin.weight.copy_(w0_T)
            self.lin.bias.zero_()
        self.res = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, 1024),
            nn.GELU(),
            nn.Linear(1024, d_out),
        )
        with torch.no_grad():
            self.res[3].weight.zero_()
            self.res[3].bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x) + self.res(x)


class ThreeDVESM(nn.Module):
    """3D-VESM wrapping a VESM/ESM-2 backbone with MultiExpert3DBridge, GeoCrossAdapters, and GeoCalibHead."""

    def __init__(
        self,
        base_esm: EsmForMaskedLM,
        scale: str,
        expert_stats: Dict[str, Dict[str, torch.Tensor]],
        aa_tok_ids: torch.Tensor,
        d_s: int = 384,
        k_knn: int = 16,
        use_grad_ckpt: bool = False,
    ):
        super().__init__()
        cfg = SCALE_CONFIGS[scale]
        self.scale = scale
        self.esm_model = base_esm
        self.n_layers = int(cfg["n_layers"])
        self.hidden_size = int(cfg["hidden_size"])
        self.fuse_layers = list(cfg["fuse_layers"])
        self.fuse_set = set(self.fuse_layers)
        self.k_knn = k_knn
        self.use_grad_ckpt = use_grad_ckpt
        self.register_buffer("aa_tok_ids", aa_tok_ids.long().clone())

        self.bridge = MultiExpert3DBridge(expert_stats, d_s=d_s)
        self.adapters = nn.ModuleDict(
            {
                str(ell): GeoCrossAdapter(
                    d_vesm=self.hidden_size,
                    d_s=d_s,
                    d_attn=int(cfg["d_attn"]),
                    n_heads=8,
                )
                for ell in self.fuse_layers
            }
        )
        self.calib_head = GeoCalibHead(self.hidden_size, d_s=d_s)
        self.aux_denoise_head = nn.Sequential(nn.LayerNorm(self.hidden_size), nn.Linear(self.hidden_size, 20))
        self._decoder_untied = False
        self.anchor_refs: Dict[str, torch.Tensor] = {}

    def freeze_backbone_only_adapters(self) -> None:
        for p in self.esm_model.parameters():
            p.requires_grad_(False)
        for mod in (self.bridge, self.adapters, self.calib_head, self.aux_denoise_head):
            for p in mod.parameters():
                p.requires_grad_(True)

    def freeze_for_training(self, unfreeze_from_1based: Optional[int] = None) -> None:
        u_from = int(SCALE_CONFIGS[self.scale]["unfreeze_from"] if unfreeze_from_1based is None else unfreeze_from_1based)
        for p in self.esm_model.parameters():
            p.requires_grad_(False)
        for li in range(u_from - 1, self.n_layers):
            for p in self.esm_model.esm.encoder.layer[li].parameters():
                p.requires_grad_(True)
        if self.esm_model.esm.encoder.emb_layer_norm_after is not None:
            for p in self.esm_model.esm.encoder.emb_layer_norm_after.parameters():
                p.requires_grad_(True)
        if not self._decoder_untied:
            self.esm_model.lm_head.decoder.weight = nn.Parameter(self.esm_model.lm_head.decoder.weight.detach().clone())
            self._decoder_untied = True
        for name, p in self.esm_model.lm_head.named_parameters():
            p.requires_grad_("decoder.weight" not in name)
        for mod in (self.bridge, self.adapters, self.calib_head, self.aux_denoise_head):
            for p in mod.parameters():
                p.requires_grad_(True)

    def capture_backbone_anchor(self) -> None:
        self.anchor_refs = {
            name: param.detach().clone()
            for name, param in self.esm_model.named_parameters()
            if param.requires_grad
        }

    def compute_anchor_loss(self) -> torch.Tensor:
        if not self.anchor_refs:
            return torch.zeros((), device=self.aa_tok_ids.device, dtype=torch.float32)
        terms = [
            (param.float() - self.anchor_refs[name].float()).pow(2).mean()
            for name, param in self.esm_model.named_parameters()
            if name in self.anchor_refs and param.requires_grad
        ]
        if not terms:
            return torch.zeros((), device=self.aa_tok_ids.device, dtype=torch.float32)
        return torch.stack(terms).mean()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        geom: Dict[str, torch.Tensor],
        exp_feats: Dict[str, torch.Tensor],
        exp_llrs: Dict[str, torch.Tensor],
        clean_ids_for_wt: Optional[torch.Tensor] = None,
        use_pure_self: Optional[torch.Tensor] = None,
        drop_3d_mask: Optional[torch.Tensor] = None,
        return_layer_idx: Optional[int] = None,
        return_aux_denoise: bool = False,
        return_attn: bool = False,
    ) -> dict:
        ref_ids = input_ids if clean_ids_for_wt is None else clean_ids_for_wt
        M = ref_ids.shape[1] - 2
        res_ids = ref_ids[:, 1 : 1 + M]
        aa_valid = (res_ids >= 4) & (res_ids < 24)
        wt_idx20 = (res_ids - 4).clamp(0, 19)
        wt_idx21 = torch.where(aa_valid, wt_idx20, torch.full_like(wt_idx20, 20))
        non_wt20 = (1.0 - F.one_hot(wt_idx20, num_classes=20).float()) * aa_valid.float().unsqueeze(-1)

        graph = build_3d_knn_graph(geom, k=self.k_knn, drop_3d_mask=drop_3d_mask)
        s_full, s_pure, r_3d, lz_stack, soup_w = self.bridge(
            exp_feats, exp_llrs, non_wt20, graph, geom["tdi_ids"], geom["sst_ids"]
        )

        hid = self.esm_model.esm.embeddings(input_ids=input_ids, attention_mask=attention_mask)
        ext_mask = self.esm_model.esm.get_extended_attention_mask(attention_mask, input_ids.shape)
        saved_h = None
        attn_maps: Dict[int, torch.Tensor] = {}

        def _ckpt_layer(lm, x, m):
            return lm(x, m)[0]

        def _ckpt_adapter(adapter_mod, x, sf, sp):
            return adapter_mod(x, sf, sp, graph, use_pure_self=use_pure_self, return_attn=False)[0]

        for li, layer_mod in enumerate(self.esm_model.esm.encoder.layer):
            layer_1b = li + 1
            if self.use_grad_ckpt and self.training and any(p.requires_grad for p in layer_mod.parameters()):
                hid = ckpt_utils.checkpoint(_ckpt_layer, layer_mod, hid, ext_mask, use_reentrant=False)
            else:
                hid = layer_mod(hid, ext_mask)[0]

            if layer_1b in self.fuse_set:
                adp = self.adapters[str(layer_1b)]
                h_res = hid[:, 1 : 1 + M, :]
                if self.use_grad_ckpt and self.training:
                    h_res_new = ckpt_utils.checkpoint(_ckpt_adapter, adp, h_res, s_full, s_pure, use_reentrant=False)
                    probs = None
                else:
                    h_res_new, probs = adp(
                        h_res, s_full, s_pure, graph, use_pure_self=use_pure_self, return_attn=return_attn
                    )
                hid = torch.cat([hid[:, :1, :], h_res_new, hid[:, 1 + M :, :]], dim=1)
                if probs is not None:
                    attn_maps[layer_1b] = probs

            if return_layer_idx is not None and layer_1b == return_layer_idx:
                saved_h = hid[:, 1 : 1 + M, :]

        if self.esm_model.esm.encoder.emb_layer_norm_after is not None:
            hid = self.esm_model.esm.encoder.emb_layer_norm_after(hid)

        logits = self.esm_model.lm_head(hid)
        lp20 = torch.log_softmax(logits.float(), dim=-1)[:, 1 : 1 + M, self.aa_tok_ids]
        wt_lp = torch.where(aa_valid.unsqueeze(-1), lp20.gather(-1, wt_idx20.unsqueeze(-1)), torch.zeros_like(lp20[..., :1]))
        y_seq = (lp20 - wt_lp) * non_wt20

        hid_top = hid[:, 1 : 1 + M, :]
        llrs20 = self.calib_head(y_seq, hid_top, s_full, r_3d, lz_stack, non_wt20, wt_idx21, aa_valid, graph)
        aux_aa_logits = self.aux_denoise_head(hid.float()) if return_aux_denoise else None

        return {
            "llrs20": llrs20,
            "y_seq": y_seq,
            "r_3d": r_3d,
            "non_wt20": non_wt20,
            "aa_valid": aa_valid,
            "h_layer": saved_h,
            "soup_w": soup_w,
            "graph": graph,
            "aux_aa_logits": aux_aa_logits,
            "attn_maps": attn_maps,
        }

    def save_trainable_state(self, path: Path, extra_meta: Optional[dict] = None) -> None:
        vesm_delta = {}
        u_from = int(SCALE_CONFIGS[self.scale]["unfreeze_from"])
        for name, param in self.esm_model.named_parameters():
            if (
                param.requires_grad
                or ("lm_head." in name)
                or any(f"encoder.layer.{i}." in name for i in range(u_from - 1, self.n_layers))
            ):
                vesm_delta[name] = param.detach().cpu().to(torch.bfloat16)
        payload = {
            "scale": self.scale,
            "vesm_delta": vesm_delta,
            "bridge": {k: v.cpu() for k, v in self.bridge.state_dict().items()},
            "adapters": {k: v.cpu() for k, v in self.adapters.state_dict().items()},
            "calib_head": {k: v.cpu() for k, v in self.calib_head.state_dict().items()},
            "aux_denoise_head": {k: v.cpu() for k, v in self.aux_denoise_head.state_dict().items()},
            "extra_meta": extra_meta or {},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(path)


def build_3d_vesm_model(
    scale: str,
    expert_stats: Dict[str, Dict[str, torch.Tensor]],
    vesm_ckpt: Optional[Path] = None,
    ckpt_path: Optional[Path] = None,
    device: str | torch.device = "cuda",
    use_grad_ckpt: bool = False,
    local_files_only: bool = True,
) -> Tuple[ThreeDVESM, AutoTokenizer]:
    """Instantiate 3D-VESM from an ESM-2 backbone, optional base VESM weights, and 3D-VESM checkpoint."""
    cfg = SCALE_CONFIGS[scale]
    tok = AutoTokenizer.from_pretrained(cfg["hf_id"], local_files_only=local_files_only)
    vocab = tok.get_vocab()
    aa_tok_ids = torch.tensor([vocab[aa] for aa in AA20], dtype=torch.long)

    esm = EsmForMaskedLM.from_pretrained(
        cfg["hf_id"],
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=local_files_only,
    )
    if vesm_ckpt is not None:
        sd = torch.load(vesm_ckpt, map_location="cpu", weights_only=False)
        esm.load_state_dict(sd, strict=False)
        del sd
    esm = keep_rotary_fp32(esm).to(device)

    model = ThreeDVESM(
        esm,
        scale=scale,
        expert_stats=expert_stats,
        aa_tok_ids=aa_tok_ids,
        use_grad_ckpt=use_grad_ckpt,
    ).to(device)
    if ckpt_path is not None:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.esm_model.load_state_dict(ck["vesm_delta"], strict=False)
        model.bridge.load_state_dict(ck["bridge"], strict=True)
        model.adapters.load_state_dict(ck["adapters"], strict=True)
        model.calib_head.load_state_dict(ck["calib_head"], strict=True)
        if "aux_denoise_head" in ck:
            model.aux_denoise_head.load_state_dict(ck["aux_denoise_head"], strict=True)
    return model, tok


def make_benchmark_scorer(
    model: ThreeDVESM,
    tok,
    bench_geom: dict,
    bench_hid_stores: Dict[str, object],
    bench_llr_stores: Dict[str, LLRDictStore],
    batch_size: int = 8,
    device: str = "cuda",
):
    """Wrap 3D-VESM with precomputed geometry and expert stores for benchmark evaluation."""
    llr_window_cache: Dict[str, np.ndarray] = {}

    @torch.no_grad()
    def _ensure_windows(wseqs_needed: Sequence[str]) -> None:
        todo = sorted({w for w in wseqs_needed if w not in llr_window_cache}, key=len)
        if not todo:
            return
        model.eval()
        idx = 0
        t0 = time.time()
        while idx < len(todo):
            max_l = len(todo[min(idx + batch_size - 1, len(todo) - 1)])
            bs = max(2, batch_size // 2) if (max_l > 650 and batch_size >= 4) else batch_size
            sub = todo[idx : idx + bs]
            M = max(len(w) for w in sub)
            inp = tok(sub, padding="longest", return_tensors="pt").to(device)
            geom = collate_geom_batch(sub, bench_geom, M, device=device)
            exps = {name: st.get_batch_gpu(sub, M, device=device, dtype=torch.float32) for name, st in bench_hid_stores.items()}
            ellrs = {short: lst.get_batch_gpu(sub, M, device=device) for short, lst in bench_llr_stores.items()}
            out = model(inp["input_ids"], inp["attention_mask"], geom, exps, ellrs)
            llrs20 = out["llrs20"]
            for bi, w in enumerate(sub):
                L = len(w)
                llr_window_cache[w] = llrs20[bi, :L, :].cpu().numpy().astype(np.float16)
            idx += len(sub)
        if len(todo) > 100:
            print(f"    Scored {len(todo)} windows in {time.time() - t0:.1f}s", flush=True)

    def scorer(seq_dct: Dict[str, str], var_df: pd.DataFrame, ds_name: str) -> np.ndarray:
        scores = np.zeros(len(var_df), dtype=np.float32)
        tasks = []
        needed_w = []
        for prot, grp in var_df.groupby("protein", sort=False):
            seq = seq_dct[prot]
            row_idxs = grp.index.to_numpy()
            muts = grp["mutation"].astype(str).tolist()
            if len(seq) <= 1022:
                tasks.append((seq, 0, row_idxs, muts))
                needed_w.append(seq)
            else:
                pos_arr = [parse_mutation_first_pos(m) for m in muts]
                pos_to_span = {p: (s, min(e, len(seq))) for p in set(pos_arr) for s, e in [get_interval(p, len(seq), 1022)]}
                by_span: Dict[Tuple[int, int], List[int]] = {}
                for li, p in enumerate(pos_arr):
                    by_span.setdefault(pos_to_span[p], []).append(li)
                for (ws, we), loc_list in by_span.items():
                    wseq = seq[ws:we]
                    tasks.append((wseq, ws, row_idxs[loc_list], [muts[k] for k in loc_list]))
                    needed_w.append(wseq)

        _ensure_windows(needed_w)
        for wseq, ws, r_idxs, muts in tasks:
            llr20 = llr_window_cache[wseq]
            for ri, ms in zip(r_idxs, muts):
                scores[ri] = score_mutation_from_window_llr20(llr20, ms, ws)
        return scores

    return scorer
