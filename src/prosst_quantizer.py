"""Pure-PyTorch GPU implementation of the ProSST-2048 GVP structure quantizer (no PyG dependencies)."""

from __future__ import annotations

import functools
import math
import warnings
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _tuple_sum(*args):
    return tuple(map(sum, zip(*args)))


def _tuple_cat(*args, dim: int = -1):
    dim %= len(args[0][0].shape)
    s_args, v_args = list(zip(*args))
    return torch.cat(s_args, dim=dim), torch.cat(v_args, dim=dim)


def _norm_no_nan(
    x: torch.Tensor,
    axis: int = -1,
    keepdims: bool = False,
    eps: float = 1e-8,
    sqrt: bool = True,
):
    out = torch.clamp(torch.sum(torch.square(x), dim=axis, keepdim=keepdims), min=eps)
    return torch.sqrt(out) if sqrt else out


def _split(x: torch.Tensor, nv: int):
    v = torch.reshape(x[..., -3 * nv :], x.shape[:-1] + (nv, 3))
    s = x[..., : -3 * nv]
    return s, v


def _merge(s: torch.Tensor, v: torch.Tensor):
    v = torch.reshape(v, v.shape[:-2] + (3 * v.shape[-2],))
    return torch.cat([s, v], -1)


class GVP(nn.Module):
    def __init__(self, in_dims, out_dims, h_dim=None, activations=(F.relu, torch.sigmoid), vector_gate=False):
        super().__init__()
        self.si, self.vi = in_dims
        self.so, self.vo = out_dims
        self.vector_gate = vector_gate
        if self.vi:
            self.h_dim = h_dim or max(self.vi, self.vo)
            self.wh = nn.Linear(self.vi, self.h_dim, bias=False)
            self.ws = nn.Linear(self.h_dim + self.si, self.so)
            if self.vo:
                self.wv = nn.Linear(self.h_dim, self.vo, bias=False)
                if self.vector_gate:
                    self.wsv = nn.Linear(self.so, self.vo)
        else:
            self.ws = nn.Linear(self.si, self.so)
        self.scalar_act, self.vector_act = activations
        self.dummy_param = nn.Parameter(torch.empty(0))

    def forward(self, x):
        if self.vi:
            s, v = x
            v = torch.transpose(v, -1, -2)
            vh = self.wh(v)
            vn = _norm_no_nan(vh, axis=-2)
            s = self.ws(torch.cat([s, vn], -1))
            if self.vo:
                v = self.wv(vh)
                v = torch.transpose(v, -1, -2)
                if self.vector_gate:
                    gate = self.wsv(self.vector_act(s) if self.vector_act else s)
                    v = v * torch.sigmoid(gate).unsqueeze(-1)
                elif self.vector_act:
                    v = v * self.vector_act(_norm_no_nan(v, axis=-1, keepdims=True))
        else:
            s = self.ws(x)
            if self.vo:
                v = torch.zeros(s.shape[0], self.vo, 3, device=self.dummy_param.device)
        if self.scalar_act:
            s = self.scalar_act(s)
        return (s, v) if self.vo else s


class _VDropout(nn.Module):
    def __init__(self, drop_rate: float):
        super().__init__()
        self.drop_rate = drop_rate
        self.dummy_param = nn.Parameter(torch.empty(0))

    def forward(self, x):
        if not self.training:
            return x
        mask = torch.bernoulli((1 - self.drop_rate) * torch.ones(x.shape[:-1], device=x.device)).unsqueeze(-1)
        return mask * x / (1 - self.drop_rate)


class Dropout(nn.Module):
    def __init__(self, drop_rate: float):
        super().__init__()
        self.sdropout = nn.Dropout(drop_rate)
        self.vdropout = _VDropout(drop_rate)

    def forward(self, x):
        if isinstance(x, torch.Tensor):
            return self.sdropout(x)
        s, v = x
        return self.sdropout(s), self.vdropout(v)


class LayerNorm(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.s, self.v = dims
        self.scalar_norm = nn.LayerNorm(self.s)

    def forward(self, x):
        if not self.v:
            return self.scalar_norm(x)
        s, v = x
        vn = _norm_no_nan(v, axis=-1, keepdims=True, sqrt=False)
        vn = torch.sqrt(torch.mean(vn, dim=-2, keepdim=True))
        return self.scalar_norm(s), v / vn


class GVPConv(nn.Module):
    """Pure-PyTorch GVP message passing matching source-to-target mean aggregation."""

    def __init__(self, in_dims, out_dims, edge_dims, n_layers=3, activations=(F.relu, torch.sigmoid), vector_gate=False):
        super().__init__()
        self.si, self.vi = in_dims
        self.so, self.vo = out_dims
        self.se, self.ve = edge_dims
        gvp_cls = functools.partial(GVP, activations=activations, vector_gate=vector_gate)
        modules = []
        if n_layers == 1:
            modules.append(gvp_cls((2 * self.si + self.se, 2 * self.vi + self.ve), (self.so, self.vo), activations=(None, None)))
        else:
            modules.append(gvp_cls((2 * self.si + self.se, 2 * self.vi + self.ve), out_dims))
            for _ in range(n_layers - 2):
                modules.append(gvp_cls(out_dims, out_dims))
            modules.append(gvp_cls(out_dims, out_dims, activations=(None, None)))
        self.message_func = nn.Sequential(*modules)

    def forward(self, x, edge_index: torch.Tensor, edge_attr):
        x_s, x_v = x
        n_nodes = x_s.shape[0]
        src, dst = edge_index[0], edge_index[1]
        msg_in = _tuple_cat((x_s[src], x_v[src]), edge_attr, (x_s[dst], x_v[dst]))
        msg_s, msg_v = self.message_func(msg_in)
        msg = _merge(msg_s, msg_v)
        out = torch.zeros(n_nodes, msg.shape[-1], device=msg.device, dtype=msg.dtype)
        out.index_add_(0, dst, msg)
        deg = torch.zeros(n_nodes, 1, device=msg.device, dtype=msg.dtype)
        deg.index_add_(0, dst, torch.ones(dst.shape[0], 1, device=msg.device, dtype=msg.dtype))
        out = out / deg.clamp(min=1.0)
        return _split(out, self.vo)


class GVPConvLayer(nn.Module):
    def __init__(
        self,
        node_dims,
        edge_dims,
        n_message=3,
        n_feedforward=2,
        drop_rate=0.1,
        activations=(F.relu, torch.sigmoid),
        vector_gate=False,
    ):
        super().__init__()
        self.conv = GVPConv(node_dims, node_dims, edge_dims, n_message, activations=activations, vector_gate=vector_gate)
        gvp_cls = functools.partial(GVP, activations=activations, vector_gate=vector_gate)
        self.norm = nn.ModuleList([LayerNorm(node_dims) for _ in range(2)])
        self.dropout = nn.ModuleList([Dropout(drop_rate) for _ in range(2)])
        ff_func = []
        if n_feedforward == 1:
            ff_func.append(gvp_cls(node_dims, node_dims, activations=(None, None)))
        else:
            hid_dims = (4 * node_dims[0], 2 * node_dims[1])
            ff_func.append(gvp_cls(node_dims, hid_dims))
            for _ in range(n_feedforward - 2):
                ff_func.append(gvp_cls(hid_dims, hid_dims))
            ff_func.append(gvp_cls(hid_dims, node_dims, activations=(None, None)))
        self.ff_func = nn.Sequential(*ff_func)

    def forward(self, x, edge_index, edge_attr):
        dh = self.conv(x, edge_index, edge_attr)
        x = self.norm[0](_tuple_sum(x, self.dropout[0](dh)))
        dh = self.ff_func(x)
        x = self.norm[1](_tuple_sum(x, self.dropout[1](dh)))
        return x


class AutoGraphEncoder(nn.Module):
    def __init__(
        self,
        node_in_dim=(20, 3),
        node_h_dim=(256, 32),
        edge_in_dim=(32, 1),
        edge_h_dim=(64, 2),
        num_layers=6,
        drop_rate=0.1,
    ):
        super().__init__()
        self.W_v = nn.Sequential(LayerNorm(node_in_dim), GVP(node_in_dim, node_h_dim, activations=(None, None)))
        self.W_e = nn.Sequential(LayerNorm(edge_in_dim), GVP(edge_in_dim, edge_h_dim, activations=(None, None)))
        self.layers = nn.ModuleList([GVPConvLayer(node_h_dim, edge_h_dim, drop_rate=drop_rate) for _ in range(num_layers)])
        ns, _ = node_h_dim
        self.W_out = nn.Sequential(LayerNorm(node_h_dim), GVP(node_h_dim, (ns, 0)))
        self.dense = nn.Sequential(
            nn.Linear(ns, 2 * ns),
            nn.ReLU(inplace=True),
            nn.Dropout(p=drop_rate),
            nn.Linear(2 * ns, node_in_dim[0]),
        )

    @torch.no_grad()
    def get_embedding(self, h_V, edge_index, h_E):
        h_V = self.W_v(h_V)
        h_E = self.W_e(h_E)
        for layer in self.layers:
            h_V = layer(h_V, edge_index, h_E)
        return self.W_out(h_V)


def _normalize_t(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return torch.nan_to_num(x / torch.norm(x, dim=dim, keepdim=True), nan=0.0, posinf=0.0, neginf=0.0)


def _rbf_t(d: torch.Tensor, d_min: float = 0.0, d_max: float = 20.0, d_count: int = 16) -> torch.Tensor:
    d_mu = torch.linspace(d_min, d_max, d_count, device=d.device, dtype=d.dtype).view(1, -1)
    d_sigma = (d_max - d_min) / d_count
    return torch.exp(-((d.unsqueeze(-1) - d_mu) / d_sigma) ** 2)


def _pos_emb_t(edge_index: torch.Tensor, num_embeddings: int = 16, device=None) -> torch.Tensor:
    d = (edge_index[0] - edge_index[1]).float()
    freq = torch.exp(
        torch.arange(0, num_embeddings, 2, dtype=torch.float32, device=device)
        * -(math.log(10000.0) / num_embeddings)
    )
    angles = d.unsqueeze(-1) * freq
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)


class ProSSTQuantizer:
    """GPU structure quantizer loading ProSST `AE.pt` and `<vocab_size>.joblib` from `static_dir`."""

    def __init__(
        self,
        static_dir: Path | str,
        device: str | torch.device = "cuda",
        vocab_size: int = 2048,
    ):
        self.static_dir = Path(static_dir)
        self.device = torch.device(device)
        self.encoder = AutoGraphEncoder().to(self.device).eval()
        sd = torch.load(self.static_dir / "AE.pt", map_location="cpu", weights_only=True)
        self.encoder.load_state_dict(sd, strict=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            km = joblib.load(self.static_dir / f"{vocab_size}.joblib")
        self.centers = torch.tensor(km.cluster_centers_, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def quantize_backbone(
        self,
        backbone_coords: np.ndarray,
        max_distance: float = 10.0,
        max_neighbors: int = 40,
        max_batch_nodes: int = 20000,
    ) -> np.ndarray:
        """
        Quantize backbone coordinates [L, 4, 3] for (N, CA, C, O) into int32 ProSST tokens in [0, vocab_size - 1].
        """
        coords = torch.tensor(backbone_coords, dtype=torch.float32, device=self.device)
        L = coords.shape[0]
        valid_mask = torch.isfinite(coords.sum(dim=(1, 2)))
        coords_clean = coords.clone()
        coords_clean[~valid_mask] = 1e6

        ca = coords_clean[:, 1]
        fwd = F.pad(_normalize_t(ca[1:] - ca[:-1]), (0, 0, 0, 1))
        bwd = F.pad(_normalize_t(ca[:-1] - ca[1:]), (0, 0, 1, 0))
        orientations = torch.cat([fwd.unsqueeze(-2), bwd.unsqueeze(-2)], dim=-2)

        n_atom, origin, c_atom = coords_clean[:, 0], coords_clean[:, 1], coords_clean[:, 2]
        c_vec = _normalize_t(c_atom - origin)
        n_vec = _normalize_t(n_atom - origin)
        bisector = _normalize_t(c_vec + n_vec)
        perp = _normalize_t(torch.cross(c_vec, n_vec, dim=-1))
        sidechain = -bisector * math.sqrt(1.0 / 3.0) - perp * math.sqrt(2.0 / 3.0)
        node_v_full = torch.nan_to_num(torch.cat([orientations, sidechain.unsqueeze(-2)], dim=-2), 0.0)
        node_s_full = torch.zeros(L, 20, dtype=torch.float32, device=self.device)

        dist = torch.cdist(ca, ca)
        if (~valid_mask).any():
            dist[~valid_mask, :] = 1e6
            dist[:, ~valid_mask] = 1e6

        k_cand = min(50, L)
        _, topk_idx = torch.topk(dist, k=k_cand, dim=1, largest=False)

        subgraphs_nodes = []
        sub_node_counts = []
        for a in range(L):
            cand = topk_idx[a]
            d_cand = dist[a, cand]
            sel = cand[d_cand < max_distance][:max_neighbors]
            if sel.numel() == 0:
                sel = torch.tensor([a], device=self.device, dtype=torch.long)
            sel, _ = torch.sort(sel)
            subgraphs_nodes.append(sel)
            sub_node_counts.append(int(sel.numel()))

        tokens_out = torch.empty(L, dtype=torch.long, device=self.device)
        start_a = 0
        while start_a < L:
            end_a = start_a
            cur_nodes = 0
            while end_a < L and (cur_nodes + sub_node_counts[end_a] <= max_batch_nodes or end_a == start_a):
                cur_nodes += sub_node_counts[end_a]
                end_a += 1

            ns_list, nv_list, batch_list = [], [], []
            src_list, dst_list, orig_src_list, orig_dst_list = [], [], [], []
            offset = 0
            for local_g, a in enumerate(range(start_a, end_a)):
                sel = subgraphs_nodes[a]
                k = sel.numel()
                ns_list.append(node_s_full[sel])
                nv_list.append(node_v_full[sel])
                batch_list.append(torch.full((k,), local_g, device=self.device, dtype=torch.long))
                sub_d = dist[sel][:, sel]
                u, v = torch.nonzero(
                    (sub_d < max_distance)
                    & (torch.arange(k, device=self.device)[:, None] != torch.arange(k, device=self.device)[None, :]),
                    as_tuple=True,
                )
                if u.numel() > 0:
                    src_list.append(u + offset)
                    dst_list.append(v + offset)
                    orig_src_list.append(sel[u])
                    orig_dst_list.append(sel[v])
                offset += k

            b_ns = torch.nan_to_num(torch.cat(ns_list, dim=0), 0.0)
            b_nv = torch.nan_to_num(torch.cat(nv_list, dim=0), 0.0)
            b_batch = torch.cat(batch_list, dim=0)
            n_graphs = end_a - start_a

            if src_list:
                edge_index = torch.stack([torch.cat(src_list), torch.cat(dst_list)], dim=0)
                orig_e = torch.stack([torch.cat(orig_src_list), torch.cat(orig_dst_list)], dim=0)
                e_vecs = ca[orig_e[0]] - ca[orig_e[1]]
                e_norm = torch.norm(e_vecs, dim=-1)
                edge_s = torch.nan_to_num(
                    torch.cat([_rbf_t(e_norm, d_count=16), _pos_emb_t(orig_e, 16, device=self.device)], dim=-1), 0.0
                )
                edge_v = torch.nan_to_num(_normalize_t(e_vecs).unsqueeze(-2), 0.0)
            else:
                edge_index = torch.zeros((2, 0), dtype=torch.long, device=self.device)
                edge_s = torch.zeros((0, 32), dtype=torch.float32, device=self.device)
                edge_v = torch.zeros((0, 1, 3), dtype=torch.float32, device=self.device)

            node_emb = self.encoder.get_embedding((b_ns, b_nv), edge_index, (edge_s, edge_v))
            g_sum = torch.zeros(n_graphs, node_emb.shape[-1], device=self.device, dtype=node_emb.dtype)
            g_sum.index_add_(0, b_batch, node_emb)
            g_cnt = torch.zeros(n_graphs, 1, device=self.device, dtype=node_emb.dtype)
            g_cnt.index_add_(0, b_batch, torch.ones(b_batch.shape[0], 1, device=self.device, dtype=node_emb.dtype))
            g_emb = F.normalize(g_sum / g_cnt.clamp(min=1.0), p=2, dim=1)
            tokens_out[start_a:end_a] = torch.cdist(g_emb, self.centers).argmin(dim=-1)
            start_a = end_a

        return tokens_out.cpu().numpy().astype(np.int32)
