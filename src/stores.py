"""Streaming int8+fp16 quantized embedding stores and [L, 20] LLR dictionary wrappers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch


class SeqQuantStore:
    """In-RAM sequential int8 + fp16-scale binary store (zero memory-mapping overhead)."""

    def __init__(self, cache_dir: Path, prefix: str):
        meta = json.loads((cache_dir / f"{prefix}_meta.json").read_text())
        self.n_tot_tok = int(meta["n_tot_tok"])
        self.d_emb = int(meta["d_emb"])
        self.offsets: Dict[str, Tuple[int, int]] = {
            k: (int(v[0]), int(v[1])) for k, v in meta["offsets"].items()
        }
        q8_np = np.fromfile(cache_dir / f"{prefix}_q8.bin", dtype=np.int8).reshape(self.n_tot_tok, self.d_emb)
        sc_np = np.fromfile(cache_dir / f"{prefix}_scale.bin", dtype=np.float16).reshape(self.n_tot_tok)
        self.q8 = torch.from_numpy(q8_np)
        self.sc = torch.from_numpy(sc_np)

    def get_batch_gpu(
        self,
        keys: Sequence[str],
        max_res_len: int,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        B = len(keys)
        out = torch.zeros((B, max_res_len, self.d_emb), device=device, dtype=dtype)
        for bi, k in enumerate(keys):
            s0, s1 = self.offsets[k]
            L = min(max_res_len, s1 - s0)
            if L <= 0:
                continue
            q = self.q8[s0 : s0 + L].to(device=device, dtype=torch.float32)
            s = self.sc[s0 : s0 + L].to(device=device, dtype=torch.float32).unsqueeze(-1)
            out[bi, :L, :] = (q * s).to(dtype)
        return out


class DiskSeqQuantStore:
    """Streaming os.preadv int8 + fp16-scale binary store (~10 MB RAM per expert)."""

    def __init__(self, cache_dir: Path, prefix: str):
        meta = json.loads((cache_dir / f"{prefix}_meta.json").read_text())
        self.n_tot_tok = int(meta["n_tot_tok"])
        self.d_emb = int(meta["d_emb"])
        self.offsets: Dict[str, Tuple[int, int]] = {
            k: (int(v[0]), int(v[1])) for k, v in meta["offsets"].items()
        }
        self.fd_q8 = os.open(str(cache_dir / f"{prefix}_q8.bin"), os.O_RDONLY)
        sc_np = np.fromfile(cache_dir / f"{prefix}_scale.bin", dtype=np.float16).reshape(self.n_tot_tok)
        self.sc = torch.from_numpy(sc_np)

    def close(self) -> None:
        fd = getattr(self, "fd_q8", -1)
        if fd is not None and fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
            self.fd_q8 = -1

    def __del__(self) -> None:
        self.close()

    def get_batch_gpu(
        self,
        keys: Sequence[str],
        max_res_len: int,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        B = len(keys)
        out = torch.zeros((B, max_res_len, self.d_emb), device=device, dtype=dtype)
        for bi, k in enumerate(keys):
            s0, s1 = self.offsets[k]
            L = min(max_res_len, s1 - s0)
            if L <= 0:
                continue
            n_bytes = L * self.d_emb
            buf = bytearray(n_bytes)
            mv = memoryview(buf)
            pos = 0
            off = s0 * self.d_emb
            while pos < n_bytes:
                n = os.preadv(self.fd_q8, [mv[pos:]], off + pos)
                if n <= 0:
                    raise EOFError(f"Short read at key={k}")
                pos += n
            q = torch.frombuffer(buf, dtype=torch.int8).view(L, self.d_emb).to(device=device, dtype=torch.float32)
            s = self.sc[s0 : s0 + L].to(device=device, dtype=torch.float32).unsqueeze(-1)
            out[bi, :L, :] = (q * s).to(dtype)
        return out


class MultiDiskHiddenStore:
    """Routes streaming os.preadv reads across an ordered list of DiskSeqQuantStore shards."""

    def __init__(self, stores: List[Tuple[DiskSeqQuantStore, Dict[str, str] | None]]):
        self.stores = stores
        self.d_emb = stores[0][0].d_emb

    def close(self) -> None:
        for st, _ in self.stores:
            st.close()

    def _locate(self, k: str) -> Tuple[DiskSeqQuantStore, str]:
        for st, key_map in self.stores:
            sk = key_map.get(k) if key_map is not None else k
            if sk is not None and sk in st.offsets:
                return st, sk
        raise KeyError(f"Window missing from MultiDiskHiddenStore (len={len(k)}, prefix={k[:16]})")

    def get_batch_gpu(
        self,
        keys: Sequence[str],
        max_res_len: int,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        B = len(keys)
        out = torch.zeros((B, max_res_len, self.d_emb), device=device, dtype=dtype)
        for bi, k in enumerate(keys):
            st, sk = self._locate(k)
            s0, s1 = st.offsets[sk]
            L = min(max_res_len, s1 - s0)
            if L <= 0:
                continue
            n_bytes = L * self.d_emb
            buf = bytearray(n_bytes)
            mv = memoryview(buf)
            pos = 0
            off = s0 * self.d_emb
            while pos < n_bytes:
                n = os.preadv(st.fd_q8, [mv[pos:]], off + pos)
                if n <= 0:
                    raise EOFError(f"Short read at key={sk}")
                pos += n
            q = torch.frombuffer(buf, dtype=torch.int8).view(L, self.d_emb).to(device=device, dtype=torch.float32)
            s = st.sc[s0 : s0 + L].to(device=device, dtype=torch.float32).unsqueeze(-1)
            out[bi, :L, :] = (q * s).to(dtype)
        return out


class LLRDictStore:
    """CPU fp16 dictionary lookup for dense [L, 20] structural expert substitution LLRs."""

    def __init__(self, llr_dict: Dict[str, np.ndarray]):
        self.d = llr_dict

    def get_batch_gpu(
        self,
        keys: Sequence[str],
        max_res_len: int,
        device: str | torch.device = "cuda",
    ) -> torch.Tensor:
        B = len(keys)
        out = torch.zeros((B, max_res_len, 20), device=device, dtype=torch.float32)
        for bi, k in enumerate(keys):
            arr = self.d[k]
            L = min(max_res_len, arr.shape[0])
            out[bi, :L, :] = torch.from_numpy(arr[:L].astype(np.float32)).to(device)
        return out


def append_quantized_seq(fq, fs, offsets: dict, cur: int, key: str, tensor_ld: torch.Tensor) -> int:
    """Quantize a [L, D] tensor to per-residue int8 + fp16 scale and append sequentially."""
    hf = tensor_ld.float()
    L = int(hf.shape[0])
    sc = (hf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6)
    q8 = torch.round(hf / sc).clamp(-127, 127).to(torch.int8).cpu().numpy()
    sc16 = sc.squeeze(-1).to(torch.float16).cpu().numpy()
    fq.write(q8.tobytes())
    fs.write(sc16.tobytes())
    offsets[key] = (cur, cur + L)
    return cur + L
