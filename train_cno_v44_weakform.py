
# train_cno_v44_weakform.py
# -*- coding: utf-8 -*-
"""
Constrained Neural Operator training (v44-weakform) for v42 HDF5 shards.

Key differences vs train_cno_v44.py:
  - The model DOES NOT predict Ns. Support axial forces are *recovered* from predicted wall
    deformation at support locations and (possibly scaled) support compliance:
        Ns_N = (wr(d) - wl(d)) / comp_si_eff     (SI units; no 1e9 factor inside constraints)
  - Replaces the per-support Augmented Lagrangian constraint on g with a global WEAK-FORM
    equilibrium residual (variational / energy-method style), computed by Gauss-Legendre quadrature
    over the depth (unit width).
  - Optionally adds a "support compression" supervision term on Δ(d)=wr(d)-wl(d) at supports to
    emphasize connector deformation accuracy.

HDF5 schema expected (v42 / v44 generator):
  inputs:
    x: (nz,) normalized depth coordinate in [0,1]
    fields_ml: gamma,E,c (profiles) [arbitrary ML units]
    fields_si: K0 (profile)
    loads_ml: q_l,q_r (profiles) [kPa], unit width face load
    support_fields_ml: compliance_profile (profile) [mm/MN]
    supports: depths (m), compliance (m/N), mask, n_supports
    scalars_si: Lmax (m), EI_l (N*m^2), EI_r (N*m^2)
    closures/theta: (s_q, s_comp, s_EI, beam_alpha)
    energies_si: Ub_l,Ub_r,Usup,Utot (optional)
  outputs:
    outputs_ml: wl,wr,Ml,Mr,Vl,Vr (profiles), Ns (vector in MN) [Ns used ONLY for metrics]

Logging terms:
  - loss: total loss used for backprop
  - sup: supervised MSE (in normalized space) on profiles (wl,wr,Ml,Mr,Vl,Vr)
  - cons: weak-form equilibrium residual penalty (dimensionless, normalized by force scale)
  - ene: (optional) energy supervision loss (log-MSE on Ub_l,Ub_r,Usup,Utot)
  - delta_abs(mm): mean absolute support relative-displacement error |(wr-wl)_pred-(wr-wl)_true| at supports (mm), **NO stiffness scaling**
  - g_abs(mm): mean |(wr-wl) - comp_mm_per_MN*Ns_true| computed with TRUE Ns (diagnostic)
              and g_abs_derived(mm): mean |(wr-wl) - comp*Ns_derived| (should be ~0 by construction)

Recommended workflow:
  1) Warmup: --weak_w 0 --sup_delta_w 0 (pure supervised fit)
  2) Enable weak-form: --weak_w 0.05~0.2, optionally --sup_delta_w 1.0

"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import glob
import math
import time
import json
import argparse
import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import h5py
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
# Speed on Ampere (RTX 3090): enable TF32 for matmul/conv (usually stable for training)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass

from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist


# -----------------------------
# Utils: DDP
# -----------------------------
def ddp_is_on() -> bool:
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ and "LOCAL_RANK" in os.environ

def ddp_rank() -> int:
    return int(os.environ.get("RANK", "0"))

def ddp_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))

def ddp_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))

def ddp_init():
    if not ddp_is_on():
        return
    if dist.is_initialized():
        return
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(ddp_local_rank())

def ddp_print(*args, **kwargs):
    if ddp_rank() == 0:
        print(*args, **kwargs)

def seed_all(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def masked_mean(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return (x * mask).sum() / (mask.sum() + eps)

def flat_mask(x, mask):
    # x, mask: 同形状 (B,S) 或 (B,nz)
    m = (mask > 0.5)
    if m.any():
        return x[m].detach()
    return None

def stats_1d(x1d, prefix=""):
    # x1d: 1D tensor on GPU/CPU
    if x1d is None or x1d.numel() == 0:
        return {f"{prefix}n": 0}
    x = x1d.float()
    qs = torch.quantile(x, torch.tensor([0.5, 0.9, 0.99], device=x.device))
    return {
        f"{prefix}n": int(x.numel()),
        f"{prefix}mean": float(x.mean().item()),
        f"{prefix}p50": float(qs[0].item()),
        f"{prefix}p90": float(qs[1].item()),
        f"{prefix}p99": float(qs[2].item()),
        f"{prefix}max": float(x.max().item()),
    }

def rel_l2(pred, true, eps=1e-9):
    # pred,true: (B,nz)
    num = torch.linalg.norm((pred-true).reshape(pred.shape[0], -1), dim=1)
    den = torch.linalg.norm(true.reshape(true.shape[0], -1), dim=1).clamp_min(eps)
    return (num/den)  # (B,)

def sample_at_depths(profile: torch.Tensor, depths_m: torch.Tensor, L_m: torch.Tensor) -> torch.Tensor:
    """Differentiable linear interpolation of (B,nz) profile at arbitrary depths (B,S).

    profile: (B, nz)
    depths_m: (B, S) in meters
    L_m: (B,) in meters
    returns: (B, S)
    """
    B, nz = profile.shape
    z_norm = depths_m / (L_m.view(B, 1).clamp_min(1e-12))
    t = z_norm * (nz - 1)
    i0 = torch.floor(t).long().clamp(0, nz - 1)
    i1 = (i0 + 1).clamp(0, nz - 1)
    a = (t - i0.float()).clamp(0.0, 1.0)
    v0 = torch.gather(profile, 1, i0)
    v1 = torch.gather(profile, 1, i1)
    return v0 * (1.0 - a) + v1 * a

def robust_minmax_from_samples(arr: np.ndarray, qlo=0.001, qhi=0.999) -> Tuple[float, float]:
    lo = np.quantile(arr, qlo)
    hi = np.quantile(arr, qhi)
    if not np.isfinite(lo): lo = np.nanmin(arr)
    if not np.isfinite(hi): hi = np.nanmax(arr)
    if hi - lo < 1e-12:
        hi = lo + 1.0
    return float(lo), float(hi)


# -----------------------------
# Normalizer (per-channel min-max)
# -----------------------------
@dataclass
class MinMaxSpec:
    lo: np.ndarray  # (C,)
    hi: np.ndarray  # (C,)
    eps: float = 1e-12

class ChannelMinMax:
    def __init__(self, spec: MinMaxSpec):
        self.spec = spec

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        lo = torch.tensor(self.spec.lo, device=x.device, dtype=x.dtype).view(1, -1, 1)
        hi = torch.tensor(self.spec.hi, device=x.device, dtype=x.dtype).view(1, -1, 1)
        x01 = (x - lo) / (hi - lo + self.spec.eps)
        return x01 * 2.0 - 1.0

    def decode(self, xn: torch.Tensor) -> torch.Tensor:
        lo = torch.tensor(self.spec.lo, device=xn.device, dtype=xn.dtype).view(1, -1, 1)
        hi = torch.tensor(self.spec.hi, device=xn.device, dtype=xn.dtype).view(1, -1, 1)
        x01 = (xn + 1.0) * 0.5
        return x01 * (hi - lo) + lo

    def to_json(self) -> Dict:
        return dict(lo=self.spec.lo.tolist(), hi=self.spec.hi.tolist(), eps=self.spec.eps)

    @staticmethod
    def from_json(d: Dict) -> "ChannelMinMax":
        spec = MinMaxSpec(lo=np.array(d["lo"], dtype=np.float32), hi=np.array(d["hi"], dtype=np.float32), eps=float(d.get("eps", 1e-12)))
        return ChannelMinMax(spec)


# -----------------------------
# Shard indexing
# -----------------------------
class ShardIndex:
    def __init__(self, shard_paths: List[str]):
        self.shard_paths = shard_paths
        self.starts = []
        self.sizes = []
        acc = 0
        for p in shard_paths:
            with h5py.File(p, "r") as f:
                n = int(f["outputs_ml"]["wl"].shape[0])
            self.starts.append(acc)
            self.sizes.append(n)
            acc += n
        self.total = acc

    def locate(self, g: int) -> Tuple[int, int]:
        # linear search is fine for <= few thousand shards; else binary search
        lo, hi = 0, len(self.starts) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            s = self.starts[mid]
            e = s + self.sizes[mid]
            if s <= g < e:
                return mid, g - s
            if g < s:
                hi = mid - 1
            else:
                lo = mid + 1
        raise IndexError(g)


# -----------------------------
# Dataset (same as v44)
# -----------------------------
class V44H5Dataset(Dataset):
    def __init__(self, shard_paths: List[str], indices: np.ndarray):
        self.index = ShardIndex(shard_paths)
        self.shard_paths = shard_paths
        self.indices = indices.astype(np.int64)
        self._handles = None
        with h5py.File(shard_paths[0], "r") as f0:
            self.nz = int(f0["x"].shape[0])
            self.max_sup = int(f0["supports"]["depths"].shape[1])

    def __len__(self):
        return int(self.indices.shape[0])

    def _get_handles(self):
        if self._handles is None:
            self._handles = [h5py.File(p, "r") for p in self.shard_paths]
        return self._handles

    def __getitem__(self, i):
        g = int(self.indices[i])
        fid, lid = self.index.locate(g)
        f = self._get_handles()[fid]

        x = f["x"][...]  # (nz,)

        gfm = f["fields_ml"]; glm = f["loads_ml"]; gsfm = f["support_fields_ml"]

        gamma = gfm["gamma"][lid]
        E = gfm["E"][lid]
        c = gfm["c"][lid]
        K0 = f["fields_si"]["K0"][lid].astype(np.float32)
        ql0 = glm["q_l"][lid]     # kPa (unit width face load)
        qr0 = glm["q_r"][lid]
        comp_prof0 = gsfm["compliance_profile"][lid]  # mm/MN

        gs = f["supports"]
        depths = gs["depths"][lid]                    # m
        comp_si_nom = gs["compliance"][lid]           # m/N
        mask = gs["mask"][lid]
        n_sup = gs["n_supports"][lid].astype(np.int64)

        gss = f["scalars_si"]
        Lmax = gss["Lmax"][lid].astype(np.float32)
        EI_l_nom = gss["EI_l"][lid].astype(np.float32)
        EI_r_nom = gss["EI_r"][lid].astype(np.float32)

        if "closures" in f and "theta" in f["closures"]:
            theta = f["closures"]["theta"][lid].astype(np.float32)
        else:
            theta = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32)

        if "energies_si" in f:
            ge = f["energies_si"]
            energy = np.array([ge["Ub_l"][lid], ge["Ub_r"][lid], ge["Usup"][lid], ge["Utot"][lid]], dtype=np.float32)
        else:
            energy = np.zeros((4,), dtype=np.float32)

        gom = f["outputs_ml"]
        wl = gom["wl"][lid]  # mm
        wr = gom["wr"][lid]
        Ml = gom["Ml"][lid]  # MN*m
        Mr = gom["Mr"][lid]
        Vl = gom["Vl"][lid]  # MN
        Vr = gom["Vr"][lid]
        Ns = gom["Ns"][lid]  # MN (for metrics only)

        sample = {
            "x": x.astype(np.float32),
            "in_prof": np.stack([gamma, E, c, K0, ql0, qr0, comp_prof0], axis=0).astype(np.float32),  # (7,nz)
            "depths": depths.astype(np.float32),
            "comp_si": comp_si_nom.astype(np.float32),
            "mask_sup": mask.astype(np.float32),
            "n_sup": n_sup,
            "scalars": np.array([Lmax, EI_l_nom, EI_r_nom], dtype=np.float32),
            "out_prof": np.stack([wl, wr, Ml, Mr, Vl, Vr], axis=0).astype(np.float32),  # (6,nz)
            "Ns": Ns.astype(np.float32),
            "theta": theta.astype(np.float32),
            "energy": energy.astype(np.float32),
            "gid": np.int64(g),      # 全局样本索引（推荐）
            "fid": np.int64(fid),    # 第几个 h5 文件
            "lid": np.int64(lid),    # h5 内部第几个 case
        }
        return sample

    def close(self):
        if self._handles is not None:
            for h in self._handles:
                try:
                    h.close()
                except Exception:
                    pass
            self._handles = None

def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    x = torch.tensor(np.stack([b["x"] for b in batch], 0))
    in_prof = torch.tensor(np.stack([b["in_prof"] for b in batch], 0))
    depths = torch.tensor(np.stack([b["depths"] for b in batch], 0))
    comp_si = torch.tensor(np.stack([b["comp_si"] for b in batch], 0))
    mask_sup = torch.tensor(np.stack([b["mask_sup"] for b in batch], 0))
    n_sup = torch.tensor(np.array([b["n_sup"] for b in batch], np.int64))
    scalars = torch.tensor(np.stack([b["scalars"] for b in batch], 0))
    out_prof = torch.tensor(np.stack([b["out_prof"] for b in batch], 0))
    Ns = torch.tensor(np.stack([b["Ns"] for b in batch], 0))
    theta = torch.tensor(np.stack([b["theta"] for b in batch], 0))
    energy = torch.tensor(np.stack([b["energy"] for b in batch], 0))
    return dict(
        x=x, in_prof=in_prof, depths=depths, comp_si=comp_si, mask_sup=mask_sup, n_sup=n_sup,
        scalars=scalars, out_prof=out_prof, Ns=Ns, theta=theta, energy=energy
    )


# -----------------------------
# Model: 1D operator backbone (no Ns head)
# -----------------------------
class ConvBlock1D(nn.Module):
    def __init__(self, c_in, c_out, k=5, p=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, padding=p),
            nn.GELU(),
            nn.Conv1d(c_out, c_out, k, padding=p),
            nn.GELU(),
        )
    def forward(self, x):
        return self.net(x)

class OperatorNetWeak(nn.Module):
    def __init__(self, c_in: int, c_hidden: int = 128, n_blocks: int = 6, c_out_prof: int = 6):
        super().__init__()
        self.stem = nn.Conv1d(c_in, c_hidden, 1)
        self.blocks = nn.ModuleList([ConvBlock1D(c_hidden, c_hidden) for _ in range(n_blocks)])
        self.head_prof = nn.Conv1d(c_hidden, c_out_prof, 1)

        # Bias init: make normalized outputs near 0 (mid-range). For highly skewed channels this
        # can be suboptimal; we keep it default and rely on warmup/weak_w scheduling.
        nn.init.zeros_(self.head_prof.bias)

    def forward(self, xin: torch.Tensor) -> torch.Tensor:
        # xin: (B,C_in,nz)
        h = self.stem(xin)
        for b in self.blocks:
            h = h + b(h)
        y = self.head_prof(h)
        return y  # (B,6,nz) normalized space handled outside


# -----------------------------
# Input channel builder (same as v44)
# -----------------------------
def build_input_channels(batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Channel order (C_in = 17, v44):
      0 x
      1 gamma
      2 E
      3 c
      4 q_l (effective = q_l0*s_q)         [kPa]
      5 q_r (effective = q_r0*s_q)         [kPa]
      6 log1p(compliance_profile_eff)      [mm/MN]
      7 K0
      8 Lmax (broadcast)                   [m]
      9 EI_l_eff (broadcast)               [N*m^2]
      10 EI_r_eff (broadcast)
      11 support_indicator (scatter on grid)
      12 log1p(support_comp_scatter_eff)   [mm/MN]
      13 s_q (broadcast)
      14 s_comp (broadcast)
      15 s_EI (broadcast)
      16 beam_alpha (broadcast)
    """
    x = batch["x"]                      # (B,nz)
    in_prof = batch["in_prof"]          # (B,7,nz)
    scalars = batch["scalars"]          # (B,3)
    depths = batch["depths"]            # (B,S)
    comp_si_nom = batch["comp_si"]      # (B,S) SI
    mask = batch["mask_sup"]            # (B,S)
    theta = batch.get("theta", None)    # (B,4)

    B, nz = x.shape
    Lm = scalars[:, 0]                  # (B,)

    if theta is None:
        theta = torch.ones((B, 4), device=x.device, dtype=x.dtype)
        theta[:, 3] = 0.0

    s_q = theta[:, 0].view(B, 1)
    s_comp = theta[:, 1].view(B, 1)
    s_EI = theta[:, 2].view(B, 1)
    beam_alpha = theta[:, 3].view(B, 1)

    gamma = in_prof[:, 0]
    E = in_prof[:, 1]
    c = in_prof[:, 2]
    K0 = in_prof[:, 3]

    ql = in_prof[:, 4] * s_q
    qr = in_prof[:, 5] * s_q

    comp_prof = in_prof[:, 6] * s_comp  # (B,nz), mm/MN
    comp_prof_log1p = torch.log1p(torch.clamp(comp_prof, min=0.0))

    EI_l_eff = (scalars[:, 1] * s_EI.squeeze(1))
    EI_r_eff = (scalars[:, 2] * s_EI.squeeze(1))

    # broadcast scalars
    L = scalars[:, 0].view(B, 1, 1).expand(B, 1, nz)
    EI_l = EI_l_eff.view(B, 1, 1).expand(B, 1, nz)
    EI_r = EI_r_eff.view(B, 1, 1).expand(B, 1, nz)

    # scatter supports to grid (depth -> nearest index)
    z_norm = depths / (Lm.view(B, 1) + 1e-12)
    idx = torch.clamp((z_norm * (nz - 1)).round().long(), 0, nz - 1)

    sup_ind = torch.zeros((B, nz), device=x.device, dtype=x.dtype)
    sup_comp_mm_per_MN = torch.zeros((B, nz), device=x.device, dtype=x.dtype)

    comp_si_eff = comp_si_nom * s_comp  # (B,S) m/N
    comp_mm_per_MN = comp_si_eff * 1e9  # used ONLY for input feature (log1p)
    for b in range(B):
        sup_ind[b].index_add_(0, idx[b], mask[b])
        sup_comp_mm_per_MN[b].index_add_(0, idx[b], comp_mm_per_MN[b] * mask[b])

    sup_comp_log1p = torch.log1p(torch.clamp(sup_comp_mm_per_MN, min=0.0))

    # broadcast theta channels
    s_q_ch = s_q.view(B, 1, 1).expand(B, 1, nz)
    s_comp_ch = s_comp.view(B, 1, 1).expand(B, 1, nz)
    s_EI_ch = s_EI.view(B, 1, 1).expand(B, 1, nz)
    beam_ch = beam_alpha.view(B, 1, 1).expand(B, 1, nz)

    xin = torch.cat([
        x.unsqueeze(1),
        gamma.unsqueeze(1),
        E.unsqueeze(1),
        c.unsqueeze(1),
        ql.unsqueeze(1),
        qr.unsqueeze(1),
        comp_prof_log1p.unsqueeze(1),
        K0.unsqueeze(1),
        L, EI_l, EI_r,
        sup_ind.unsqueeze(1),
        sup_comp_log1p.unsqueeze(1),
        s_q_ch, s_comp_ch, s_EI_ch, beam_ch
    ], dim=1)
    return xin


# -----------------------------
# Quadrature + weak form
# -----------------------------
def gauss_legendre_4():
    # points/weights on [-1,1]
    x = torch.tensor([-0.8611363116, -0.3399810436, 0.3399810436, 0.8611363116], dtype=torch.float32)
    w = torch.tensor([0.3478548451, 0.6521451549, 0.6521451549, 0.3478548451], dtype=torch.float32)
    return x, w

def build_quadrature(nseg: int, device, dtype):
    """
    Build Gauss points/weights on x in [0,1] with nseg uniform segments and 4-pt GL per segment.
    Returns:
      xq: (Q,) points in [0,1]
      wq: (Q,) weights for integral over [0,1] (dx measure)
    """
    xi, wi = gauss_legendre_4()
    xi = xi.to(device=device, dtype=dtype)
    wi = wi.to(device=device, dtype=dtype)
    # segments in [0,1]
    edges = torch.linspace(0.0, 1.0, nseg + 1, device=device, dtype=dtype)
    a = edges[:-1]  # (nseg,)
    b = edges[1:]
    # map xi -> [a,b]
    # x = (a+b)/2 + (b-a)/2 * xi
    mid = (a + b) * 0.5
    half = (b - a) * 0.5
    xq = (mid[:, None] + half[:, None] * xi[None, :]).reshape(-1)   # (nseg*4,)
    wq = (half[:, None] * wi[None, :]).reshape(-1)                  # (nseg*4,)
    return xq, wq

def interp1d_uniform(y: torch.Tensor, xq: torch.Tensor) -> torch.Tensor:
    """
    Linear interpolation on a uniform grid x in [0,1] with nz points.
    y: (B,nz)
    xq: (Q,) in [0,1]
    returns: (B,Q)
    """
    B, nz = y.shape
    t = torch.clamp(xq * (nz - 1), 0.0, float(nz - 1))
    i0 = torch.floor(t).long()
    i1 = torch.clamp(i0 + 1, 0, nz - 1)
    a = (t - i0.to(t.dtype)).view(1, -1)  # (1,Q)
    y0 = y[:, i0]
    y1 = y[:, i1]
    return y0 * (1 - a) + y1 * a

def weak_residual(
    V_N: torch.Tensor,      # (B,nz) shear in N
    q_N_per_m: torch.Tensor,# (B,nz) distributed load in N/m (unit width)
    L_m: torch.Tensor,      # (B,) wall length in m
    depths_m: torch.Tensor, # (B,S) support depths in m
    Ns_N: torch.Tensor,     # (B,S) derived support force in N (compression sign per delta)
    mask_sup: torch.Tensor, # (B,S)
    nseg: int,
    nbasis: int,
    q_sign: float,
    support_sign: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute weak-form residuals R_j for j=1..nbasis using test functions psi_j(x)=sin(j*pi*x),
    which vanish at x=0 and x=1 (boundary term cancels).

    We implement in x = z/L. Using:
      term1 = ∫_0^1 V(x) * dpsi/dx dx              [N]
      term2 = L * ∫_0^1 (q_sign*q(x)) * psi(x) dx  [N]
      term3 = support_sign * Σ Ns_i * psi(x_i)     [N]
      R = term1 - term2 + term3

    Returns:
      R: (B,nbasis)
      Fscale: (B,) force scale used for normalization (detached)
    """
    device, dtype = V_N.device, V_N.dtype
    B, nz = V_N.shape
    xq, wq = build_quadrature(nseg=nseg, device=device, dtype=dtype)  # (Q,)
    Q = xq.numel()

    # interpolate profiles at quadrature points
    Vq = interp1d_uniform(V_N, xq)                    # (B,Q)
    qq = interp1d_uniform(q_N_per_m, xq)              # (B,Q)

    # basis on xq
    j = torch.arange(1, nbasis + 1, device=device, dtype=dtype).view(1, nbasis, 1)  # (1,J,1)
    xqv = xq.view(1, 1, Q)  # (1,1,Q)
    psi = torch.sin(math.pi * j * xqv)                # (1,J,Q)
    dpsi_dx = (math.pi * j) * torch.cos(math.pi * j * xqv)  # (1,J,Q)

    # integrate over [0,1]
    wqv = wq.view(1, 1, Q)  # (1,1,Q)
    term1 = torch.sum(Vq.view(B, 1, Q) * dpsi_dx * wqv, dim=-1)  # (B,J)
    term2 = torch.sum((q_sign * qq).view(B, 1, Q) * psi * wqv, dim=-1)  # (B,J)
    term2 = term2 * L_m.view(B, 1)  # multiply by L

    # support contribution
    x_sup = torch.clamp(depths_m / (L_m.view(B, 1) + 1e-12), 0.0, 1.0)   # (B,S)
    psi_sup = torch.sin(math.pi * torch.arange(1, nbasis + 1, device=device, dtype=dtype).view(1, nbasis, 1)
                        * x_sup.view(B, 1, -1))  # (B,J,S)
    term3 = support_sign * torch.sum(Ns_N.view(B, 1, -1) * psi_sup * mask_sup.view(B, 1, -1), dim=-1)  # (B,J)

    R = term1 - term2 + term3  # (B,J)

    # force scale (detach to avoid "cheating")
    Fscale = (torch.mean(torch.abs(V_N), dim=1) + torch.mean(torch.abs(q_N_per_m), dim=1) * L_m + torch.mean(torch.abs(Ns_N), dim=1) + 1e-6).detach()
    return R, Fscale


# -----------------------------
# Energy supervision (optional)
# -----------------------------
def energy_from_preds(
    Ml_MNm: torch.Tensor, Mr_MNm: torch.Tensor,  # (B,nz)
    Ns_N: torch.Tensor,                           # (B,S)
    comp_si_eff: torch.Tensor,                    # (B,S) m/N
    EI_l_eff: torch.Tensor, EI_r_eff: torch.Tensor,  # (B,)
    L_m: torch.Tensor,                             # (B,)
    x_grid: torch.Tensor,                          # (B,nz) in [0,1]
    mask_sup: torch.Tensor,                        # (B,S)
) -> torch.Tensor:
    """
    Compute [Ub_l, Ub_r, Usup, Utot] in SI (J).
    """
    # convert MN*m -> N*m
    Ml = Ml_MNm * 1e6
    Mr = Mr_MNm * 1e6

    # z grid in meters
    z = x_grid * L_m.view(-1, 1)

    Ub_l = torch.trapz((Ml * Ml) / (2.0 * EI_l_eff.view(-1, 1).clamp_min(1e-12)), z, dim=1)
    Ub_r = torch.trapz((Mr * Mr) / (2.0 * EI_r_eff.view(-1, 1).clamp_min(1e-12)), z, dim=1)

    Usup = 0.5 * torch.sum(comp_si_eff * (Ns_N * Ns_N) * mask_sup, dim=1)
    Utot = Ub_l + Ub_r + Usup
    return torch.stack([Ub_l, Ub_r, Usup, Utot], dim=1)  # (B,4)



# -----------------------------
# Energy balance regularizer (no Etrue)
# -----------------------------
def energy_balance_loss(
    wl_mm: torch.Tensor, wr_mm: torch.Tensor,          # (B,nz)
    ql_kPa: torch.Tensor, qr_kPa: torch.Tensor,         # (B,nz) kPa
    Utot_J: torch.Tensor,                               # (B,) internal energy in J
    L_m: torch.Tensor,                                  # (B,)
    x_grid: torch.Tensor,                               # (B,nz) in [0,1]
    q_sign: float = 1.0,
    factor: float = 0.5,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Physics regularizer without Etrue.

    External work (unit width):
        Wext = ∫ (q_l(z) w_l(z) + q_r(z) w_r(z)) dz,   q in N/m, w in m -> J.
    For linear elastic systems under final forces, often:
        U_internal ≈ factor * |Wext|, with factor=0.5 (Clapeyron).
    We use log1p(abs(.)) for robustness.

    Returns scalar log-MSE.
    """
    ql_N_per_m = (ql_kPa * 1e3) * q_sign
    qr_N_per_m = (qr_kPa * 1e3) * q_sign
    wl_m = wl_mm * 1e-3
    wr_m = wr_mm * 1e-3
    z = x_grid * L_m.view(-1, 1)

    Wl = torch.trapz(ql_N_per_m * wl_m, z, dim=1)
    Wr = torch.trapz(qr_N_per_m * wr_m, z, dim=1)
    Wext = Wl + Wr

    target = torch.abs(Wext) * float(factor) + eps
    pred = torch.abs(Utot_J) + eps
    return F.mse_loss(torch.log1p(pred), torch.log1p(target))

# -----------------------------
# Split loader
# -----------------------------
def load_split(npz_path: str) -> Dict[str, np.ndarray]:
    d = np.load(npz_path, allow_pickle=True)
    return {k: d[k] for k in d.files}


# -----------------------------
# Normalizer builder (fast sampling)
# -----------------------------
def compute_norm_from_dataset(
    shard_paths: List[str],
    indices: np.ndarray,
    max_samples: int,
    seed: int,
    qlo: float,
    qhi: float,
) -> Tuple[ChannelMinMax, ChannelMinMax]:
    rng = np.random.default_rng(seed)
    if indices.shape[0] > max_samples:
        take = rng.choice(indices, size=max_samples, replace=False)
    else:
        take = indices
    ds = V44H5Dataset(shard_paths, take)
    # sample accumulators
    xin_samp = []
    y_samp = []
    for i in range(len(ds)):
        s = ds[i]
        # build a minimal "batch" of size 1 on CPU
        batch = {
            "x": torch.tensor(s["x"][None, :]),
            "in_prof": torch.tensor(s["in_prof"][None, :, :]),
            "depths": torch.tensor(s["depths"][None, :]),
            "comp_si": torch.tensor(s["comp_si"][None, :]),
            "mask_sup": torch.tensor(s["mask_sup"][None, :]),
            "scalars": torch.tensor(s["scalars"][None, :]),
            "theta": torch.tensor(s["theta"][None, :]),
        }
        xin = build_input_channels(batch).numpy()  # (1,C,nz)
        y = s["out_prof"][None, :, :]             # (1,6,nz)
        xin_samp.append(xin)
        y_samp.append(y)
    ds.close()
    xin_samp = np.concatenate(xin_samp, axis=0)  # (N,C,nz)
    y_samp = np.concatenate(y_samp, axis=0)      # (N,6,nz)

    # per-channel minmax with robust quantiles
    C_in = xin_samp.shape[1]
    lo_in = np.zeros((C_in,), dtype=np.float32)
    hi_in = np.zeros((C_in,), dtype=np.float32)
    for c in range(C_in):
        lo, hi = robust_minmax_from_samples(xin_samp[:, c, :].reshape(-1), qlo=qlo, qhi=qhi)
        lo_in[c] = lo; hi_in[c] = hi

    C_out = y_samp.shape[1]
    lo_out = np.zeros((C_out,), dtype=np.float32)
    hi_out = np.zeros((C_out,), dtype=np.float32)
    for c in range(C_out):
        lo, hi = robust_minmax_from_samples(y_samp[:, c, :].reshape(-1), qlo=qlo, qhi=qhi)
        lo_out[c] = lo; hi_out[c] = hi

    return ChannelMinMax(MinMaxSpec(lo=lo_in, hi=hi_in)), ChannelMinMax(MinMaxSpec(lo=lo_out, hi=hi_out))


# -----------------------------
# Main
# -----------------------------
def main():
    ddp_init()

    ap = argparse.ArgumentParser()
    ap.add_argument("--data_glob", type=str, required=True)
    ap.add_argument("--split_npz", type=str, required=True)
    ap.add_argument("--save_dir", type=str, required=True)


    # ablations / sweeps (for reproducible comparisons)
    ap.add_argument(
        "--ablation",
        type=str,
        default="custom",
        choices=[
            "custom",
            "sup",
            "sup_weak",
            "sup_ebal",
            "sup_weak_ebal",
            "sup_energy",
            "sup_weak_energy",
            "sup_weak_energy_ebal",
            "sup_delta",
        ],
        help=(
            "Preset toggles for ablation studies. "
            "Uses your provided weights (weak_w/sup_delta_w/energy_w/energy_balance_w) for enabled terms, "
            "and hard-disables others by setting weights to 0 (and flags to 0 when applicable)."
        ),
    )
    ap.add_argument(
        "--ablation_save_suffix",
        type=int,
        default=1,
        help="If ablation != custom, append '_<ablation>' to save_dir automatically (1=yes,0=no).",
    )
    ap.add_argument(
        "--emit_ablation_script",
        type=str,
        default="",
        help=(
            "If set (run WITHOUT torchrun), write a bash script containing torchrun commands for all ablations "
            "based on the current CLI (uses the given path as output) and then exit."
        ),
    )

    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--amp", type=str, default="bf16", choices=["no", "fp16", "bf16"])

    # losses
    ap.add_argument("--w_w", type=float, default=1.0, help="weight for displacement channels wl/wr in supervised MSE")
    ap.add_argument("--w_mv", type=float, default=1.0, help="weight for moment/shear channels in supervised MSE")
    ap.add_argument("--log_every", type=int, default=50, help="print training diagnostics every N iters (rank0)")
    ap.add_argument("--weak_w", type=float, default=0.0, help="weight for weak-form residual penalty (cons)")
    ap.add_argument("--sup_delta_w", type=float, default=0.0, help="weight for support compression supervision on Δ=wr-wl at supports")
    ap.add_argument("--delta_loss", type=str, default="huber", choices=["mse", "huber"], help="loss type for support Δ supervision")
    ap.add_argument("--delta_huber_beta", type=float, default=10.0, help="Huber beta (mm) for delta_loss=huber")
    ap.add_argument("--warmup_epochs", type=int, default=1, help="epochs with weak/form + delta/energy weights forced to 0")
    ap.add_argument("--ramp_epochs", type=int, default=0, help="linearly ramp weak/form + delta/energy weights over this many epochs after warmup (0=step)")
    ap.add_argument("--use_energy", type=int, default=0)
    ap.add_argument("--energy_w", type=float, default=0.2)
    # energy balance (no Etrue) regularizer
    ap.add_argument("--use_energy_balance", type=int, default=0, help="enable energy-balance regularizer (no Etrue)")
    ap.add_argument("--energy_balance_w", type=float, default=0.2, help="weight for energy-balance regularizer")
    ap.add_argument("--energy_balance_factor", type=float, default=0.5, help="target factor: U_internal ≈ factor * |Wext| (default 0.5)")
    ap.add_argument("--energy_balance_q_sign", type=float, default=1.0, help="sign applied to q when computing external work in energy balance")

    # weak form settings
    ap.add_argument("--weak_nseg", type=int, default=32)
    ap.add_argument("--weak_nbasis", type=int, default=6)
    ap.add_argument("--weak_q_sign", type=float, default=1.0, help="sign multiplier applied to q in weak residual (use debug to choose)")
    ap.add_argument("--weak_support_sign", type=float, default=-1.0, help="sign multiplier for support point forces in weak residual")
    ap.add_argument("--weak_wall_factor_right", type=float, default=-1.0, help="right wall gets opposite support action by default")
    ap.add_argument("--weak_debug_signs", type=int, default=1, help="print weak residual magnitudes for sign combinations on GT (rank0, first batch)")

    # norm build
    ap.add_argument("--norm_json", type=str, default="", help="path to norm.json to reuse; if empty compute from train indices")
    ap.add_argument("--norm_max_samples", type=int, default=8000)
    ap.add_argument("--norm_qlo", type=float, default=0.001)
    ap.add_argument("--norm_qhi", type=float, default=0.999)

    # model
    ap.add_argument("--c_hidden", type=int, default=128)
    ap.add_argument("--n_blocks", type=int, default=6)

    # freeze_ckpt
    ap.add_argument("--init_ckpt", type=str, default="",
                    help="Initialize model weights from a checkpoint (e.g., retaining best.pt). Weights only (no optimizer).")
    ap.add_argument("--init_strict", type=int, default=1,
                    help="strict load for init_ckpt (1=strict,0=allow missing/unexpected).")
    ap.add_argument("--freeze_backbone", type=int, default=0,
                    help="Freeze stem+blocks and train head only (useful for fast/stable incremental learning).")

    args = ap.parse_args()

    # -------------------------
    # Ablation preset handling
    # -------------------------
    ABLATION_PRESETS = {
        # NOTE: 'sup' means pure supervised (w and optionally M/V depending on w_mv), no physics terms.
        "sup": dict(weak=False, delta=False, energy=False, ebal=False),
        "sup_weak": dict(weak=True,  delta=False, energy=False, ebal=False),
        "sup_ebal": dict(weak=False, delta=False, energy=False, ebal=True),
        "sup_weak_ebal": dict(weak=True,  delta=False, energy=False, ebal=True),
        "sup_energy": dict(weak=False, delta=False, energy=True,  ebal=False),
        "sup_weak_energy": dict(weak=True,  delta=False, energy=True,  ebal=False),
        "sup_weak_energy_ebal": dict(weak=True, delta=False, energy=True, ebal=True),
        "sup_delta": dict(weak=False, delta=True,  energy=False, ebal=False),
    }

    def _apply_ablation_preset():
        if args.ablation == "custom":
            return

        if args.ablation not in ABLATION_PRESETS:
            raise ValueError(f"Unknown ablation preset: {args.ablation}")

        cfg = ABLATION_PRESETS[args.ablation]

        # Disable terms not in this preset
        if not cfg.get("weak", False):
            args.weak_w = 0.0

        if not cfg.get("delta", False):
            args.sup_delta_w = 0.0

        if not cfg.get("energy", False):
            args.use_energy = 0
            args.energy_w = 0.0

        if not cfg.get("ebal", False):
            args.use_energy_balance = 0
            args.energy_balance_w = 0.0

        # Save dir suffix for clean bookkeeping
        if args.ablation_save_suffix != 0:
            if not args.save_dir.endswith(f"_{args.ablation}"):
                args.save_dir = args.save_dir + f"_{args.ablation}"

    
    
    
    def _emit_ablation_script_and_exit():
        if not args.emit_ablation_script:
            return

        # Must be run as a single process (NOT under torchrun)
        if ddp_is_on():
            raise RuntimeError("--emit_ablation_script must be run without torchrun (WORLD_SIZE=1).")

        out_path = args.emit_ablation_script
        base_save = args.save_dir.rstrip("/")

        # Use the current CLI, remove save_dir/ablation flags, and re-inject per-ablation ones.
        argv = [a for a in sys.argv[1:] if a not in ["--emit_ablation_script", out_path]]

        # Remove any existing flags we will override in the script
        def _strip_flag(flag: str):
            nonlocal argv
            if flag in argv:
                i = argv.index(flag)
                # drop flag and its value (if any)
                if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                    del argv[i : i + 2]
                else:
                    del argv[i : i + 1]

        _strip_flag("--ablation")
        _strip_flag("--ablation_save_suffix")
        _strip_flag("--save_dir")

        # Keep norm_json fixed if provided; otherwise reuse base_save/norm.json after the first run.
        if "--norm_json" not in argv:
            argv += ["--norm_json", os.path.join(base_save, "norm.json")]

        ablations = list(ABLATION_PRESETS.keys())

        lines: List[str] = []
        lines.append("#!/usr/bin/env bash")
        lines.append("set -e")
        lines.append("")
        lines.append("# Auto-generated ablation runner. You can export NPROC to split GPUs across jobs.")
        lines.append("NPROC=${NPROC:-8}")
        lines.append("")
        # NOTE: bash array with safe quoting
        lines.append("BASE_ARGS=(" + " ".join([repr(a) for a in argv]) + ")")
        lines.append("")
        lines.append("run_one(){")
        lines.append("  local ABL=$1")
        lines.append("  local OUTDIR=$2")
        lines.append('  echo "[RUN] $ABL -> $OUTDIR"')
        lines.append("  torchrun --standalone --nproc_per_node=${NPROC} train_cno_v44_weakform.py \\")
        lines.append("    --save_dir ${OUTDIR} \\")
        lines.append("    --ablation ${ABL} \\")
        lines.append('    "${BASE_ARGS[@]}" | tee ${OUTDIR}.log')
        lines.append("}")
        lines.append("")
        for a in ablations:
            lines.append(f"run_one {a} {base_save}_{a}")
        lines.append("")

        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        os.chmod(out_path, 0o755)
        print(f"Wrote ablation script to: {out_path}")
        sys.exit(0)

    _emit_ablation_script_and_exit()
    _apply_ablation_preset()


    def ramp_factor(epoch: int) -> float:
        if epoch < args.warmup_epochs:
            return 0.0
        if args.ramp_epochs <= 0:
            return 1.0
        t = (epoch - args.warmup_epochs + 1) / float(args.ramp_epochs)
        return float(max(0.0, min(1.0, t)))

    seed_all(args.seed + ddp_rank())

    os.makedirs(args.save_dir, exist_ok=True)

    shard_paths = sorted(glob.glob(args.data_glob))
    if len(shard_paths) == 0:
        raise FileNotFoundError(f"No shards matched: {args.data_glob}")

    split = load_split(args.split_npz)
    train_idx = split.get("train_global", None)
    val_idx = split.get("val_global", None)
    if train_idx is None or val_idx is None:
        raise ValueError("split_npz must contain train_global and val_global arrays")

    # norm
    if args.norm_json and os.path.isfile(args.norm_json):
        with open(args.norm_json, "r", encoding="utf-8") as f:
            nd = json.load(f)
        xnorm = ChannelMinMax.from_json(nd["xnorm"])
        ynorm = ChannelMinMax.from_json(nd["ynorm"])
        ddp_print(f"Loaded norm from {args.norm_json}")
    else:
        # In DDP, only rank0 computes and writes norm.json, others wait and load it (much faster).
        norm_path = os.path.join(args.save_dir, "norm.json")
        if ddp_is_on():
            if ddp_rank() == 0:
                ddp_print("Computing norm from train split samples...")
                xnorm, ynorm = compute_norm_from_dataset(
                    shard_paths=shard_paths, indices=train_idx, max_samples=args.norm_max_samples,
                    seed=args.seed, qlo=args.norm_qlo, qhi=args.norm_qhi
                )
                with open(norm_path, "w", encoding="utf-8") as f:
                    json.dump(dict(xnorm=xnorm.to_json(), ynorm=ynorm.to_json()), f, indent=2)
                ddp_print(f"Saved norm to {norm_path}")
            dist.barrier()
            with open(norm_path, "r", encoding="utf-8") as f:
                nd = json.load(f)
            xnorm = ChannelMinMax.from_json(nd["xnorm"])
            ynorm = ChannelMinMax.from_json(nd["ynorm"])
            if ddp_rank() == 0:
                ddp_print(f"Loaded norm (DDP sync) from {norm_path}")
        else:
            ddp_print("Computing norm from train split samples...")
            xnorm, ynorm = compute_norm_from_dataset(
                shard_paths=shard_paths, indices=train_idx, max_samples=args.norm_max_samples,
                seed=args.seed, qlo=args.norm_qlo, qhi=args.norm_qhi
            )
            with open(norm_path, "w", encoding="utf-8") as f:
                json.dump(dict(xnorm=xnorm.to_json(), ynorm=ynorm.to_json()), f, indent=2)
            ddp_print(f"Saved norm to {norm_path}")

    # datasets
    train_ds = V44H5Dataset(shard_paths, train_idx)
    val_ds = V44H5Dataset(shard_paths, val_idx)

    if ddp_is_on():
        train_sampler = DistributedSampler(train_ds, shuffle=True, drop_last=True)
        val_sampler = DistributedSampler(val_ds, shuffle=False, drop_last=False)
    else:
        train_sampler = None
        val_sampler = None

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=(train_sampler is None),
                          sampler=train_sampler, num_workers=args.num_workers, pin_memory=True,
                          collate_fn=collate_fn, drop_last=True,
                          persistent_workers=(args.num_workers > 0), prefetch_factor=4)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        sampler=val_sampler, num_workers=args.num_workers, pin_memory=True,
                        collate_fn=collate_fn, drop_last=False,
                        persistent_workers=(args.num_workers > 0), prefetch_factor=4)

    # model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    C_in = 17
    model = OperatorNetWeak(c_in=C_in, c_hidden=args.c_hidden, n_blocks=args.n_blocks, c_out_prof=6).to(device)

    # ---- init from retaining ckpt (weights only) ----
    if args.init_ckpt:
        ckpt0 = torch.load(args.init_ckpt, map_location="cpu")
        sd0 = ckpt0["model"] if isinstance(ckpt0, dict) and "model" in ckpt0 else ckpt0
        strict = bool(args.init_strict)
        missing, unexpected = model.load_state_dict(sd0, strict=strict)
        ddp_print(f"[init_ckpt] loaded: {args.init_ckpt} strict={strict}")
        if not strict:
            ddp_print(f"[init_ckpt] missing={missing}")
            ddp_print(f"[init_ckpt] unexpected={unexpected}")

    # ---- optional: freeze backbone ----
    if args.freeze_backbone != 0:
        for name, p in model.named_parameters():
            if name.startswith("stem.") or name.startswith("blocks."):
                p.requires_grad_(False)
        ddp_print("[freeze] backbone frozen (stem+blocks), training head only")

    # DDP wrap AFTER loading / freezing
    if ddp_is_on():
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[ddp_local_rank()], output_device=ddp_local_rank(),
            broadcast_buffers=False, find_unused_parameters=False
        )

    if ddp_is_on():
        model = nn.parallel.DistributedDataParallel(model, device_ids=[ddp_local_rank()], output_device=ddp_local_rank(),
                                                    broadcast_buffers=False, find_unused_parameters=False)

    # optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)

    scaler = None
    use_amp = args.amp != "no"
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    if args.amp == "fp16":
        scaler = torch.amp.GradScaler('cuda')

    best_val = float("inf")
    t0 = time.time()

    # sign debug helper on first batch (GT)
    sign_debug_done = False

    for ep in range(args.epochs):
        if ddp_is_on():
            assert train_sampler is not None
            train_sampler.set_epoch(ep)

        model.train()
        run_loss = 0.0
        n_it = 0

        for it, batch in enumerate(train_dl):
            for k in batch:
                batch[k] = batch[k].to(device)

            # inputs
            xin = build_input_channels(batch)  # (B,17,nz)
            xin_n = xnorm.encode(xin)

            # targets
            y_true = batch["out_prof"]          # (B,6,nz)
            y_true_n = ynorm.encode(y_true)

            # forward
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    y_pred_n = model(xin_n)
            else:
                y_pred_n = model(xin_n)

            # promote to fp32 for losses / decoding (avoids bf16 grad_output dtype mismatch)
            y_pred_n_f = y_pred_n.float()
            y_true_n_f = y_true_n.float()

            # supervised profile MSE (normalized space, fp32)
            sup_w = F.mse_loss(y_pred_n_f[:, 0:2], y_true_n_f[:, 0:2])
            sup_mv = F.mse_loss(y_pred_n_f[:, 2:6], y_true_n_f[:, 2:6])
            sup = args.w_w * sup_w + args.w_mv * sup_mv

            # decode to physical ML for diagnostics / weak form (fp32)
            y_pred = ynorm.decode(y_pred_n_f)     # (B,6,nz) in ML units (mm, MN*m, MN)
            wl_pred_mm = y_pred[:, 0]
            wr_pred_mm = y_pred[:, 1]
            Ml_pred_MNm = y_pred[:, 2]
            Mr_pred_MNm = y_pred[:, 3]
            Vl_pred_MN = y_pred[:, 4]
            Vr_pred_MN = y_pred[:, 5]

            wl_true_mm = y_true[:, 0]
            wr_true_mm = y_true[:, 1]
            Vl_true_MN = y_true[:, 4]
            Vr_true_MN = y_true[:, 5]

            # support indices
            B, nz = wl_pred_mm.shape
            Lm = batch["scalars"][:, 0]                # (B,)
            depths = batch["depths"]                   # (B,S) m
            mask_sup = batch["mask_sup"]               # (B,S)
            theta = batch["theta"]                     # (B,4)
            s_q = theta[:, 0].view(B, 1)
            s_comp = theta[:, 1].view(B, 1)
            s_EI = theta[:, 2].view(B, 1)

            # support-point values via differentiable interpolation (avoid rounding-to-grid artifacts)
            wlb = sample_at_depths(wl_pred_mm, depths, Lm)
            wrb = sample_at_depths(wr_pred_mm, depths, Lm)
            wlb_t = sample_at_depths(wl_true_mm, depths, Lm)
            wrb_t = sample_at_depths(wr_true_mm, depths, Lm)

            delta_pred_mm = (wrb - wlb)
            delta_true_mm = (wrb_t - wlb_t)

            delta_abs = masked_mean(torch.abs(delta_pred_mm - delta_true_mm), mask_sup)  # mm
            if args.delta_loss == "huber":
                beta = float(args.delta_huber_beta)
                delta_sup = masked_mean(F.smooth_l1_loss(delta_pred_mm, delta_true_mm, beta=beta, reduction="none"), mask_sup)
            else:
                delta_sup = masked_mean((delta_pred_mm - delta_true_mm) ** 2, mask_sup)

            # derive Ns from predicted delta and effective compliance (SI), avoiding 1e9
            comp_si_eff = batch["comp_si"] * s_comp  # (B,S) m/N
            delta_m = delta_pred_mm * 1e-3
            Ns_N = (delta_m / (comp_si_eff.clamp_min(1e-12))) * mask_sup  # (B,S) N (compression sign per delta)

            # ramp weights (warmup + linear ramp)
            rf = ramp_factor(ep)
            weak_w_eff = args.weak_w * rf
            sup_delta_w_eff = args.sup_delta_w * rf
            energy_w_eff = args.energy_w * rf
            ebal_w_eff = (args.energy_balance_w * rf) if (args.use_energy_balance != 0) else 0.0
            # weak-form residual (two walls)
            cons = torch.tensor(0.0, device=device, dtype=wl_pred_mm.dtype)
            if weak_w_eff != 0.0:
                # q profiles in ML (kPa) -> SI Pa -> treat as N/m (unit width)
                ql_eff_kPa = batch["in_prof"][:, 4] * s_q  # (B,nz)
                qr_eff_kPa = batch["in_prof"][:, 5] * s_q
                ql_N_per_m = ql_eff_kPa * 1e3
                qr_N_per_m = qr_eff_kPa * 1e3

                # V profiles MN -> N
                Vl_N = Vl_pred_MN * 1e6
                Vr_N = Vr_pred_MN * 1e6

                # wall factors for support action-reaction
                sfL = 1.0
                sfR = float(args.weak_wall_factor_right)

                RL, FL = weak_residual(
                    V_N=Vl_N, q_N_per_m=ql_N_per_m, L_m=Lm, depths_m=depths, Ns_N=Ns_N, mask_sup=mask_sup,
                    nseg=args.weak_nseg, nbasis=args.weak_nbasis,
                    q_sign=float(args.weak_q_sign),
                    support_sign=float(args.weak_support_sign) * sfL,
                )
                RR, FR = weak_residual(
                    V_N=Vr_N, q_N_per_m=qr_N_per_m, L_m=Lm, depths_m=depths, Ns_N=Ns_N, mask_sup=mask_sup,
                    nseg=args.weak_nseg, nbasis=args.weak_nbasis,
                    q_sign=float(args.weak_q_sign),
                    support_sign=float(args.weak_support_sign) * sfR,
                )
                # normalized residual
                consL = torch.mean((RL / FL.view(B, 1)) ** 2)
                consR = torch.mean((RR / FR.view(B, 1)) ** 2)
                cons = 0.5 * (consL + consR)

            # (optional) energy supervision
            ene = torch.tensor(0.0, device=device, dtype=wl_pred_mm.dtype)
            if args.use_energy != 0:
                EI_l_eff = batch["scalars"][:, 1] * s_EI.squeeze(1)
                EI_r_eff = batch["scalars"][:, 2] * s_EI.squeeze(1)
                Epred = energy_from_preds(
                    Ml_MNm=Ml_pred_MNm, Mr_MNm=Mr_pred_MNm,
                    Ns_N=Ns_N, comp_si_eff=comp_si_eff,
                    EI_l_eff=EI_l_eff, EI_r_eff=EI_r_eff,
                    L_m=Lm, x_grid=batch["x"],
                    mask_sup=mask_sup
                )
                Etrue = batch["energy"]  # (B,4) J
                ene = F.mse_loss(torch.log1p(Epred), torch.log1p(Etrue))


            # (optional) energy balance regularizer (no Etrue)
            ebal = torch.tensor(0.0, device=device, dtype=wl_pred_mm.dtype)
            if args.use_energy_balance != 0:
                # internal energy from predictions (Utot = Ub_l+Ub_r+Usup)
                if args.use_energy != 0:
                    Utot_pred = Epred[:, 3]
                else:
                    EI_l_eff2 = batch["scalars"][:, 1] * s_EI.squeeze(1)
                    EI_r_eff2 = batch["scalars"][:, 2] * s_EI.squeeze(1)
                    # Align batch dims defensively (val last batch may be smaller)
                    Bcur = y_pred.shape[0]
                    if comp_si_eff.shape[0] != Bcur:
                        comp_si_eff = comp_si_eff[:Bcur]
                    if Ns_N.shape[0] != Bcur:
                        Ns_N = Ns_N[:Bcur]
                    if mask_sup.shape[0] != Bcur:
                        mask_sup = mask_sup[:Bcur]
                    Epred2 = energy_from_preds(
                        Ml_MNm=Ml_pred_MNm, Mr_MNm=Mr_pred_MNm,
                        Ns_N=Ns_N, comp_si_eff=comp_si_eff,
                        EI_l_eff=EI_l_eff2, EI_r_eff=EI_r_eff2,
                        L_m=Lm, x_grid=batch["x"],
                        mask_sup=mask_sup
                    )
                    Utot_pred = Epred2[:, 3]

                ql_eff_kPa2 = batch["in_prof"][:, 4] * s_q
                qr_eff_kPa2 = batch["in_prof"][:, 5] * s_q
                ebal = energy_balance_loss(
                    wl_mm=wl_pred_mm, wr_mm=wr_pred_mm,
                    ql_kPa=ql_eff_kPa2, qr_kPa=qr_eff_kPa2,
                    Utot_J=Utot_pred,
                    L_m=Lm, x_grid=batch["x"],
                    q_sign=float(args.energy_balance_q_sign),
                    factor=float(args.energy_balance_factor),
                )
            loss = (sup + sup_delta_w_eff * delta_sup + weak_w_eff * cons + energy_w_eff * ene + ebal_w_eff * ebal).float()

            # sign debug on GT for weak residual (first batch, rank0)
            if (not sign_debug_done) and (ddp_rank() == 0) and (args.weak_debug_signs != 0) and (args.weak_w != 0.0):
                sign_debug_done = True
                with torch.no_grad():
                    # use GT profiles + derived Ns from GT delta
                    wl_gt = wl_true_mm
                    wr_gt = wr_true_mm
                    Vl_gt = Vl_true_MN * 1e6
                    Vr_gt = Vr_true_MN * 1e6
                    delta_gt_m = (sample_at_depths(wr_gt, depths, Lm) - sample_at_depths(wl_gt, depths, Lm)) * 1e-3
                    Ns_gt = (delta_gt_m / comp_si_eff.clamp_min(1e-12)) * mask_sup
                    ql_gt = (batch["in_prof"][:, 4] * s_q) * 1e3
                    qr_gt = (batch["in_prof"][:, 5] * s_q) * 1e3
                    combos = []
                    for qs in [+1.0, -1.0]:
                        for ss in [+1.0, -1.0]:
                            RL0, FL0 = weak_residual(Vl_gt, ql_gt, Lm, depths, Ns_gt, mask_sup, args.weak_nseg, args.weak_nbasis, qs, ss*1.0)
                            RR0, FR0 = weak_residual(Vr_gt, qr_gt, Lm, depths, Ns_gt, mask_sup, args.weak_nseg, args.weak_nbasis, qs, ss*float(args.weak_wall_factor_right))
                            val = 0.5*(torch.mean(torch.abs(RL0)/FL0.view(B,1)) + torch.mean(torch.abs(RR0)/FR0.view(B,1)))
                            combos.append((qs, ss, float(val.cpu().item())))
                    combos = sorted(combos, key=lambda t: t[2])
                    ddp_print("Weak-form GT sign debug: (q_sign, support_sign, mean|R|/Fscale) best->worst")
                    for qs, ss, val in combos:
                        ddp_print(f"  q_sign={qs:+.0f} support_sign={ss:+.0f}  mean|R|/F={val:.4e}")
                    ddp_print(f"Current args: weak_q_sign={args.weak_q_sign} weak_support_sign={args.weak_support_sign} wall_factor_right={args.weak_wall_factor_right}")

            # backward
            opt.zero_grad(set_to_none=True)
            if use_amp and scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            run_loss += float(loss.detach().cpu().item())
            n_it += 1


            if ddp_rank() == 0 and (it % args.log_every == args.log_every - 1):
                # diagnostics (physical units)
                with torch.no_grad():
                    # w profile errors
                    wl_rmse_mm = torch.sqrt(F.mse_loss(wl_pred_mm, wl_true_mm)).detach()
                    wr_rmse_mm = torch.sqrt(F.mse_loss(wr_pred_mm, wr_true_mm)).detach()
                    wl_mae_mm = torch.mean(torch.abs(wl_pred_mm - wl_true_mm)).detach()
                    wr_mae_mm = torch.mean(torch.abs(wr_pred_mm - wr_true_mm)).detach()

                    # M/V errors (only meaningful if you supervise/enable w_mv > 0)
                    Ml_rmse_MNm = torch.sqrt(F.mse_loss(Ml_pred_MNm, y_true[:, 2])).detach()
                    Mr_rmse_MNm = torch.sqrt(F.mse_loss(Mr_pred_MNm, y_true[:, 3])).detach()
                    Vl_rmse_MN = torch.sqrt(F.mse_loss(Vl_pred_MN, Vl_true_MN)).detach()
                    Vr_rmse_MN = torch.sqrt(F.mse_loss(Vr_pred_MN, Vr_true_MN)).detach()

                    # support axial force diagnostics
                    Ns_true_MN = batch["Ns"]          # MN (from dataset)
                    Ns_der_MN = (Ns_N / 1e6)          # derived (N -> MN) from predicted delta & compliance
                    Ns_mae_MN = masked_mean(torch.abs(Ns_der_MN - Ns_true_MN), mask_sup)

                    # compatibility residual at supports (diagnostic):
                    #   g = (wr-wl) - comp * Ns
                    # g_trueN uses TRUE Ns; g_derived should be ~0 by construction.
                    comp_mm_per_MN = (comp_si_eff * 1e9)  # (m/N) -> (mm/MN)
                    g_trueN = (delta_pred_mm) - comp_mm_per_MN * Ns_true_MN  # mm
                    g_abs_trueN = masked_mean(torch.abs(g_trueN), mask_sup)

                    g_der = delta_pred_mm - comp_mm_per_MN * Ns_der_MN
                    g_abs_der = masked_mean(torch.abs(g_der), mask_sup)

                ddp_print(
                    f"[ep {ep:03d} it {it:05d}] "
                    f"loss={float(loss.detach().cpu().item()):.4g} "
                    f"(sup={float(sup.detach().cpu().item()):.4g}, weak={float(cons.detach().cpu().item()):.3g}, "
                    f"ene={float(ene.detach().cpu().item()):.3g}, ebal={float(ebal.detach().cpu().item()):.3g}) | "
                    f"wRMSE(mm)=(L {float(wl_rmse_mm.cpu()):.2f}, R {float(wr_rmse_mm.cpu()):.2f}) "
                    f"wMAE(mm)=(L {float(wl_mae_mm.cpu()):.2f}, R {float(wr_mae_mm.cpu()):.2f}) | "
                    f"delta_abs(mm)={float(delta_abs.detach().cpu().item()):.2f} "
                    f"Ns_MAE(MN)={float(Ns_mae_MN.detach().cpu().item()):.3g} "
                    f"g_abs_trueN(mm)={float(g_abs_trueN.detach().cpu().item()):.2f} "
                    f"(derived~0:{float(g_abs_der.detach().cpu().item()):.2e}) | "
                    f"MV_RMSE(MNm/MN)=(Ml {float(Ml_rmse_MNm.cpu()):.2f}, Mr {float(Mr_rmse_MNm.cpu()):.2f}, "
                    f"Vl {float(Vl_rmse_MN.cpu()):.2f}, Vr {float(Vr_rmse_MN.cpu()):.2f}) | "
                    f"wk_w={weak_w_eff:.3g} dlt_w={sup_delta_w_eff:.3g} ebal_w={ebal_w_eff:.3g}"
                )

        # val
        model.eval()
        with torch.no_grad():
            vloss = 0.0
            vdelta = 0.0
            vgtrue = 0.0
            nvb = 0
            for batch in val_dl:
                for k in batch:
                    batch[k] = batch[k].to(device)

                xin = build_input_channels(batch)
                xin_n = xnorm.encode(xin)
                y_true = batch["out_prof"]
                y_true_n = ynorm.encode(y_true)

                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=amp_dtype):
                        y_pred_n = model(xin_n)
                else:
                    y_pred_n = model(xin_n)

                y_pred_n_f = y_pred_n.float()
                sup_w = F.mse_loss(y_pred_n_f[:, 0:2], y_true_n[:, 0:2])
                sup_mv = F.mse_loss(y_pred_n_f[:, 2:6], y_true_n[:, 2:6])
                sup = args.w_w * sup_w + args.w_mv * sup_mv

                y_pred = ynorm.decode(y_pred_n_f)
                wl_pred_mm = y_pred[:, 0]; wr_pred_mm = y_pred[:, 1]
                wl_true_mm = y_true[:, 0]; wr_true_mm = y_true[:, 1]

                B, nz = wl_pred_mm.shape
                Lm = batch["scalars"][:, 0]
                depths = batch["depths"]
                mask_sup = batch["mask_sup"]
                theta = batch["theta"]
                s_comp = theta[:, 1].view(B, 1)

                s_q = theta[:, 0].view(B, 1)
                s_EI = theta[:, 2].view(B, 1)

                wlb = sample_at_depths(wl_pred_mm, depths, Lm)
                wrb = sample_at_depths(wr_pred_mm, depths, Lm)
                wlb_t = sample_at_depths(wl_true_mm, depths, Lm)
                wrb_t = sample_at_depths(wr_true_mm, depths, Lm)
                delta_pred_mm = (wrb - wlb)
                delta_true_mm = (wrb_t - wlb_t)
                delta_abs = masked_mean(torch.abs(delta_pred_mm - delta_true_mm), mask_sup)

                comp_si_eff = batch["comp_si"] * s_comp
                # derive support axial forces from predicted delta (used by weak/energy/ebal)
                Ns_N = (delta_pred_mm * 1e-3 / comp_si_eff.clamp_min(1e-12)) * mask_sup
                comp_mm_per_MN = comp_si_eff * 1e9
                Ns_true_MN = batch["Ns"]
                g_trueN = delta_pred_mm - comp_mm_per_MN * Ns_true_MN
                g_abs_trueN = masked_mean(torch.abs(g_trueN), mask_sup)

                ##########################################################################

                wl_abs_err = torch.abs(wl_pred_mm - wl_true_mm)  # (B,nz)
                wr_abs_err = torch.abs(wr_pred_mm - wr_true_mm)

                wl_mae = wl_abs_err.mean()
                wr_mae = wr_abs_err.mean()

                wl_rel = rel_l2(wl_pred_mm, wl_true_mm)  # (B,)
                wr_rel = rel_l2(wr_pred_mm, wr_true_mm)
                w_rel_mean = 0.5*(wl_rel.mean() + wr_rel.mean())
                w_rel_p90  = 0.5*(torch.quantile(wl_rel, 0.9) + torch.quantile(wr_rel, 0.9))

                delta_abs_mat = torch.abs(delta_pred_mm - delta_true_mm)  # (B,S)
                delta_vec = flat_mask(delta_abs_mat, mask_sup)            # 1D
                dst = stats_1d(delta_vec, prefix="dlt_")                  # p50/p90/p99/max

                # 每个 case 的 Δ 误差（对其支撑点做平均）
                m = (mask_sup > 0.5).float()
                case_delta = (delta_abs_mat * m).sum(dim=1) / (m.sum(dim=1).clamp_min(1.0))  # (B,)

                K = 5
                topv, topi = torch.topk(case_delta, k=min(K, case_delta.numel()))
                gid = batch.get("gid", None)
                fid = batch.get("fid", None)
                lid = batch.get("lid", None)
                n_sup = batch.get("n_sup", None)

                worst = []
                for j in range(topi.numel()):
                    i = int(topi[j].item())
                    worst.append({
                        "dlt": float(topv[j].item()),
                        "gid": int(gid[i].item()) if gid is not None else -1,
                        "fid": int(fid[i].item()) if fid is not None else -1,
                        "lid": int(lid[i].item()) if lid is not None else -1,
                        "nsup": int(n_sup[i].item()) if n_sup is not None else -1,
                    })



                theta = batch["theta"]
                scalars = batch["scalars"]
                in_prof = batch["in_prof"]

                th_min = theta.min(dim=0).values
                th_max = theta.max(dim=0).values
                Lmin, Lmax = scalars[:,0].min(), scalars[:,0].max()
                EImin = scalars[:,1:].min()
                EImax = scalars[:,1:].max()

                inp_min = in_prof.amin(dim=(0,2))  # (7,)
                inp_max = in_prof.amax(dim=(0,2))  # (7,)

                ddp_print(
                "###########################################################################################"
                "监督输出值："
                f"wl_mae(mm)={wl_mae.item():.3f} wr_mae(mm)={wr_mae.item():.3f} "
                f"w_rel_mean={w_rel_mean.item():.3g} w_rel_p90={w_rel_p90.item():.3g} "
                f"dlt_p50/p90/p99/max={dst.get('dlt_p50',0):.2f}/{dst.get('dlt_p90',0):.2f}/{dst.get('dlt_p99',0):.2f}/{dst.get('dlt_max',0):.2f} "
                f"L=[{Lmin.item():.2f},{Lmax.item():.2f}] EI=[{EImin.item():.3g},{EImax.item():.3g}] "
                f"theta_min={th_min.tolist()} theta_max={th_max.tolist()} "
                f"worst={worst}"
                )

                ##########################################################################

                cons = torch.tensor(0.0, device=device, dtype=wl_pred_mm.dtype)
                ene = torch.tensor(0.0, device=device, dtype=wl_pred_mm.dtype)
                ebal = torch.tensor(0.0, device=device, dtype=wl_pred_mm.dtype)
                # total val loss for selection: sup + weak + delta + energy
                loss = sup

                rf = ramp_factor(ep)
                sup_delta_w_eff = args.sup_delta_w * rf
                weak_w_eff = args.weak_w * rf
                energy_w_eff = args.energy_w * rf
                ebal_w_eff = (args.energy_balance_w * rf) if (args.use_energy_balance != 0) else 0.0
                if sup_delta_w_eff != 0.0:
                    if args.delta_loss == "huber":
                        beta = float(args.delta_huber_beta)
                        loss = loss + sup_delta_w_eff * masked_mean(
                            F.smooth_l1_loss(delta_pred_mm, delta_true_mm, beta=beta, reduction="none"),
                            mask_sup,
                        )
                    else:
                        loss = loss + sup_delta_w_eff * masked_mean((delta_pred_mm - delta_true_mm) ** 2, mask_sup)

                if weak_w_eff != 0.0:
                    s_q = theta[:, 0].view(B, 1)
                    ql_eff = (batch["in_prof"][:, 4] * s_q) * 1e3
                    qr_eff = (batch["in_prof"][:, 5] * s_q) * 1e3
                    Vl_N = (y_pred[:, 4] * 1e6)
                    Vr_N = (y_pred[:, 5] * 1e6)
                    # Ns from predicted delta
                    Ns_N = (delta_pred_mm * 1e-3 / comp_si_eff.clamp_min(1e-12)) * mask_sup
                    RL, FL = weak_residual(Vl_N, ql_eff, Lm, depths, Ns_N, mask_sup, args.weak_nseg, args.weak_nbasis,
                                           float(args.weak_q_sign), float(args.weak_support_sign)*1.0)
                    RR, FR = weak_residual(Vr_N, qr_eff, Lm, depths, Ns_N, mask_sup, args.weak_nseg, args.weak_nbasis,
                                           float(args.weak_q_sign), float(args.weak_support_sign)*float(args.weak_wall_factor_right))
                    cons = 0.5*(torch.mean((RL/FL.view(B,1))**2) + torch.mean((RR/FR.view(B,1))**2))
                    loss = loss + weak_w_eff * cons

                if args.use_energy != 0:
                    s_EI = theta[:, 2].view(B, 1)
                    EI_l_eff = batch["scalars"][:, 1] * s_EI.squeeze(1)
                    EI_r_eff = batch["scalars"][:, 2] * s_EI.squeeze(1)
                    Ns_N = (delta_pred_mm * 1e-3 / comp_si_eff.clamp_min(1e-12)) * mask_sup
                    Epred = energy_from_preds(y_pred[:, 2], y_pred[:, 3], Ns_N, comp_si_eff, EI_l_eff, EI_r_eff, Lm, batch["x"], mask_sup)
                    Etrue = batch["energy"]
                    ene = F.mse_loss(torch.log1p(Epred), torch.log1p(Etrue))
                    loss = loss + energy_w_eff * ene

                if args.use_energy_balance != 0:
                    # internal energy from preds
                    if args.use_energy != 0:
                        Utot_pred = Epred[:, 3]
                    else:
                        s_EI2 = theta[:, 2].view(B, 1)
                        EI_l_eff2 = batch["scalars"][:, 1] * s_EI2.squeeze(1)
                        EI_r_eff2 = batch["scalars"][:, 2] * s_EI2.squeeze(1)
                        # Align batch dims defensively (val last batch may be smaller)
                        Bcur = y_pred.shape[0]
                        if comp_si_eff.shape[0] != Bcur:
                            comp_si_eff = comp_si_eff[:Bcur]
                        if Ns_N.shape[0] != Bcur:
                            Ns_N = Ns_N[:Bcur]
                        if mask_sup.shape[0] != Bcur:
                            mask_sup = mask_sup[:Bcur]
                        Epred2 = energy_from_preds(y_pred[:, 2], y_pred[:, 3], Ns_N, comp_si_eff, EI_l_eff2, EI_r_eff2, Lm, batch["x"], mask_sup)
                        Utot_pred = Epred2[:, 3]

                    ql_eff_kPa2 = batch["in_prof"][:, 4] * s_q
                    qr_eff_kPa2 = batch["in_prof"][:, 5] * s_q
                    ebal = energy_balance_loss(
                        wl_mm=wl_pred_mm, wr_mm=wr_pred_mm,
                        ql_kPa=ql_eff_kPa2, qr_kPa=qr_eff_kPa2,
                        Utot_J=Utot_pred,
                        L_m=Lm, x_grid=batch["x"],
                        q_sign=float(args.energy_balance_q_sign),
                        factor=float(args.energy_balance_factor),
                    )
                    loss = loss + ebal_w_eff * ebal
                vloss += float(loss.detach().cpu().item())
                vdelta += float(delta_abs.detach().cpu().item())
                vgtrue += float(g_abs_trueN.detach().cpu().item())
                nvb += 1

            # DDP reduce
            if ddp_is_on():
                t = torch.tensor([vloss, vdelta, vgtrue, nvb], device=device, dtype=torch.float32)
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
                vloss, vdelta, vgtrue, nvb = t.tolist()
                nvb = int(nvb)

            vloss /= max(nvb, 1)
            vdelta /= max(nvb, 1)
            vgtrue /= max(nvb, 1)

    

        if ddp_rank() == 0:
            dt = time.time() - t0
            ddp_print(f"[ep {ep:03d}] train_loss={run_loss/max(n_it,1):.4g} val_loss={vloss:.4g} val_delta_abs(mm)={vdelta:.3f} val_g_abs_trueN(mm)={vgtrue:.2f} dt={dt:.1f}s")



            # checkpoint
            ckpt = {
                "model": model.module.state_dict() if isinstance(model, nn.parallel.DistributedDataParallel) else model.state_dict(),
                "args": vars(args),
            }
            last_path = os.path.join(args.save_dir, "last.pt")
            torch.save(ckpt, last_path)

            if vloss < best_val:
                best_val = vloss
                best_path = os.path.join(args.save_dir, "best.pt")
                torch.save(ckpt, best_path)

    train_ds.close()
    val_ds.close()

if __name__ == "__main__":
    main()
