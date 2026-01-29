#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch reader + deployment-time calibration for EvalAll Excel tables, aligned with
`train_cno_v44_weakform.py`.

Key alignment points (IMPORTANT):
- Uses the SAME input-channel construction as training (C_in=17) via `build_input_channels`.
- Uses the SAME min-max normalizer JSON format (`norm.json` with keys: xnorm, ynorm).
- Loads the SAME model architecture as training (`OperatorNetWeak`) and ckpt format
  (torch.save({"model": state_dict, "args": vars(args)})).

What this script does:
- Read one or more XLSX files (sheet "EvalAll").
- For each case/stage row, predict profiles with theta0, then calibrate theta by fitting
  sparse sensors on wall deflection (wl/wr), keeping operator weights frozen.
- Export per-case metrics and calibrated theta; optionally save predicted profiles.

Recommended usage:
  python field_calibrate_batch.py \
    --ckpt runs/retaining_v44_fast_sup_weak_energy_ebal/best.pt \
    --xlsx path/to/*.xlsx \
    --protocol per_case --K 8 --steps 300 --lr 0.05 --prior_w 0.01 \
    --save_profiles --update_index
"""

from __future__ import annotations

import os
import re
import json
import warnings
import math
import time
import random
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

def sanitize_name(s: str) -> str:
    """Make a filesystem-safe name."""
    s = str(s)
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_")
    return s if s else "unnamed"



# -----------------------------
# Normalizer (same as training)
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
        spec = MinMaxSpec(
            lo=np.array(d["lo"], dtype=np.float32),
            hi=np.array(d["hi"], dtype=np.float32),
            eps=float(d.get("eps", 1e-12)),
        )
        return ChannelMinMax(spec)


# -----------------------------
# Model (same as training)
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
        nn.init.zeros_(self.head_prof.bias)

    def forward(self, xin: torch.Tensor) -> torch.Tensor:
        h = self.stem(xin)
        for b in self.blocks:
            h = h + b(h)
        return self.head_prof(h)  # (B,6,nz) in normalized space (after xnorm)


def build_input_channels(batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    EXACT channel order used in train_cno_v44_weakform.py (C_in=17):

      0  x
      1  gamma
      2  E
      3  c
      4  q_l (effective = q_l0*s_q)         [kPa]
      5  q_r (effective = q_r0*s_q)         [kPa]
      6  log1p(compliance_profile_eff)      [mm/MN]
      7  K0
      8  Lmax (broadcast)                   [m]
      9  EI_l_eff (broadcast)               [N*m^2]
      10 EI_r_eff (broadcast)
      11 support_indicator (scatter on grid)
      12 log1p(support_comp_scatter_eff)    [mm/MN]
      13 s_q (broadcast)
      14 s_comp (broadcast)
      15 s_EI (broadcast)
      16 beam_alpha (broadcast)
    """
    x = batch["x"]                      # (B,nz)
    in_prof = batch["in_prof"]          # (B,7,nz)
    scalars = batch["scalars"]          # (B,3)
    depths = batch["depths"]            # (B,S)
    comp_si_nom = batch["comp_si"]      # (B,S) SI (m/N)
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

    # -------------------------
    # q(z) effective shaping
    # -------------------------
    # Keep the original global scaling s_q, and additionally let beam_alpha
    # (theta_03) act as a *shape* modifier for q(z) along depth.
    #
    # Rationale (matching the matrix-based hybrid script): in many field tables
    # the magnitude of q is less uncertain than its depth-wise distribution.
    # A simple exponential tilt (mean-normalized) gives enough flexibility
    # without collapsing into a pure scale factor.
    #
    # NOTE: This keeps the channel order unchanged; we only replace the
    # effective q_l/q_r values that feed the network.
    x_mid = (x - 0.5)  # (B,nz)
    tilt = torch.exp(beam_alpha * x_mid)  # (B,nz)
    tilt = tilt / (torch.mean(tilt, dim=1, keepdim=True) + 1e-12)
    ql = in_prof[:, 4] * s_q * tilt
    qr = in_prof[:, 5] * s_q * tilt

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
# Excel parsing helpers
# -----------------------------
def _col_prefix_exists(cols: List[str], prefix: str) -> bool:
    return any(c.startswith(prefix) for c in cols)

def _extract_profile(df_row: pd.Series, prefix_candidates: List[str], nz: int, *, required: bool = True, fill_value: float = 0.0) -> np.ndarray:
    """
    Extract a 1D profile from columns like <prefix>_000.._<nz-1>.
    Returns float32 array (nz,).
    """
    for pref in prefix_candidates:
        if any(str(c).startswith(pref) for c in df_row.index):
            vals = []
            for i in range(nz):
                key = f"{pref}{i:03d}"
                if key not in df_row.index:
                    if required:
                        raise KeyError(f"Missing column: {key}")
                    else:
                        return (np.ones((nz,), dtype=np.float32) * np.float32(fill_value))
                vals.append(df_row[key])
            arr = np.array(vals, dtype=np.float32)
            # allow NaNs -> fill with nearest / 0; but for our EvalAll should be complete
            if np.isnan(arr).any():
                # simple forward/back fill then 0
                s = pd.Series(arr)
                s = s.fillna(method="ffill").fillna(method="bfill").fillna(0.0)
                arr = s.to_numpy(dtype=np.float32)
            return arr
    if required:
        raise KeyError(f"None of prefixes found: {prefix_candidates}")
    return (np.ones((nz,), dtype=np.float32) * np.float32(fill_value))

def _infer_nz(cols: List[str]) -> int:
    xs = [c for c in cols if re.match(r"^x_\d{3}$", c)]
    if xs:
        return len(xs)
    # fallback: detect from out_wl
    ow = [c for c in cols if re.match(r"^out_wl_mm_\d{3}$", c)]
    if ow:
        return len(ow)
    raise ValueError("Cannot infer nz: missing x_### or out_wl_mm_### columns.")

def _infer_max_sup(cols: List[str]) -> int:
    m = 0
    for c in cols:
        mm = re.match(r"^mask_sup_(\d{2})$", c)
        if mm:
            m = max(m, int(mm.group(1)) + 1)
    return max(m, 0)

def _get_case_id(row: pd.Series) -> str:
    for k in ["case_id", "gid", "project_id"]:
        if k in row.index and pd.notna(row[k]):
            return str(row[k])
    return "unknown"

def _get_stage_name(row: pd.Series) -> str:
    for k in ["stage_name", "stage"]:
        if k in row.index and pd.notna(row[k]):
            return str(row[k])
    return "stage"

def _is_industrial_df(df: pd.DataFrame) -> bool:
    cols = set(map(str, df.columns))
    return ("system_type" in cols) or ("drift_ratio_pct" in cols) or ("base_shear_kN" in cols)

def _safe_float(x, default=np.nan) -> float:
    try:
        if pd.isna(x):
            return float(default)
        return float(x)
    except Exception:
        return float(default)

def _choose_valid_walls_np(
    wl_true_mm: np.ndarray,
    wr_true_mm: np.ndarray,
    *,
    wall_use: str,
    ratio_min: float,
    abs_min_mm: float,
) -> Tuple[bool, bool, float, float, str]:
    """
    Decide which wall observations to use for calibration based on observed amplitudes.

    wall_use: {"auto","both","left","right"}
    Returns:
      use_left, use_right, amp_left_mm, amp_right_mm, effective_mode
    effective_mode in {"left","right","both","none"}.
    """
    def _amp(a: np.ndarray) -> float:
        a = np.asarray(a, dtype=float).ravel()
        a = a[np.isfinite(a)]
        return float(np.max(np.abs(a))) if a.size else 0.0

    amp_l = _amp(wl_true_mm)
    amp_r = _amp(wr_true_mm)

    # explicit override
    if wall_use in ("both", "left", "right"):
        eff = wall_use
        return (eff in ("both", "left")), (eff in ("both", "right")), amp_l, amp_r, eff

    if wall_use != "auto":
        return True, True, amp_l, amp_r, "both"

    # auto mode
    max_amp = max(amp_l, amp_r)
    if max_amp < float(abs_min_mm):
        return False, False, amp_l, amp_r, "none"

    use_l = amp_l >= max(float(abs_min_mm), float(ratio_min) * amp_r)
    use_r = amp_r >= max(float(abs_min_mm), float(ratio_min) * amp_l)

    if (not use_l) and (not use_r):
        if amp_l >= amp_r:
            use_l = True
        else:
            use_r = True

    eff = "both" if (use_l and use_r) else ("left" if use_l else ("right" if use_r else "none"))
    return use_l, use_r, amp_l, amp_r, eff




def parse_evalall_row(row: pd.Series, cols: List[str], nz: int, max_sup: int, *, domain: str = "retaining", industrial_EI_split: float = 2.0, industrial_theta2_mode: str = "from_secant", theta_clip: float = 3.0) -> Dict[str, np.ndarray]:
    """
    Build the EXACT batch dict keys expected by build_input_channels + decoding.
    """
    # x grid (normalized 0..1)
    x = _extract_profile(row, ["x_"], nz=nz)  # already x_000 .. x_255

    # inputs (7,nz): gamma, E, c, K0, ql, qr, comp_prof
    gamma = _extract_profile(row, ["in_gamma_kN_m3_", "in_gamma_"], nz=nz)
    E = _extract_profile(row, ["in_E_MPa_", "in_E_"], nz=nz)
    c = _extract_profile(row, ["in_c_kPa_", "in_c_"], nz=nz)
    K0 = _extract_profile(row, ["in_K0_", "in_k0_"], nz=nz)
    ql = _extract_profile(row, ["in_q_l_kPa_", "in_ql_kPa_", "in_q_l_"], nz=nz)
    qr = _extract_profile(row, ["in_q_r_kPa_", "in_qr_kPa_", "in_q_r_"], nz=nz)
    comp_prof = _extract_profile(row, ["in_comp_prof_mm_per_MN_", "in_compliance_profile_mm_per_MN_", "in_comp_prof_"], nz=nz)

    in_prof = np.stack([gamma, E, c, K0, ql, qr, comp_prof], axis=0).astype(np.float32)

    # scalars: Lmax, EI_l, EI_r
    Lmax_m = _safe_float(row.get("Lmax_m", np.nan))
    if not np.isfinite(Lmax_m):
        # industrial fallback: use H_m as the vertical extent
        if domain == "industrial":
            H_m = _safe_float(row.get("H_m", np.nan))
            if np.isfinite(H_m) and H_m > 0:
                Lmax_m = float(H_m)
        # retaining fallback: if z_m_pos exists, use max
        if not np.isfinite(Lmax_m):
            try:
                z = _extract_profile(row, ["z_m_pos_"], nz=nz)
                Lmax_m = float(np.nanmax(z))
            except Exception:
                Lmax_m = 1.0

    EI_l = _safe_float(row.get("EI_l_Nm2", np.nan))
    EI_r = _safe_float(row.get("EI_r_Nm2", np.nan))

    if domain == "industrial" and (not np.isfinite(EI_l) or not np.isfinite(EI_r)):
        # industrial fallback: EI_equiv_kN_m2 (whole system) -> per-side EI in N*m^2
        EI_equiv_kN_m2 = _safe_float(row.get("EI_equiv_kN_m2", np.nan))
        if np.isfinite(EI_equiv_kN_m2) and EI_equiv_kN_m2 > 0:
            EI_equiv_Nm2 = float(EI_equiv_kN_m2 * 1000.0)
            split = max(float(industrial_EI_split), 1.0)
            EI_side = EI_equiv_Nm2 / split
            EI_l = EI_side
            EI_r = EI_side

    if not np.isfinite(EI_l): EI_l = 1.0
    if not np.isfinite(EI_r): EI_r = EI_l

    scalars = np.array([Lmax_m, EI_l, EI_r], dtype=np.float32)

    # supports
    depths = np.zeros((max_sup,), dtype=np.float32)
    comp_si = np.zeros((max_sup,), dtype=np.float32)  # m/N
    mask = np.zeros((max_sup,), dtype=np.float32)

    # global fallback compliance (TanWei provides strut_comp_m_per_N)
    comp_global = _safe_float(row.get("strut_comp_m_per_N", np.nan), default=np.nan)

    for i in range(max_sup):
        mk = f"mask_sup_{i:02d}"
        if mk in row.index and pd.notna(row[mk]):
            mask[i] = float(row[mk])
        else:
            mask[i] = 0.0

        # depth: average pos/neg if both available
        dp = row.get(f"support_depth_m_pos_{i:02d}", np.nan)
        dn = row.get(f"support_depth_m_neg_{i:02d}", np.nan)
        if pd.notna(dp) and pd.notna(dn):
            depths[i] = float(0.5 * (abs(dp) + abs(dn)))
        elif pd.notna(dp):
            depths[i] = float(abs(dp))
        elif pd.notna(dn):
            depths[i] = float(abs(dn))
        else:
            depths[i] = 0.0

        # compliance per support
        ck1 = f"comp_m_per_N_{i:02d}"
        ck2 = f"comp_si_m_per_N_{i:02d}"
        if ck1 in row.index and pd.notna(row[ck1]):
            comp_si[i] = float(row[ck1])
        elif ck2 in row.index and pd.notna(row[ck2]):
            comp_si[i] = float(row[ck2])
        elif np.isfinite(comp_global):
            comp_si[i] = float(comp_global)
        else:
            comp_si[i] = 1e-9  # tiny; avoid div0 (will be masked if mask=0)

    # theta init
    th = np.zeros((4,), dtype=np.float32)
    for j in range(4):
        k = f"theta_{j:02d}"
        th[j] = float(row.get(k, 1.0 if j < 3 else 0.0))
    # if theta_.. missing entirely:
    if not np.isfinite(th).all():
        th = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32)

    # industrial: derive per-case stiffness and optionally initialize s_EI (theta_02)
    k_obs_kN_per_mm = np.nan
    alpha_k = np.nan
    EI_eff_kN_m2 = np.nan
    if domain == "industrial":
        top_disp = _safe_float(row.get("top_disp_mm", np.nan))
        base_shear = _safe_float(row.get("base_shear_kN", np.nan))
        k_lat_kN_per_m = _safe_float(row.get("k_lat_kN_per_m", np.nan))
        if np.isfinite(top_disp) and np.isfinite(base_shear) and abs(top_disp) > 1e-9:
            k_obs_kN_per_mm = abs(base_shear) / abs(top_disp)
        if np.isfinite(k_lat_kN_per_m) and k_lat_kN_per_m > 0 and np.isfinite(k_obs_kN_per_mm):
            k_prior_kN_per_mm = k_lat_kN_per_m / 1000.0
            if k_prior_kN_per_mm > 0:
                alpha_k = k_obs_kN_per_mm / k_prior_kN_per_mm
        EI_equiv_kN_m2 = _safe_float(row.get("EI_equiv_kN_m2", np.nan))
        if np.isfinite(EI_equiv_kN_m2) and np.isfinite(alpha_k):
            EI_eff_kN_m2 = float(EI_equiv_kN_m2 * alpha_k)

        if industrial_theta2_mode == "from_secant" and np.isfinite(alpha_k):
            # clip to training-style bounds
            th[2] = float(np.clip(alpha_k, 1e-3, theta_clip))

    # outputs: (6,nz)
    wl = _extract_profile(row, ["out_wl_mm_"], nz=nz)
    wr = _extract_profile(row, ["out_wr_mm_"], nz=nz)
    Ml = _extract_profile(row, ["out_Ml_MNm_"], nz=nz, required=False, fill_value=0.0)
    Mr = _extract_profile(row, ["out_Mr_MNm_"], nz=nz, required=False, fill_value=0.0)
    Vl = _extract_profile(row, ["out_Vl_MN_"], nz=nz, required=False, fill_value=0.0)
    Vr = _extract_profile(row, ["out_Vr_MN_"], nz=nz, required=False, fill_value=0.0)
    out_prof = np.stack([wl, wr, Ml, Mr, Vl, Vr], axis=0).astype(np.float32)

    # optional: Ns observations (vector)
    Ns_obs = np.full((max_sup,), np.nan, dtype=np.float32)
    for i in range(max_sup):
        k = f"Ns_MN_{i:02d}"
        if k in row.index and pd.notna(row[k]):
            Ns_obs[i] = float(row[k])

    meta = dict(
        gid=_safe_float(row.get("gid", np.nan)),
        case_id=_get_case_id(row),
        stage_name=_get_stage_name(row),
        excav_depth_m=_safe_float(row.get("excav_depth_m", np.nan)),
        drift_ratio_pct=_safe_float(row.get("drift_ratio_pct", np.nan)),
        H_m=_safe_float(row.get("H_m", np.nan)),
        k_lat_kN_per_m=_safe_float(row.get("k_lat_kN_per_m", np.nan)),
        k_obs_kN_per_mm=float(k_obs_kN_per_mm) if np.isfinite(k_obs_kN_per_mm) else np.nan,
        alpha_k=float(alpha_k) if np.isfinite(alpha_k) else np.nan,
        EI_equiv_kN_m2=_safe_float(row.get("EI_equiv_kN_m2", np.nan)),
        EI_eff_kN_m2=float(EI_eff_kN_m2) if np.isfinite(EI_eff_kN_m2) else np.nan,
        profile_available=int(row.get("profile_available", 1)) if "profile_available" in row.index else 1,
    )

    return dict(
        x=x,
        in_prof=in_prof,
        depths=depths,
        comp_si=comp_si,
        mask_sup=mask,
        scalars=scalars,
        out_prof=out_prof,
        theta0=th,
        Ns_obs=Ns_obs,
        meta=meta,
    )


# -----------------------------
# Calibration core
# -----------------------------
@torch.no_grad()
def forward_predict(
    model: nn.Module,
    xnorm: ChannelMinMax,
    ynorm: ChannelMinMax,
    sample: Dict[str, np.ndarray],
    theta: np.ndarray,
    device: torch.device,
    amp: str = "no",
) -> np.ndarray:
    """
    Return y_pred (6,nz) in ML units (mm, MN*m, MN).
    """
    B = 1
    x = torch.tensor(sample["x"][None, :], device=device, dtype=torch.float32)
    in_prof = torch.tensor(sample["in_prof"][None, :, :], device=device, dtype=torch.float32)
    depths = torch.tensor(sample["depths"][None, :], device=device, dtype=torch.float32)
    comp_si = torch.tensor(sample["comp_si"][None, :], device=device, dtype=torch.float32)
    mask_sup = torch.tensor(sample["mask_sup"][None, :], device=device, dtype=torch.float32)
    scalars = torch.tensor(sample["scalars"][None, :], device=device, dtype=torch.float32)
    th = torch.tensor(theta[None, :], device=device, dtype=torch.float32)

    batch = dict(x=x, in_prof=in_prof, depths=depths, comp_si=comp_si, mask_sup=mask_sup, scalars=scalars, theta=th)
    xin = build_input_channels(batch)
    xin_n = xnorm.encode(xin)

    use_amp = (amp != "no") and (device.type == "cuda")
    amp_dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    if use_amp:
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            y_pred_n = model(xin_n)
    else:
        y_pred_n = model(xin_n)

    y_pred = ynorm.decode(y_pred_n.float())
    return y_pred[0].detach().cpu().numpy().astype(np.float32)


def forward_predict_batch(
    model: nn.Module,
    xnorm: ChannelMinMax,
    ynorm: ChannelMinMax,
    sample: Dict[str, np.ndarray],
    thetas: np.ndarray,
    device: torch.device,
    amp: str = "no",
) -> np.ndarray:
    """Vectorized forward for a batch of theta candidates.

    Args:
        thetas: (B,4)
    Returns:
        y_pred: (B,6,nz) in ML units (mm, MN*m, MN).
    """
    thetas = np.asarray(thetas, dtype=np.float32)
    if thetas.ndim == 1:
        thetas = thetas[None, :]
    B = int(thetas.shape[0])
    nz = int(sample["x"].shape[0])
    S = int(sample["depths"].shape[0])

    # Tile sample to batch
    x = torch.tensor(np.tile(sample["x"][None, :], (B, 1)), device=device, dtype=torch.float32)
    in_prof = torch.tensor(np.tile(sample["in_prof"][None, :, :], (B, 1, 1)), device=device, dtype=torch.float32)
    depths = torch.tensor(np.tile(sample["depths"][None, :], (B, 1)), device=device, dtype=torch.float32)
    comp_si = torch.tensor(np.tile(sample["comp_si"][None, :], (B, 1)), device=device, dtype=torch.float32)
    mask_sup = torch.tensor(np.tile(sample["mask_sup"][None, :], (B, 1)), device=device, dtype=torch.float32)
    scalars = torch.tensor(np.tile(sample["scalars"][None, :], (B, 1)), device=device, dtype=torch.float32)
    th = torch.tensor(thetas, device=device, dtype=torch.float32)

    batch = dict(x=x, in_prof=in_prof, depths=depths, comp_si=comp_si, mask_sup=mask_sup, scalars=scalars, theta=th)
    xin = build_input_channels(batch)
    xin_n = xnorm.encode(xin)

    use_amp = (amp != "no") and (device.type == "cuda")
    amp_dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    if use_amp:
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            y_pred_n = model(xin_n)
    else:
        y_pred_n = model(xin_n)

    y_pred = ynorm.decode(y_pred_n.float())
    return y_pred.detach().cpu().numpy().astype(np.float32)


def best_sign_offset_fit_rmse_mm(
    pred_mm: np.ndarray,
    obs_mm: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit sign (+/-) and constant offset to minimize RMSE.

    Vectorized over candidates.

    Args:
        pred_mm: (B,M) or (M,)
        obs_mm:  (M,)
    Returns:
        rmse: (B,)
        sign: (B,) in {+1,-1}
        offset_mm: (B,)
    """
    obs = np.asarray(obs_mm, dtype=np.float32).ravel()
    pred = np.asarray(pred_mm, dtype=np.float32)
    if pred.ndim == 1:
        pred = pred[None, :]
    # mask NaNs
    m = np.isfinite(obs)
    if pred.shape[1] != obs.shape[0]:
        raise ValueError(f"pred shape {pred.shape} not compatible with obs {obs.shape}")
    if m.sum() == 0:
        B = pred.shape[0]
        return np.full((B,), np.nan, np.float32), np.ones((B,), np.float32), np.zeros((B,), np.float32)

    obs_m = obs[m][None, :]  # (1,Mv)
    pred_m = pred[:, m]      # (B,Mv)

    # sign = +1
    r1 = obs_m - pred_m
    b1 = np.mean(r1, axis=1)
    e1 = (pred_m + b1[:, None]) - obs_m
    rmse1 = np.sqrt(np.mean(e1 * e1, axis=1))

    # sign = -1
    r2 = obs_m + pred_m
    b2 = np.mean(r2, axis=1)
    e2 = (-pred_m + b2[:, None]) - obs_m
    rmse2 = np.sqrt(np.mean(e2 * e2, axis=1))

    pick = rmse2 < rmse1
    rmse = np.where(pick, rmse2, rmse1).astype(np.float32)
    sign = np.where(pick, -1.0, 1.0).astype(np.float32)
    offset = np.where(pick, b2, b1).astype(np.float32)
    return rmse, sign, offset


def _theta_bounds_default() -> Tuple[np.ndarray, np.ndarray]:
    """Default wide bounds for (s_q, s_comp, s_EI, alpha)."""
    lo = np.array([1e-3, 1e-6, 1e-4, -25.0], dtype=np.float32)
    hi = np.array([1e3,  1e6,  1e3,  25.0], dtype=np.float32)
    return lo, hi


def _theta_to_t(theta: np.ndarray) -> np.ndarray:
    theta = np.asarray(theta, dtype=np.float32)
    t = theta.copy()
    t[..., 0:3] = np.log(np.clip(t[..., 0:3], 1e-30, None))
    return t


def _t_to_theta(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=np.float32)
    theta = t.copy()
    theta[..., 0:3] = np.exp(theta[..., 0:3])
    return theta


def _sample_thetas(n: int, lo: np.ndarray, hi: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Log-uniform for positive params, uniform for alpha."""
    lo = np.asarray(lo, np.float32); hi = np.asarray(hi, np.float32)
    # in transformed space
    t_lo = _theta_to_t(lo)
    t_hi = _theta_to_t(hi)
    u = rng.rand(int(n), 4).astype(np.float32)
    t = t_lo[None, :] + u * (t_hi[None, :] - t_lo[None, :])
    return _t_to_theta(t)


def calibrate_one_de(
    model: nn.Module,
    xnorm: ChannelMinMax,
    ynorm: ChannelMinMax,
    sample: Dict[str, np.ndarray],
    y_true: np.ndarray,
    use_left: bool,
    use_right: bool,
    sensor_idx: np.ndarray,
    device: torch.device,
    n_init: int,
    n_refine: int,
    prior_w: float,
    lo: np.ndarray,
    hi: np.ndarray,
    seed: int,
    amp: str = "no",
    popsize: int = 48,
    F_mut: float = 0.6,
    CR: float = 0.7,
) -> Dict[str, Any]:
    """DE calibration in (log s_q, log s_comp, log s_EI, alpha) space."""
    rng = np.random.RandomState(seed)

    theta0 = sample["theta0"].astype(np.float32)
    lo = np.asarray(lo, np.float32); hi = np.asarray(hi, np.float32)

    # build obs vector (mm) on selected sensors
    wl_obs = y_true[0]
    wr_obs = y_true[1]
    obs_parts = []
    if use_left:
        obs_parts.append(wl_obs[sensor_idx])
    if use_right:
        obs_parts.append(wr_obs[sensor_idx])
    if len(obs_parts) == 0:
        return dict(theta=theta0, rmse_fit=np.nan, sign=1.0, offset_mm=0.0, evals=0)
    obs_vec = np.concatenate(obs_parts, axis=0).astype(np.float32)
    obs_m = np.isfinite(obs_vec)
    if obs_m.sum() == 0:
        return dict(theta=theta0, rmse_fit=np.nan, sign=1.0, offset_mm=0.0, evals=0)
    obs_vec = obs_vec  # keep NaNs for mask in best_sign_offset_fit

    # objective
    t0 = _theta_to_t(theta0)
    t_lo = _theta_to_t(lo)
    t_hi = _theta_to_t(hi)

    def eval_thetas(thetas: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # y_pred: (B,6,nz)
        y_pred = forward_predict_batch(model, xnorm, ynorm, sample, thetas, device=device, amp=amp)
        wl = y_pred[:, 0, :]
        wr = y_pred[:, 1, :]
        pred_parts = []
        if use_left:
            pred_parts.append(wl[:, sensor_idx])
        if use_right:
            pred_parts.append(wr[:, sensor_idx])
        pred_vec = np.concatenate(pred_parts, axis=1).astype(np.float32)
        rmse, sgn, off = best_sign_offset_fit_rmse_mm(pred_vec, obs_vec)

        if prior_w > 0:
            tt = _theta_to_t(thetas)
            pen = np.sum((tt - t0[None, :]) ** 2, axis=1).astype(np.float32)
            rmse = rmse + float(prior_w) * pen
        return rmse, sgn, off

    # 1) random search
    n_init = int(max(n_init, popsize))
    cand = _sample_thetas(n_init, lo, hi, rng)
    best_rmse = np.inf
    best_theta = theta0.copy()
    best_sign = 1.0
    best_off = 0.0
    evals = 0

    bs = 128
    for i0 in range(0, n_init, bs):
        thb = cand[i0:i0+bs]
        rmse_b, sgn_b, off_b = eval_thetas(thb)
        evals += int(thb.shape[0])
        j = int(np.nanargmin(rmse_b))
        if float(rmse_b[j]) < float(best_rmse):
            best_rmse = float(rmse_b[j])
            best_theta = thb[j].copy()
            best_sign = float(sgn_b[j])
            best_off = float(off_b[j])

    # 2) DE refine around the whole box (robust) seeded with best
    popN = int(max(12, popsize))
    pop = _sample_thetas(popN, lo, hi, rng)
    pop[0] = best_theta.copy()
    pop_rmse, pop_sgn, pop_off = eval_thetas(pop)
    evals += int(popN)

    t_pop = _theta_to_t(pop)
    for _g in range(int(n_refine)):
        for i in range(popN):
            idxs = list(range(popN))
            idxs.remove(i)
            a, b, c = rng.choice(idxs, size=3, replace=False)
            mutant = t_pop[a] + float(F_mut) * (t_pop[b] - t_pop[c])
            cross = rng.rand(4) < float(CR)
            if not np.any(cross):
                cross[rng.randint(0,4)] = True
            trial = np.where(cross, mutant, t_pop[i])
            trial = np.minimum(np.maximum(trial, t_lo), t_hi)
            th_trial = _t_to_theta(trial[None, :])
            rmse_t, sgn_t, off_t = eval_thetas(th_trial)
            evals += 1
            if float(rmse_t[0]) < float(pop_rmse[i]):
                t_pop[i] = trial
                pop_rmse[i] = float(rmse_t[0])
                pop_sgn[i] = float(sgn_t[0])
                pop_off[i] = float(off_t[0])

        j = int(np.nanargmin(pop_rmse))
        if float(pop_rmse[j]) < float(best_rmse):
            best_rmse = float(pop_rmse[j])
            best_theta = _t_to_theta(t_pop[j]).copy()
            best_sign = float(pop_sgn[j])
            best_off = float(pop_off[j])

    return dict(theta=best_theta, rmse_fit=float(best_rmse), sign=float(best_sign), offset_mm=float(best_off), evals=int(evals))


def select_sensor_indices(
    Lmax_m: float,
    nz: int,
    depths: np.ndarray,
    mask_sup: np.ndarray,
    K: int,
    strategy: str = "support_plus_uniform",
) -> np.ndarray:
    """
    Return unique indices in [0,nz-1].
    """
    idxs: List[int] = []
    if strategy in ("support_plus_uniform", "support_only"):
        for d, m in zip(depths.tolist(), mask_sup.tolist()):
            if m > 0.5 and np.isfinite(d):
                i = int(np.clip(np.round((d / max(Lmax_m, 1e-9)) * (nz - 1)), 0, nz - 1))
                idxs.append(i)
    # unique preserve order
    seen = set()
    uniq = []
    for i in idxs:
        if i not in seen:
            uniq.append(i); seen.add(i)

    if strategy == "support_only":
        return np.array(uniq[:K], dtype=np.int64)

    # fill with uniform indices
    if len(uniq) < K:
        cand = np.linspace(0, nz - 1, K + 2)[1:-1]
        cand = np.unique(np.round(cand).astype(np.int64)).tolist()
        for i in cand:
            if len(uniq) >= K:
                break
            if int(i) not in seen:
                uniq.append(int(i)); seen.add(int(i))

    if len(uniq) == 0:
        # fallback: a few uniform points
        cand = np.linspace(0, nz - 1, K + 2)[1:-1]
        uniq = np.unique(np.round(cand).astype(np.int64)).tolist()

    return np.array(uniq[:K], dtype=np.int64)


def derive_Ns_MN(
    wl_mm: np.ndarray,
    wr_mm: np.ndarray,
    depths_m: np.ndarray,
    comp_si_m_per_N: np.ndarray,
    mask_sup: np.ndarray,
    Lmax_m: float,
    s_comp: float,
) -> np.ndarray:
    """
    Ns_N = delta_m / comp_si_eff ; comp_si_eff = comp_si_nom*s_comp. Return MN.
    """
    nz = wl_mm.shape[0]
    Ns_MN = np.full_like(depths_m, np.nan, dtype=np.float32)
    for i, (d, comp, m) in enumerate(zip(depths_m, comp_si_m_per_N, mask_sup)):
        if m <= 0.5:
            continue
        # nearest grid sample (consistent with input scattering); good enough for metrics
        idx = int(np.clip(np.round((d / max(Lmax_m, 1e-9)) * (nz - 1)), 0, nz - 1))
        delta_m = (wr_mm[idx] - wl_mm[idx]) * 1e-3
        comp_eff = max(comp * float(s_comp), 1e-12)  # m/N
        Ns_N = delta_m / comp_eff
        Ns_MN[i] = float(Ns_N / 1e6)
    return Ns_MN


def calibrate_one(
    model: nn.Module,
    xnorm: ChannelMinMax,
    ynorm: ChannelMinMax,
    sample: Dict[str, np.ndarray],
    device: torch.device,
    K: int,
    steps: int,
    lr: float,
    prior_w: float,
    theta_clip: float,
    sensor_strategy: str,
    amp: str,
    one_sided: str,
    wall_ratio_min: float,
    wall_abs_min_mm: float,
    optimizer: str = "de",
    de_n_init: int = 600,
    de_pop: int = 64,
    de_gen: int = 80,
    de_F: float = 0.8,
    de_CR: float = 0.9,
    bounds_sq: Tuple[float, float] = (1e-3, 1e3),
    bounds_scomp: Tuple[float, float] = (1e-6, 1e5),
    bounds_sEI: Tuple[float, float] = (1e-3, 1e3),
    bounds_alpha: Tuple[float, float] = (-25.0, 25.0),
    seed: int = 1234,
) -> Dict:
    """
    Calibrate theta on a single case.

    optimizer:
      - "de": Differential Evolution with discrete sign/offset alignment in the objective
      - "adam": legacy gradient-based calibration (kept for backward compatibility)

    Returns dict with metrics + arrays for saving.
    """
    model.eval()

    y_true = sample["out_prof"]  # (6,nz)
    nz = y_true.shape[1]
    theta0 = sample["theta0"].astype(np.float32)

    # --- auto skip invalid wall observations (very small amplitude compared to the other wall) ---
    wl_true_full = y_true[0]
    wr_true_full = y_true[1]
    use_left, use_right, ampL_mm, ampR_mm, eff_mode = _choose_valid_walls_np(
        wl_true_full, wr_true_full,
        wall_use=str(one_sided),
        ratio_min=float(wall_ratio_min),
        abs_min_mm=float(wall_abs_min_mm),
    )

    # sensor indices
    Lmax_m = float(sample["scalars"][0])
    idx = select_sensor_indices(Lmax_m=Lmax_m, nz=nz, depths=sample["depths"], mask_sup=sample["mask_sup"], K=K, strategy=sensor_strategy)

    # baseline
    y_pre = forward_predict(model, xnorm, ynorm, sample, theta0, device=device, amp=amp)

    # --- sign/offset alignment on the chosen sensor points (for both reporting and DE objective) ---
    wl_true = y_true[0].astype(np.float32)
    wr_true = y_true[1].astype(np.float32)
    wl_pre = y_pre[0].astype(np.float32)
    wr_pre = y_pre[1].astype(np.float32)

    def _stack_fit_vec(wl_p: np.ndarray, wr_p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if eff_mode == "none":
            return np.zeros((0,), np.float32), np.zeros((0,), np.float32)
        if eff_mode == "left":
            return wl_p[idx], wl_true[idx]
        if eff_mode == "right":
            return wr_p[idx], wr_true[idx]
        pred_vec = np.concatenate([wl_p[idx], wr_p[idx]], axis=0)
        obs_vec = np.concatenate([wl_true[idx], wr_true[idx]], axis=0)
        return pred_vec, obs_vec

    pre_pred_vec, pre_obs_vec = _stack_fit_vec(wl_pre, wr_pre)
    rmse_fit_pre_mm, fit_sign_pre, fit_offset_pre_mm = best_sign_offset_fit(pre_pred_vec, pre_obs_vec)

    # choose optimizer
    optimizer = str(optimizer).lower().strip()
    if optimizer == "de":
        de_res = calibrate_one_de(
            model=model,
            xnorm=xnorm,
            ynorm=ynorm,
            sample=sample,
            theta0=theta0,
            wl_true_mm=wl_true,
            wr_true_mm=wr_true,
            idx=idx,
            wall_mode=eff_mode,
            bounds_sq=bounds_sq,
            bounds_scomp=bounds_scomp,
            bounds_sei=bounds_sei,
            bounds_alpha=bounds_alpha,
            prior_w=float(prior_w),
            n_init=int(de_n_init),
            pop=int(de_pop),
            gen=int(de_gen),
            Fmut=float(de_F),
            CR=float(de_CR),
            seed=int(de_seed) if de_seed is not None else None,
            device=device,
            amp=amp,
        )
        theta_star = de_res["theta"].astype(np.float32)
        fit_sign_post = int(de_res["fit_sign"])
        fit_offset_post_mm = float(de_res["fit_offset_mm"])
        rmse_fit_post_mm = float(de_res["rmse_fit_mm"])
        n_evals = int(de_res.get("n_evals", 0))
    else:
        # ---- legacy gradient-based calibration (kept for backward compatibility) ----
        x = torch.tensor(sample["x"][None, :], device=device, dtype=torch.float32)
        in_prof = torch.tensor(sample["in_prof"][None, :, :], device=device, dtype=torch.float32)
        depths = torch.tensor(sample["depths"][None, :], device=device, dtype=torch.float32)
        comp_si = torch.tensor(sample["comp_si"][None, :], device=device, dtype=torch.float32)
        mask_sup = torch.tensor(sample["mask_sup"][None, :], device=device, dtype=torch.float32)
        scalars = torch.tensor(sample["scalars"][None, :], device=device, dtype=torch.float32)
        y_true_t = torch.tensor(y_true[None, :, :], device=device, dtype=torch.float32)
        idx_t = torch.tensor(idx, device=device, dtype=torch.long)

        th0 = torch.tensor(theta0[None, :], device=device, dtype=torch.float32)
        theta = torch.nn.Parameter(th0.clone())

        opt = torch.optim.Adam([theta], lr=lr)

        use_amp = (amp != "no") and (device.type == "cuda")
        amp_dtype = torch.bfloat16 if amp == "bf16" else torch.float16

        for _ in range(int(steps)):
            opt.zero_grad(set_to_none=True)

            batch = dict(x=x, in_prof=in_prof, depths=depths, comp_si=comp_si, mask_sup=mask_sup, scalars=scalars, theta=theta)
            xin = build_input_channels(batch)
            xin_n = xnorm.encode(xin)

            if use_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    y_pred_n = model(xin_n)
            else:
                y_pred_n = model(xin_n)

            y_pred = ynorm.decode(y_pred_n.float())  # (1,6,nz)

            # sensor loss on wl/wr (mm) at selected indices
            wl_p = y_pred[:, 0, :].index_select(1, idx_t)
            wr_p = y_pred[:, 1, :].index_select(1, idx_t)
            wl_t = y_true_t[:, 0, :].index_select(1, idx_t)
            wr_t = y_true_t[:, 1, :].index_select(1, idx_t)

            if eff_mode == "none":
                data_loss = torch.tensor(0.0, device=device)
            elif eff_mode == "left":
                data_loss = F.mse_loss(wl_p, wl_t)
            elif eff_mode == "right":
                data_loss = F.mse_loss(wr_p, wr_t)
            else:
                data_loss = 0.5 * (F.mse_loss(wl_p, wl_t) + F.mse_loss(wr_p, wr_t))

            prior = prior_w * torch.sum((theta - th0) ** 2)

            loss = data_loss + prior
            loss.backward()
            opt.step()

            # projection/clamp (match physical sense: first 3 scales positive)
            with torch.no_grad():
                theta[:, 0:3].clamp_(min=1e-3, max=float(theta_clip))
                theta[:, 3].clamp_(min=-float(theta_clip), max=float(theta_clip))

        theta_star = theta.detach().cpu().numpy()[0].astype(np.float32)
        # aligned fit for reporting
        y_tmp = forward_predict(model, xnorm, ynorm, sample, theta_star, device=device, amp=amp)
        post_pred_vec, post_obs_vec = _stack_fit_vec(y_tmp[0], y_tmp[1])
        rmse_fit_post_mm, fit_sign_post, fit_offset_post_mm = best_sign_offset_fit(post_pred_vec, post_obs_vec)
        n_evals = int(steps)
    y_post = forward_predict(model, xnorm, ynorm, sample, theta_star, device=device, amp=amp)

    # metrics on full profiles (wl/wr only for main report)
    def _rmse(a, b):
        a = np.asarray(a, float).ravel()
        b = np.asarray(b, float).ravel()
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() == 0:
            return float("nan")
        return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))

    def _mae(a, b):
        a = np.asarray(a, float).ravel()
        b = np.asarray(b, float).ravel()
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() == 0:
            return float("nan")
        return float(np.mean(np.abs(a[m] - b[m])))

    wl_true = y_true[0].astype(np.float32)
    wr_true = y_true[1].astype(np.float32)
    wl_pre, wr_pre = y_pre[0].astype(np.float32), y_pre[1].astype(np.float32)
    wl_post, wr_post = y_post[0].astype(np.float32), y_post[1].astype(np.float32)

    # apply fitted (sign,offset) for profile-level reporting
    wl_pre_fit = fit_sign_pre * wl_pre + fit_offset_pre_mm
    wr_pre_fit = fit_sign_pre * wr_pre + fit_offset_pre_mm
    wl_post_fit = fit_sign_post * wl_post + fit_offset_post_mm
    wr_post_fit = fit_sign_post * wr_post + fit_offset_post_mm

    # derived strut forces (apply sign alignment; offset doesn't affect force)
    Ns_pre = derive_Ns_MN(
        fit_sign_pre * wl_pre,
        fit_sign_pre * wr_pre,
        sample["depths"],
        sample["comp_si"],
        sample["mask_sup"],
        Lmax_m,
        s_comp=float(theta0[1]),
    )
    Ns_post = derive_Ns_MN(
        fit_sign_post * wl_post,
        fit_sign_post * wr_post,
        sample["depths"],
        sample["comp_si"],
        sample["mask_sup"],
        Lmax_m,
        s_comp=float(theta_star[1]),
    )
    Ns_obs = sample.get("Ns_obs", None)

    Ns_mae_pre = np.nan
    Ns_mae_post = np.nan
    Ns_mape_pre = np.nan
    Ns_mape_post = np.nan
    if Ns_obs is not None and np.isfinite(Ns_obs).any():
        m = np.isfinite(Ns_obs) & (sample["mask_sup"] > 0.5)
        if m.any():
            Ns_mae_pre = float(np.mean(np.abs(Ns_pre[m] - Ns_obs[m])))
            Ns_mae_post = float(np.mean(np.abs(Ns_post[m] - Ns_obs[m])))
            denom = np.clip(np.abs(Ns_obs[m]), 1e-6, None)
            Ns_mape_pre = float(np.mean(np.abs(Ns_pre[m] - Ns_obs[m]) / denom) * 100.0)
            Ns_mape_post = float(np.mean(np.abs(Ns_post[m] - Ns_obs[m]) / denom) * 100.0)

    return dict(
        theta0=theta0,
        theta=theta_star,
        sensor_idx=idx,
        use_left=bool(use_left),
        use_right=bool(use_right),
        amp_left_mm=float(ampL_mm),
        amp_right_mm=float(ampR_mm),
        wall_mode=str(eff_mode),
        optimizer=str(optimizer),
        n_evals=int(n_evals),
        rmse_fit_pre_mm=float(rmse_fit_pre_mm),
        rmse_fit_post_mm=float(rmse_fit_post_mm),
        fit_sign_pre=float(fit_sign_pre),
        fit_offset_pre_mm=float(fit_offset_pre_mm),
        fit_sign_post=float(fit_sign_post),
        fit_offset_post_mm=float(fit_offset_post_mm),
        wl_rmse_pre_mm=(_rmse(wl_pre_fit, wl_true) if use_left else float("nan")),
        wl_rmse_post_mm=(_rmse(wl_post_fit, wl_true) if use_left else float("nan")),
        wr_rmse_pre_mm=(_rmse(wr_pre_fit, wr_true) if use_right else float("nan")),
        wr_rmse_post_mm=(_rmse(wr_post_fit, wr_true) if use_right else float("nan")),
        wl_mae_pre_mm=(_mae(wl_pre_fit, wl_true) if use_left else float("nan")),
        wl_mae_post_mm=(_mae(wl_post_fit, wl_true) if use_left else float("nan")),
        wr_mae_pre_mm=(_mae(wr_pre_fit, wr_true) if use_right else float("nan")),
        wr_mae_post_mm=(_mae(wr_post_fit, wr_true) if use_right else float("nan")),
        wl_maxerr_pre_mm=(float(np.nanmax(np.abs(wl_pre_fit - wl_true))) if use_left else float("nan")),
        wl_maxerr_post_mm=(float(np.nanmax(np.abs(wl_post_fit - wl_true))) if use_left else float("nan")),
        wr_maxerr_pre_mm=(float(np.nanmax(np.abs(wr_pre_fit - wr_true))) if use_right else float("nan")),
        wr_maxerr_post_mm=(float(np.nanmax(np.abs(wr_post_fit - wr_true))) if use_right else float("nan")),
        diag_q_absmax_kPa=float(np.nanmax(np.abs(np.r_[sample["in_prof"][4], sample["in_prof"][5]]))),
        diag_pred_amp_pre_mm=float(np.nanmax(np.abs(np.r_[wl_pre_fit, wr_pre_fit]))),
        diag_pred_amp_post_mm=float(np.nanmax(np.abs(np.r_[wl_post_fit, wr_post_fit]))),
        Ns_mae_pre_MN=Ns_mae_pre,
        Ns_mae_post_MN=Ns_mae_post,
        Ns_mape_pre_pct=Ns_mape_pre,
        Ns_mape_post_pct=Ns_mape_post,
        y_pre=y_pre,
        y_post=y_post,
        Ns_pre=Ns_pre,
        Ns_post=Ns_post,
    )


# -----------------------------
# Reporting / directory naming
# -----------------------------
def infer_runs_root(ckpt_path: Path) -> Path:
    """
    ckpt_path: .../runs/<run_name>/best.pt
    """
    p = ckpt_path.resolve()
    if p.parent.name == "runs":
        return p.parent
    # typical: runs/<run_name>/best.pt -> parent.parent is runs
    if p.parent.parent.name == "runs":
        return p.parent.parent
    return p.parent.parent  # best effort

def infer_run_name(ckpt_path: Path) -> str:
    return ckpt_path.parent.name

def infer_report_run_name(run_name: str, domain: str) -> str:
    if domain == "industrial":
        if run_name.startswith("retaining_"):
            return "industrial_v44_from_retaining"
        return run_name
    return run_name

def make_out_dir(
    runs_root: Path,
    run_name: str,
    domain: str,
    protocol: str,
    K: int,
    steps: int,
    lr: float,
    prior_w: float,
) -> Path:
    if domain == "industrial":
        base = runs_root / "_report_overall"
    else:
        base = runs_root / "_report_retaining"

    report_run = infer_report_run_name(run_name, domain)
    tag = f"field_calib_{protocol}_K{K}_S{steps}_lr{lr:g}_pw{prior_w:g}"
    return base / report_run / tag

def update_index_csv(runs_root: Path, out_dir: Path, ckpt: Path, domain: str, n_cases: int):
    # Write index next to outputs (avoid scattering files in runs_root)
    idx_path = out_dir / "crossdomain_report_index.csv"
    row = dict(
        time=time.strftime("%Y-%m-%d %H:%M:%S"),
        domain=domain,
        ckpt=str(ckpt),
        out_dir=str(out_dir),
        n_cases=int(n_cases),
    )
    if idx_path.exists():
        df = pd.read_csv(idx_path)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(idx_path, index=False)


# -----------------------------
# Industrial ckpt inference (best effort)
# -----------------------------
def infer_industrial_ckpt_and_norm(ret_ckpt: Path, user_ind_ckpt: str, user_ind_norm: str) -> Tuple[Optional[Path], Optional[Path]]:
    if user_ind_ckpt:
        ck = Path(user_ind_ckpt)
        nm = Path(user_ind_norm) if user_ind_norm else (ck.parent / "norm.json")
        return ck, nm
    runs_root = infer_runs_root(ret_ckpt)
    ret_run = infer_run_name(ret_ckpt)

    candidates = [
        runs_root / "industrial_v44_from_retaining" / "best.pt",
        runs_root / f"industrial_v44_from_{ret_run}" / "best.pt",
        runs_root / f"industrial_from_{ret_run}" / "best.pt",
        runs_root / ret_run.replace("retaining_", "industrial_") / "best.pt",
    ]
    for c in candidates:
        if c.exists():
            nm = c.parent / "norm.json"
            if nm.exists():
                return c, nm
            return c, None
    return None, None

# -----------------------------
# CKPT / norm loader
# -----------------------------
def load_norm(norm_json: Path) -> Tuple[ChannelMinMax, ChannelMinMax]:
    with open(norm_json, "r", encoding="utf-8") as f:
        nd = json.load(f)
    if "xnorm" not in nd or "ynorm" not in nd:
        raise ValueError(f"norm_json must contain keys xnorm/ynorm: {norm_json}")
    return ChannelMinMax.from_json(nd["xnorm"]), ChannelMinMax.from_json(nd["ynorm"])

def load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> Tuple[nn.Module, Dict]:
    """Load OperatorNetWeak checkpoint robustly.

    Handles common cases:
      - state_dict keys prefixed with 'module.' (DDP/DataParallel)
      - checkpoints that store weights under 'model' or 'state_dict'
      - older torch versions without weights_only
    """
    with warnings.catch_warnings():
        # torch may warn about weights_only default flipping; we explicitly try weights_only=True first
        warnings.filterwarnings("ignore", category=FutureWarning)
        try:
            ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        except TypeError:
            ckpt = torch.load(str(ckpt_path), map_location="cpu")

    if not isinstance(ckpt, dict):
        raise ValueError(f"Unexpected ckpt type: {type(ckpt)}")

    args = ckpt.get("args", {}) or {}

    # Build model with args if present (fallbacks keep backward compatibility)
    c_in = int(args.get("c_in", 17))
    c_hidden = int(args.get("c_hidden", 128))
    n_blocks = int(args.get("n_blocks", 6))
    c_out_prof = int(args.get("c_out_prof", 6))
    model = OperatorNetWeak(c_in=c_in, c_hidden=c_hidden, n_blocks=n_blocks, c_out_prof=c_out_prof).to(device)

    # Locate state dict
    sd = ckpt.get("model", None)
    if sd is None:
        sd = ckpt.get("state_dict", None)
    if sd is None:
        sd = ckpt.get("model_state_dict", None)
    if sd is None:
        raise ValueError("Expected ckpt dict to contain one of keys: 'model' / 'state_dict' / 'model_state_dict'")

    if not isinstance(sd, dict):
        raise ValueError(f"Expected state_dict to be a dict, got: {type(sd)}")

    def _strip_prefix(state_dict: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
        if not state_dict:
            return state_dict
        if all(k.startswith(prefix) for k in state_dict.keys()):
            return {k[len(prefix):]: v for k, v in state_dict.items()}
        return state_dict

    # Common: DDP adds 'module.' prefix
    sd2 = _strip_prefix(sd, "module.")
    # Some training code may save 'model.' prefix (rare)
    sd2 = _strip_prefix(sd2, "model.")

    # Try strict load; if fails, try again after stripping prefixes; as last resort, non-strict.
    try:
        model.load_state_dict(sd2, strict=True)
    except RuntimeError as e:
        # One more attempt: sometimes only some keys are prefixed.
        if any(k.startswith("module.") for k in sd.keys()):
            sd3 = {k.replace("module.", "", 1): v for k, v in sd.items()}
            try:
                model.load_state_dict(sd3, strict=True)
                sd2 = sd3
            except RuntimeError:
                raise e
        else:
            raise e

    model.eval()
    return model, args



# -----------------------------
# Protocols
# -----------------------------
def run_per_case(
    model: nn.Module,
    xnorm: ChannelMinMax,
    ynorm: ChannelMinMax,
    df: pd.DataFrame,
    domain: str,
    dataset: str,
    out_dir: Path,
    device: torch.device,
    K: int,
    steps: int,
    lr: float,
    prior_w: float,
    theta_clip: float,
    sensor_strategy: str,
    amp: str,
    one_sided: str,
    save_profiles: bool,
    industrial_EI_split: float,
    industrial_theta2_mode: str,
    wall_ratio_min: float,
    wall_abs_min_mm: float,
    optimizer: str = "de",
    de_n_init: int = 600,
    de_pop: int = 64,
    de_gen: int = 80,
    de_F: float = 0.8,
    de_CR: float = 0.9,
    bounds_sq: Tuple[float, float] = (1e-2, 1e2),
    bounds_scomp: Tuple[float, float] = (1e-4, 1e4),
    bounds_sEI: Tuple[float, float] = (1e-2, 1e3),
    bounds_alpha: Tuple[float, float] = (-25.0, 25.0),
    seed: int = 0,
) -> pd.DataFrame:
    cols = list(map(str, df.columns))
    nz = _infer_nz(cols)
    max_sup = _infer_max_sup(cols)

    records = []
    profile_rows: List[Dict] = []
    support_rows: List[Dict] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    for ridx, row in df.iterrows():
        if ("profile_available" in df.columns) and int(row.get("profile_available", 1)) == 0:
            continue

        sample = parse_evalall_row(row, cols=cols, nz=nz, max_sup=max_sup, domain=domain, industrial_EI_split=industrial_EI_split, industrial_theta2_mode=industrial_theta2_mode, theta_clip=theta_clip)
        meta = sample["meta"]

        res = calibrate_one(
            model=model, xnorm=xnorm, ynorm=ynorm, sample=sample, device=device,
            K=K, steps=steps, lr=lr, prior_w=prior_w, theta_clip=theta_clip,
            sensor_strategy=sensor_strategy, amp=amp, one_sided=one_sided, wall_ratio_min=float(wall_ratio_min), wall_abs_min_mm=float(wall_abs_min_mm),
            optimizer=optimizer, de_n_init=int(de_n_init), de_pop=int(de_pop), de_gen=int(de_gen), de_F=float(de_F), de_CR=float(de_CR),
            bounds_sq=bounds_sq, bounds_scomp=bounds_scomp, bounds_sEI=bounds_sEI, bounds_alpha=bounds_alpha, seed=int(seed),
        )

        rec = dict(
            domain=domain,
            case_id=meta["case_id"],
            stage_name=meta["stage_name"],
            excav_depth_m=meta.get("excav_depth_m", np.nan),
            drift_ratio_pct=meta.get("drift_ratio_pct", np.nan),
            k_obs_kN_per_mm=meta.get("k_obs_kN_per_mm", np.nan),
            alpha_k=meta.get("alpha_k", np.nan),
            EI_eff_kN_m2=meta.get("EI_eff_kN_m2", np.nan),
            theta0_00=res["theta0"][0], theta0_01=res["theta0"][1], theta0_02=res["theta0"][2], theta0_03=res["theta0"][3],
            theta_00=res["theta"][0], theta_01=res["theta"][1], theta_02=res["theta"][2], theta_03=res["theta"][3],
            wl_rmse_pre_mm=res["wl_rmse_pre_mm"], wl_rmse_post_mm=res["wl_rmse_post_mm"],
            wr_rmse_pre_mm=res["wr_rmse_pre_mm"], wr_rmse_post_mm=res["wr_rmse_post_mm"],
            wl_mae_pre_mm=res["wl_mae_pre_mm"], wl_mae_post_mm=res["wl_mae_post_mm"],
            wr_mae_pre_mm=res["wr_mae_pre_mm"], wr_mae_post_mm=res["wr_mae_post_mm"],
            wl_maxerr_pre_mm=res["wl_maxerr_pre_mm"], wl_maxerr_post_mm=res["wl_maxerr_post_mm"],
            wr_maxerr_pre_mm=res["wr_maxerr_pre_mm"], wr_maxerr_post_mm=res["wr_maxerr_post_mm"],
            Ns_mae_pre_MN=res["Ns_mae_pre_MN"], Ns_mae_post_MN=res["Ns_mae_post_MN"],
            Ns_mape_pre_pct=res["Ns_mape_pre_pct"], Ns_mape_post_pct=res["Ns_mape_post_pct"],
            rmse_fit_pre_mm=res.get("rmse_fit_pre_mm", np.nan),
            rmse_fit_post_mm=res.get("rmse_fit_post_mm", np.nan),
            fit_sign_pre=res.get("fit_sign_pre", np.nan),
            fit_offset_pre_mm=res.get("fit_offset_pre_mm", np.nan),
            fit_sign_post=res.get("fit_sign_post", np.nan),
            fit_offset_post_mm=res.get("fit_offset_post_mm", np.nan),
            diag_q_absmax_kPa=res.get("diag_q_absmax_kPa", np.nan),
            diag_pred_amp_pre_mm=res.get("diag_pred_amp_pre_mm", np.nan),
            diag_pred_amp_post_mm=res.get("diag_pred_amp_post_mm", np.nan),
            de_evals=res.get("de_evals", np.nan),
            sensor_idx=";".join(map(str, res["sensor_idx"].tolist())),
        )
        records.append(rec)

        # Collect calibrated profiles
        if True:
            # Collect calibrated profiles for exporting to a single XLSX (avoid many per-case files)
            Lmax_m = float(sample["scalars"][0])
            z_m = (sample["x"].astype(np.float32) * Lmax_m).astype(np.float32)  # (nz,)
            y_true = sample["out_prof"].astype(np.float32)   # (6,nz) in mm/MNm/MN
            y_pre = res["y_pre"].astype(np.float32)
            y_post = res["y_post"].astype(np.float32)

            nzp = int(y_true.shape[1])
            for k in range(nzp):
                profile_rows.append(dict(
                    dataset=dataset,
                    domain=domain,
                    case_id=meta["case_id"],
                    stage_name=meta["stage_name"],
                    z_m=float(z_m[k]),
                    wl_obs_mm=float(y_true[0, k]),
                    wr_obs_mm=float(y_true[1, k]),
                    wl_pre_mm=float(y_pre[0, k]),
                    wr_pre_mm=float(y_pre[1, k]),
                    wl_post_mm=float(y_post[0, k]),
                    wr_post_mm=float(y_post[1, k]),
                    Ml_obs_MNm=float(y_true[2, k]),
                    Mr_obs_MNm=float(y_true[3, k]),
                    Vl_obs_MN=float(y_true[4, k]),
                    Vr_obs_MN=float(y_true[5, k]),
                    Ml_post_MNm=float(y_post[2, k]),
                    Mr_post_MNm=float(y_post[3, k]),
                    Vl_post_MN=float(y_post[4, k]),
                    Vr_post_MN=float(y_post[5, k]),
                ))

            Ns_obs = sample.get("Ns_obs", None)
            Ns_pre = res.get("Ns_pre", None)
            Ns_post = res.get("Ns_post", None)
            mask_sup = sample["mask_sup"]
            depths = sample["depths"]
            comp_si = sample["comp_si"]
            def _safe_i(arr, i):
                if arr is None:
                    return np.nan
                try:
                    if len(arr) <= i:
                        return np.nan
                    return float(arr[i])
                except Exception:
                    return np.nan

            for i in range(int(mask_sup.shape[0])):
                if float(mask_sup[i]) <= 0.5:
                    continue
                support_rows.append(dict(
                    dataset=dataset,
                    domain=domain,
                    case_id=meta["case_id"],
                    stage_name=meta["stage_name"],
                    support_i=int(i),
                    depth_m=float(depths[i]),
                    comp_m_per_N=float(comp_si[i]),
                    Ns_obs_MN=_safe_i(Ns_obs, i),
                    Ns_pre_MN=_safe_i(Ns_pre, i),
                    Ns_post_MN=_safe_i(Ns_post, i),
                ))

    df_out = pd.DataFrame(records)
    # Keep a CSV copy for convenience
    df_out.to_csv(out_dir / f"field_calibration_results__{sanitize_name(dataset)}.csv", index=False)
    prof_df = pd.DataFrame(profile_rows)
    sup_df = pd.DataFrame(support_rows)
    return df_out, prof_df, sup_df


def run_p1_early_to_late(
    model: nn.Module,
    xnorm: ChannelMinMax,
    ynorm: ChannelMinMax,
    df: pd.DataFrame,
    domain: str,
    dataset: str,
    out_dir: Path,
    device: torch.device,
    K: int,
    steps: int,
    lr: float,
    prior_w: float,
    theta_clip: float,
    sensor_strategy: str,
    amp: str,
    one_sided: str,
    save_profiles: bool,
    industrial_EI_split: float,
    industrial_theta2_mode: str,
    wall_ratio_min: float,
    wall_abs_min_mm: float,
    optimizer: str = "de",
    de_n_init: int = 600,
    de_pop: int = 64,
    de_gen: int = 80,
    de_F: float = 0.8,
    de_CR: float = 0.9,
    bounds_sq: Tuple[float, float] = (1e-2, 1e2),
    bounds_scomp: Tuple[float, float] = (1e-4, 1e4),
    bounds_sEI: Tuple[float, float] = (1e-2, 1e3),
    bounds_alpha: Tuple[float, float] = (-25.0, 25.0),
    seed: int = 0,
) -> pd.DataFrame:
    """
    Calibrate theta on the earliest stage (smallest excav_depth_m or drift_ratio_pct),
    then freeze theta and evaluate all rows.
    """
    profile_rows: List[Dict] = []
    support_rows: List[Dict] = []

    # choose calibration row
    key = "excav_depth_m" if "excav_depth_m" in df.columns else ("drift_ratio_pct" if "drift_ratio_pct" in df.columns else None)
    if key is None:
        # fallback: first row
        calib_idx = df.index[0]
    else:
        calib_idx = df[key].astype(float).idxmin()

    cols = list(map(str, df.columns))
    nz = _infer_nz(cols)
    max_sup = _infer_max_sup(cols)

    out_dir.mkdir(parents=True, exist_ok=True)

    # calibrate on one row
    calib_row = df.loc[calib_idx]
    sample0 = parse_evalall_row(calib_row, cols=cols, nz=nz, max_sup=max_sup)
    res0 = calibrate_one(
        model=model, xnorm=xnorm, ynorm=ynorm, sample=sample0, device=device,
        K=K, steps=steps, lr=lr, prior_w=prior_w, theta_clip=theta_clip,
        sensor_strategy=sensor_strategy, amp=amp, one_sided=one_sided, wall_ratio_min=float(wall_ratio_min), wall_abs_min_mm=float(wall_abs_min_mm),
        optimizer=optimizer,
        de_n_init=de_n_init,
        de_pop=de_pop,
        de_gen=de_gen,
        de_F=de_F,
        de_CR=de_CR,
        bounds_sq=bounds_sq,
        bounds_scomp=bounds_scomp,
        bounds_sEI=bounds_sEI,
        bounds_alpha=bounds_alpha,
        de_seed=seed,
    )
    theta_star = res0["theta"].astype(np.float32)

    records = []
    for _, row in df.iterrows():
        if ("profile_available" in df.columns) and int(row.get("profile_available", 1)) == 0:
            continue
        sample = parse_evalall_row(row, cols=cols, nz=nz, max_sup=max_sup, domain=domain, industrial_EI_split=industrial_EI_split, industrial_theta2_mode=industrial_theta2_mode, theta_clip=theta_clip)
        meta = sample["meta"]

        y_true = sample["out_prof"]
        y_pre = forward_predict(model, xnorm, ynorm, sample, sample["theta0"], device=device, amp=amp)
        y_post = forward_predict(model, xnorm, ynorm, sample, theta_star, device=device, amp=amp)

        wl_true, wr_true = y_true[0], y_true[1]
        wl_pre, wr_pre = y_pre[0], y_pre[1]
        wl_post, wr_post = y_post[0], y_post[1]

        def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))
        def mae(a, b):  return float(np.mean(np.abs(a - b)))

        rec = dict(
            domain=domain,
            case_id=meta["case_id"],
            stage_name=meta["stage_name"],
            excav_depth_m=meta.get("excav_depth_m", np.nan),
            drift_ratio_pct=meta.get("drift_ratio_pct", np.nan),
            k_obs_kN_per_mm=meta.get("k_obs_kN_per_mm", np.nan),
            alpha_k=meta.get("alpha_k", np.nan),
            EI_eff_kN_m2=meta.get("EI_eff_kN_m2", np.nan),
            theta_calib_00=theta_star[0], theta_calib_01=theta_star[1], theta_calib_02=theta_star[2], theta_calib_03=theta_star[3],
            wl_rmse_pre_mm=rmse(wl_pre, wl_true), wl_rmse_post_mm=rmse(wl_post, wl_true),
            wr_rmse_pre_mm=rmse(wr_pre, wr_true), wr_rmse_post_mm=rmse(wr_post, wr_true),
            wl_mae_pre_mm=mae(wl_pre, wl_true), wl_mae_post_mm=mae(wl_post, wl_true),
            wr_mae_pre_mm=mae(wr_pre, wr_true), wr_mae_post_mm=mae(wr_post, wr_true),
        )
        records.append(rec)

        # Collect calibrated profiles
        if True:
            # Collect calibrated profiles for exporting to a single XLSX (avoid many per-case files)
            Lmax_m = float(sample["scalars"][0])
            z_m = (sample["x"].astype(np.float32) * Lmax_m).astype(np.float32)  # (nz,)
            y_true = sample["out_prof"].astype(np.float32)
            y_pre_f = y_pre.astype(np.float32)
            y_post_f = y_post.astype(np.float32)

            nzp = int(y_true.shape[1])
            for k in range(nzp):
                profile_rows.append(dict(
                    dataset=dataset,
                    domain=domain,
                    case_id=meta["case_id"],
                    stage_name=meta["stage_name"],
                    z_m=float(z_m[k]),
                    wl_obs_mm=float(y_true[0, k]),
                    wr_obs_mm=float(y_true[1, k]),
                    wl_pre_mm=float(y_pre_f[0, k]),
                    wr_pre_mm=float(y_pre_f[1, k]),
                    wl_post_mm=float(y_post_f[0, k]),
                    wr_post_mm=float(y_post_f[1, k]),
                    Ml_obs_MNm=float(y_true[2, k]),
                    Mr_obs_MNm=float(y_true[3, k]),
                    Vl_obs_MN=float(y_true[4, k]),
                    Vr_obs_MN=float(y_true[5, k]),
                    Ml_post_MNm=float(y_post_f[2, k]),
                    Mr_post_MNm=float(y_post_f[3, k]),
                    Vl_post_MN=float(y_post_f[4, k]),
                    Vr_post_MN=float(y_post_f[5, k]),
                ))

            # supports
            Ns_obs = sample.get("Ns_obs", None)
            Ns_pre = derive_Ns_MN(y_pre_f[0], y_pre_f[1], sample["depths"], sample["comp_si"], sample["mask_sup"], Lmax_m, s_comp=float(sample["theta0"][1]))
            Ns_post = derive_Ns_MN(y_post_f[0], y_post_f[1], sample["depths"], sample["comp_si"], sample["mask_sup"], Lmax_m, s_comp=float(theta_star[1]))
            mask_sup = sample["mask_sup"]
            depths = sample["depths"]
            comp_si = sample["comp_si"]
            for i in range(int(mask_sup.shape[0])):
                if float(mask_sup[i]) <= 0.5:
                    continue
                support_rows.append(dict(
                    dataset=dataset,
                    domain=domain,
                    case_id=meta["case_id"],
                    stage_name=meta["stage_name"],
                    support_i=int(i),
                    depth_m=float(depths[i]),
                    comp_m_per_N=float(comp_si[i]),
                    Ns_obs_MN=float(Ns_obs[i]) if Ns_obs is not None else np.nan,
                    Ns_pre_MN=float(Ns_pre[i]) if Ns_pre is not None else np.nan,
                    Ns_post_MN=float(Ns_post[i]) if Ns_post is not None else np.nan,
                ))

    df_out = pd.DataFrame(records)
    df_out.to_csv(out_dir / f"field_calibration_results__{sanitize_name(dataset)}.csv", index=False)

    # save calib summary
    with open(out_dir / f"p1_calibration_summary__{sanitize_name(dataset)}.json", "w", encoding="utf-8") as f:
        json.dump(
            dict(
                calib_case_id=sample0["meta"]["case_id"],
                calib_stage=sample0["meta"]["stage_name"],
                theta0=sample0["theta0"].tolist(),
                theta=theta_star.tolist(),
                sensor_idx=";".join(map(str, res0["sensor_idx"].tolist())),
            ),
            f,
            indent=2,
        )

    prof_df = pd.DataFrame(profile_rows)
    sup_df = pd.DataFrame(support_rows)
    return df_out, prof_df, sup_df


# -----------------------------
# CLI
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True, help="Path to best.pt/last.pt from train_cno_v44_weakform.py")
    ap.add_argument("--norm_json", type=str, default="", help="Path to norm.json (default: <ckpt_dir>/norm.json)")
    ap.add_argument("--industrial_ckpt", type=str, default="", help="Optional industrial ckpt. If not set and industrial XLSX is detected, try to auto-infer from runs/.")
    ap.add_argument("--industrial_norm_json", type=str, default="", help="Optional industrial norm.json (default: <industrial_ckpt_dir>/norm.json)")
    ap.add_argument("--industrial_EI_split", type=float, default=2.0, help="If EI_equiv in industrial tables represents the whole system, divide by this number to get EI_l/EI_r.")
    ap.add_argument("--industrial_theta2_mode", type=str, default="from_secant", choices=["keep", "from_secant"], help="How to initialize theta_02 (s_EI) for industrial cases.")
    ap.add_argument("--write_augmented_xlsx", action="store_true", help="For industrial XLSX, write an augmented copy of EvalAll with derived stiffness columns into out_dir.")
    ap.add_argument("--xlsx", type=str, nargs="+", required=True, help="One or more EvalAll xlsx files")
    ap.add_argument("--protocol", type=str, default="per_case", choices=["per_case", "p1_early_to_late"])
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--sensor_strategy", type=str, default="support_plus_uniform", choices=["support_plus_uniform", "support_only", "uniform_only"])
    ap.add_argument("--one_sided", type=str, default="auto", choices=["auto", "both", "left", "right"],
                    help="Which wall obs to use: auto=skip tiny wall(s); both/left/right force selection")
    ap.add_argument("--wall_ratio_min", type=float, default=0.15,
                    help="auto mode: if max|w_left| < wall_ratio_min*max|w_right|, treat left wall as invalid (and vice versa).")
    ap.add_argument("--wall_abs_min_mm", type=float, default=0.5,
                    help="auto mode: if both walls max|w| < this (mm), treat both as invalid and skip wall data loss for the case.")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--prior_w", type=float, default=0.01)
    ap.add_argument("--theta_clip", type=float, default=3.0, help="Clamp s_q/s_comp/s_EI to [1e-3, theta_clip], beam_alpha to [-theta_clip, theta_clip]")
    ap.add_argument("--optimizer", type=str, default="de", choices=["de", "adam"],
                    help="Calibration optimizer. de = differential evolution with sign/offset alignment; adam = gradient descent (legacy).")
    ap.add_argument("--de_n_init", type=int, default=600, help="DE warm-start random samples (evaluated in batches).")
    ap.add_argument("--de_pop", type=int, default=64, help="DE population size.")
    ap.add_argument("--de_gen", type=int, default=80, help="DE generations.")
    ap.add_argument("--de_F", type=float, default=0.8, help="DE mutation factor F.")
    ap.add_argument("--de_CR", type=float, default=0.9, help="DE crossover rate CR.")
    ap.add_argument("--bounds_sq", type=float, nargs=2, default=[1e-2, 1e2], help="Bounds for s_q.")
    ap.add_argument("--bounds_scomp", type=float, nargs=2, default=[1e-4, 1e4], help="Bounds for s_comp.")
    ap.add_argument("--bounds_sEI", type=float, nargs=2, default=[1e-2, 1e3], help="Bounds for s_EI.")
    ap.add_argument("--bounds_alpha", type=float, nargs=2, default=[-25.0, 25.0], help="Bounds for beam_alpha (also used to shape q(z)).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--amp", type=str, default="no", choices=["no", "fp16", "bf16"])
    ap.add_argument("--save_profiles", action="store_true")
    ap.add_argument("--update_index", action="store_true")
    ap.add_argument("--out_dir", type=str, default="", help="Output directory. If set, ALL outputs are written into this single folder (no dataset subfolders).")

    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)

    runs_root = infer_runs_root(ckpt_path)
    run_name = infer_run_name(ckpt_path)

    norm_path = Path(args.norm_json) if args.norm_json else (ckpt_path.parent / "norm.json")
    if not norm_path.exists():
        raise FileNotFoundError(f"norm.json not found: {norm_path}")

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    # load retaining model + norm
    model_ret, train_args_ret = load_model_from_ckpt(ckpt_path, device=device)
    xnorm_ret, ynorm_ret = load_norm(norm_path)

    # prepare (optional) industrial model + norm
    industrial_bundle = None  # (model_ind, xnorm_ind, ynorm_ind, ckpt_ind, run_name_ind)
    ind_ckpt, ind_norm = infer_industrial_ckpt_and_norm(ckpt_path, args.industrial_ckpt, args.industrial_norm_json)

    # Output root (single folder)
    if args.out_dir:
        out_root = Path(args.out_dir).expanduser().resolve()
    else:
        tag = f"{args.protocol}_K{args.K}_S{args.steps}_lr{args.lr}_pw{args.prior_w}"
        out_root = runs_root / "_field_calib" / sanitize_name(run_name) / sanitize_name(tag)
    out_root.mkdir(parents=True, exist_ok=True)
    summary_dfs: List[pd.DataFrame] = []
    profile_dfs: List[pd.DataFrame] = []
    support_dfs: List[pd.DataFrame] = []

    # process each XLSX; if a file contains both domains, we split by heuristics
    for xlsx in args.xlsx:
        xlsx_path = Path(xlsx)
        if not xlsx_path.exists():
            raise FileNotFoundError(xlsx_path)

        df = pd.read_excel(xlsx_path, sheet_name="EvalAll")
        domain = "industrial" if _is_industrial_df(df) else "retaining"

        # select model/norm/ckpt for this domain
        if domain == "industrial":
            if industrial_bundle is None:
                if ind_ckpt is None or (not ind_ckpt.exists()):
                    print(f"[WARN] Industrial XLSX detected but no industrial ckpt found; falling back to retaining ckpt: {ckpt_path}")
                    model_ind, xnorm_ind, ynorm_ind = model_ret, xnorm_ret, ynorm_ret
                    ckpt_ind = ckpt_path
                    run_name_ind = run_name
                else:
                    ind_norm_path = ind_norm if (ind_norm is not None and ind_norm.exists()) else (ind_ckpt.parent / "norm.json")
                    if not ind_norm_path.exists():
                        print(f"[WARN] Industrial norm.json not found for {ind_ckpt}; falling back to retaining norm.")
                        model_ind, xnorm_ind, ynorm_ind = model_ret, xnorm_ret, ynorm_ret
                        ckpt_ind = ckpt_path
                        run_name_ind = run_name
                    else:
                        model_ind, _ = load_model_from_ckpt(ind_ckpt, device=device)
                        xnorm_ind, ynorm_ind = load_norm(ind_norm_path)
                        ckpt_ind = ind_ckpt
                        run_name_ind = infer_run_name(ind_ckpt)
                        print(f"[OK] Using industrial model: {ind_ckpt}")
                industrial_bundle = (model_ind, xnorm_ind, ynorm_ind, ckpt_ind, run_name_ind)
            model, xnorm, ynorm, ckpt_used, run_used = industrial_bundle
        else:
            model, xnorm, ynorm, ckpt_used, run_used = model_ret, xnorm_ret, ynorm_ret, ckpt_path, run_name

        dataset = sanitize_name(xlsx_path.stem)
        out_dir = out_root  # single folder for all datasets

        # optionally write an augmented copy of industrial EvalAll with derived stiffness columns
        if domain == "industrial" and args.write_augmented_xlsx:
            df_aug = df.copy()
            # compute per-case secant stiffness and effective EI
            df_aug["k_obs_kN_per_mm"] = (df_aug["base_shear_kN"].abs() / df_aug["top_disp_mm"].abs())
            df_aug["k_obs_kN_per_m"] = df_aug["k_obs_kN_per_mm"] * 1000.0
            df_aug["k_prior_kN_per_mm"] = (df_aug.get("k_lat_kN_per_m", np.nan) / 1000.0)
            df_aug["alpha_k"] = df_aug["k_obs_kN_per_mm"] / df_aug["k_prior_kN_per_mm"]
            df_aug["EI_eff_kN_m2"] = df_aug.get("EI_equiv_kN_m2", np.nan) * df_aug["alpha_k"]

            # provide columns expected by weakform parser
            df_aug["Lmax_m"] = df_aug.get("H_m", np.nan)
            EI_equiv_Nm2 = df_aug.get("EI_equiv_kN_m2", np.nan) * 1000.0
            split = max(float(args.industrial_EI_split), 1.0)
            df_aug["EI_l_Nm2"] = EI_equiv_Nm2 / split
            df_aug["EI_r_Nm2"] = EI_equiv_Nm2 / split

            out_dir.mkdir(parents=True, exist_ok=True)
            aug_path = out_dir / f"{sanitize_name(xlsx_path.stem)}__EvalAll_augmented.xlsx"
            with pd.ExcelWriter(aug_path, engine="openpyxl") as w:
                df_aug.to_excel(w, sheet_name="EvalAll", index=False)
            print(f"[OK] wrote augmented industrial EvalAll -> {aug_path}")

        if args.protocol == "per_case":
            df_out, prof_df, sup_df = run_per_case(
                model=model, xnorm=xnorm, ynorm=ynorm, df=df, domain=domain, dataset=dataset, out_dir=out_dir,
                device=device, K=args.K, steps=args.steps, lr=args.lr, prior_w=args.prior_w,
                theta_clip=args.theta_clip, sensor_strategy=args.sensor_strategy, amp=args.amp,
                one_sided=args.one_sided, save_profiles=args.save_profiles,
                wall_ratio_min=args.wall_ratio_min, wall_abs_min_mm=args.wall_abs_min_mm,
                industrial_EI_split=args.industrial_EI_split, industrial_theta2_mode=args.industrial_theta2_mode,
                optimizer=args.optimizer,
                de_n_init=args.de_n_init, de_pop=args.de_pop, de_gen=args.de_gen, de_F=args.de_F, de_CR=args.de_CR,
                bounds_sq=tuple(args.bounds_sq), bounds_scomp=tuple(args.bounds_scomp), bounds_sEI=tuple(args.bounds_sEI), bounds_alpha=tuple(args.bounds_alpha),
                seed=args.seed,
            )
        else:
            df_out, prof_df, sup_df = run_p1_early_to_late(
                model=model, xnorm=xnorm, ynorm=ynorm, df=df, domain=domain, dataset=dataset, out_dir=out_dir,
                device=device, K=args.K, steps=args.steps, lr=args.lr, prior_w=args.prior_w,
                theta_clip=args.theta_clip, sensor_strategy=args.sensor_strategy, amp=args.amp,
                one_sided=args.one_sided, save_profiles=args.save_profiles,
                wall_ratio_min=args.wall_ratio_min, wall_abs_min_mm=args.wall_abs_min_mm,
                industrial_EI_split=args.industrial_EI_split, industrial_theta2_mode=args.industrial_theta2_mode,
                optimizer=args.optimizer,
                de_n_init=args.de_n_init, de_pop=args.de_pop, de_gen=args.de_gen, de_F=args.de_F, de_CR=args.de_CR,
                bounds_sq=tuple(args.bounds_sq), bounds_scomp=tuple(args.bounds_scomp), bounds_sEI=tuple(args.bounds_sEI), bounds_alpha=tuple(args.bounds_alpha),
                seed=args.seed,
            )

        if args.update_index:
            update_index_csv(runs_root=runs_root, out_dir=out_dir, ckpt=ckpt_path, domain=domain, n_cases=len(df_out))

        # collect for one consolidated export
        df_out = df_out.copy()
        df_out["dataset"] = dataset
        df_out["xlsx"] = xlsx_path.name
        df_out["domain"] = domain
        summary_dfs.append(df_out)
        if prof_df is not None and len(prof_df) > 0:
            profile_dfs.append(prof_df)
        if sup_df is not None and len(sup_df) > 0:
            support_dfs.append(sup_df)

        print(f"[OK] {xlsx_path.name} domain={domain} dataset={dataset} -> {out_dir} (cases={len(df_out)})")

    # consolidated export
    if len(summary_dfs) > 0:
        df_sum = pd.concat(summary_dfs, ignore_index=True)
    else:
        df_sum = pd.DataFrame([])
    df_prof = pd.concat(profile_dfs, ignore_index=True) if len(profile_dfs) > 0 else pd.DataFrame([])
    df_sup = pd.concat(support_dfs, ignore_index=True) if len(support_dfs) > 0 else pd.DataFrame([])

    # Write a single Excel workbook containing: summary + (optional) profiles/supports
    xlsx_out = out_root / "field_calibration_export.xlsx"
    with pd.ExcelWriter(xlsx_out, engine="openpyxl") as w:
        df_sum.to_excel(w, sheet_name="summary", index=False)
        if len(df_prof) > 0:
            # keep the long format for easy filtering/pivoting in Excel
            df_prof.to_excel(w, sheet_name="profiles", index=False)
        if len(df_sup) > 0:
            df_sup.to_excel(w, sheet_name="supports", index=False)
    # also write CSV summary
    df_sum.to_csv(out_root / "field_calibration_summary.csv", index=False)
    print(f"[OK] wrote consolidated export -> {xlsx_out}")


if __name__ == "__main__":
    main()