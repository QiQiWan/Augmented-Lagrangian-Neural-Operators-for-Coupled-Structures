#!/usr/bin/env python
from __future__ import annotations

"""generate_database_cases_v44_parallel.py

v44 extends the v42 synthetic benchmark generator with a second scenario:

  - retaining (default): earth-pressure-like lateral loads (same as v42)
  - industrial_hall: wind surface pressure + crane-induced concentrated lateral loads

Both scenarios share the same *coupled-beam + connector* abstraction and produce
the same HDF5 schema (v42-compatible), so existing training/eval scripts
(train_cno_v43.py / eval_cno_v43.py / calibrate_theta_v43.py) can be reused.

Key design choice
  - We keep the HDF5 schema identical.
  - Only the nominal load profiles (q_l_si, q_r_si) are generated differently.
  - The low-dimensional closure s_q still scales the effective load used by the solver.

Usage examples:
  # (A) Foundation-pit / retaining scenario (same as v42)
  python generate_database_cases_v44_parallel.py \
    --scenario retaining --out_dir data_retaining --prefix db_retaining_v44 \
    --n_cases 1000000 --workers 32 --beam mix

  # (B) Industrial hall scenario for cross-domain validation
  python generate_database_cases_v44_parallel.py \
    --scenario industrial_hall --out_dir data_industrial --prefix db_industrial_v44 \
    --n_cases 50000 --workers 32 --beam mix

"""

# 重要：避免 “多进程 × BLAS 多线程” 线程爆炸
import os as _os
_os.environ.setdefault("OMP_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
_os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
_os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Tuple, List, Optional

import h5py
import numpy as np
from tqdm import tqdm

from solver_adapter import solve_case_si


# ------------------------ ML scale factors (ML = SI * scale) ------------------------
SCALES = {
    "w": 1e3,          # m -> mm
    "N": 1e-6,         # N -> MN
    "M": 1e-6,         # N*m -> MN*m
    "V": 1e-6,         # N -> MN
    "q": 1e-3,         # Pa -> kPa
    "gamma": 1e-3,     # N/m^3 -> kN/m^3
    "E": 1e-6,         # Pa -> MPa
    "c": 1e-3,         # Pa -> kPa
    "compliance": 1e9, # m/N -> mm/MN
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="database")
    ap.add_argument("--prefix", type=str, default="db_cno_v44")
    ap.add_argument("--n_cases", type=int, default=1_000_000)
    ap.add_argument("--shard_size", type=int, default=100_000)
    ap.add_argument("--start_shard", type=int, default=0)
    ap.add_argument("--nz", type=int, default=256)
    # dataset sanity filter (reject physically failed cases)
    ap.add_argument("--filter_invalid", type=int, default=0,
                    help="if 1, reject cases whose deflection exceeds a limit (recommended for realistic datasets)")
    ap.add_argument("--wmax_ratio", type=float, default=0.01,
                    help="reject if max(|w|) > wmax_ratio * L (default 1% drift)")
    ap.add_argument("--wmax_abs_mm", type=float, default=500.0,
                    help="reject if max(|w|) > wmax_abs_mm (mm). Set <=0 to disable absolute cap.")
    ap.add_argument("--dlt_ratio", type=float, default=0.01,
                    help="reject if max(|wr-wl| at supports) > dlt_ratio * L")
    ap.add_argument("--max_tries", type=int, default=30,
                    help="max resampling tries per case when filter_invalid=1")
    ap.add_argument("--EI_nom_range", type=float, nargs=2, default=[1e7, 2e9],
                    help="nominal EI sampling range (N*m^2) before s_EI scaling")
    ap.add_argument("--Lmax_min", type=float, default=6.0)
    ap.add_argument("--Lmax_max", type=float, default=30.0)
    ap.add_argument("--max_supports", type=int, default=12)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20260119)
    ap.add_argument("--beam", type=str, default="euler", choices=["euler", "timo", "mix"])

    # scenario
    ap.add_argument("--scenario", type=str, default="retaining", choices=["retaining", "industrial_hall"],
                    help="retaining: earth-pressure-like loads; industrial_hall: wind + crane point loads")

    # low-dim closures (theta)
    ap.add_argument("--theta_schema", type=str, default="sq_scomp_sEI_beam",
                    help="closure schema: sq_scomp_sEI_beam")
    ap.add_argument("--s_q_range", type=float, nargs=2, default=[0.7, 1.3])
    ap.add_argument("--s_comp_range", type=float, nargs=2, default=[0.7, 1.3])
    ap.add_argument("--s_EI_range", type=float, nargs=2, default=[0.7, 1.3])
    ap.add_argument("--beam_p_timo", type=float, default=0.5,
                    help="if beam=mix, Bernoulli vs Timoshenko mixture probability")

    # industrial hall load parameters (nominal q0; effective q = s_q * q0)
    ap.add_argument("--wind_p_ref_range", type=float, nargs=2, default=[5e3, 2e5],
                    help="reference wind pressure range in Pa (log-uniform sampling)")
    ap.add_argument("--wind_beta_range", type=float, nargs=2, default=[0.0, 0.35],
                    help="power-law exponent beta for wind profile p(z) ~ (z/L)^beta")
    ap.add_argument("--leeward_ratio_range", type=float, nargs=2, default=[0.0, 0.30],
                    help="fraction of windward pressure applied to the opposite wall")

    ap.add_argument("--crane_prob", type=float, default=0.7,
                    help="probability of having crane-induced point loads")
    ap.add_argument("--crane_n_max", type=int, default=2,
                    help="max number of crane point loads")
    ap.add_argument("--crane_F_range", type=float, nargs=2, default=[5e4, 5e5],
                    help="horizontal point force range (N per meter out-of-plane); log-uniform sampling")
    ap.add_argument("--crane_sigma_frac_range", type=float, nargs=2, default=[0.01, 0.03],
                    help="Gaussian sigma as a fraction of L (for smearing point load to a profile)")

    # performance critical
    ap.add_argument("--batch", type=int, default=1024, help="cases per future (compute batch)")
    ap.add_argument("--write_batch", type=int, default=1024, help="cases per HDF5 slice write")
    ap.add_argument("--compression", type=str, default="gzip", choices=["gzip", "lzf", "none"])
    ap.add_argument("--gzip_level", type=int, default=1)

    return ap.parse_args()


# ------------------------ sampling utilities ------------------------

def _rand_log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    lo = float(lo); hi = float(hi)
    lo = max(lo, 1e-12)
    hi = max(hi, lo * 1.0001)
    return float(10 ** rng.uniform(math.log10(lo), math.log10(hi)))


def _rand_smooth_field(rng: np.random.Generator, z01: np.ndarray, amp: float = 0.25, n_modes: int = 6) -> np.ndarray:
    m = np.ones_like(z01, dtype=np.float64)
    for _ in range(n_modes):
        a = rng.normal(0.0, 1.0)
        f = rng.integers(1, 8)
        ph = rng.uniform(0, 2 * np.pi)
        m += (amp / n_modes) * a * np.sin(2 * np.pi * f * z01 + ph)
    return np.clip(m, 0.6, 1.4)


def _piecewise_linear(rng: np.random.Generator, z01: np.ndarray, n_knots: int = 6, lo: float = 0.8, hi: float = 1.2) -> np.ndarray:
    xs = np.linspace(0.0, 1.0, n_knots)
    ys = rng.uniform(lo, hi, size=n_knots)
    return np.interp(z01, xs, ys)


@dataclass
class CaseConfigSI:
    Lmax: float
    EI_l: float          # nominal EI (input)
    EI_r: float          # nominal EI (input)
    n_layers: int
    layers: Dict
    n_supports: int
    support_depths: list
    support_comp: list   # nominal compliance (input)
    surcharge: float
    theta: list          # low-dim closures used by the solver (hidden at deployment)
    beam: str            # solver beam model ("euler" or "timo")
    scenario: str = "retaining"
    load_meta: Optional[Dict] = None


def _sample_soil_profiles(rng: np.random.Generator, z: np.ndarray, L: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict]:
    n_layers = int(rng.integers(2, 9))
    w = rng.dirichlet(alpha=np.ones(n_layers))
    th = w * L
    bounds = np.concatenate([[0.0], np.cumsum(th)])
    bounds[-1] = L

    layer_props = []
    gamma = np.zeros_like(z, dtype=np.float64)
    E = np.zeros_like(z, dtype=np.float64)
    c = np.zeros_like(z, dtype=np.float64)
    K0 = np.zeros_like(z, dtype=np.float64)

    for i in range(n_layers):
        g_kN = rng.uniform(16.0, 22.5)
        E_MPa = 10 ** rng.uniform(math.log10(20.0), math.log10(300.0))
        c_kPa = rng.uniform(0.0, 30.0)
        phi = rng.uniform(20.0, 40.0)
        K0_i = rng.uniform(0.35, 0.85)

        g = g_kN * 1e3
        e = E_MPa * 1e6
        cc = c_kPa * 1e3

        z0, z1 = bounds[i], bounds[i + 1]
        m = (z >= z0) & (z <= z1 + 1e-12)
        gamma[m] = g
        E[m] = e
        c[m] = cc
        K0[m] = K0_i

        layer_props.append({
            "z0_m": float(z0),
            "z1_m": float(z1),
            "gamma_kN_m3": float(g_kN),
            "E_MPa": float(E_MPa),
            "c_kPa": float(c_kPa),
            "phi_deg": float(phi),
            "K0": float(K0_i),
        })

    z01 = z / max(L, 1e-6)
    mE = _rand_smooth_field(rng, z01, amp=0.35, n_modes=7)
    mg = _rand_smooth_field(rng, z01, amp=0.10, n_modes=5)
    mc = _rand_smooth_field(rng, z01, amp=0.25, n_modes=6)
    E = np.clip(E * mE, 5e6, 5e8)
    gamma = np.clip(gamma * mg, 12e3, 26e3)
    c = np.clip(c * mc, 0.0, 80e3)

    meta = {"n_layers": n_layers, "layers": layer_props}
    return gamma, E, c, K0, meta


def _sample_supports(rng: np.random.Generator, L: float, max_supports: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, Dict]:
    spacing = rng.uniform(3.2, 4.0)
    n = int(np.clip(np.round(L / spacing) + rng.integers(-1, 2), 1, max_supports))

    top_cover = rng.uniform(0.5, 1.5)
    bottom_clear = rng.uniform(1.0, 2.0)
    usable = max(L - top_cover - bottom_clear, 1.0)

    base = np.linspace(0.0, usable, n) + top_cover
    jitter = rng.normal(0.0, 0.15, size=n)
    depths = np.clip(base + jitter, 0.2, L - 0.3)
    depths = np.sort(depths)

    spans = rng.uniform(10.0, 25.0, size=n)
    EA = 10 ** rng.uniform(math.log10(1e8), math.log10(5e9), size=n)
    comp = spans / EA

    mask = np.ones((max_supports,), dtype=np.float32)
    depths_pad = np.zeros((max_supports,), dtype=np.float32)
    comp_pad = np.zeros((max_supports,), dtype=np.float32)
    depths_pad[:n] = depths.astype(np.float32)
    comp_pad[:n] = comp.astype(np.float32)
    mask[n:] = 0.0

    meta = {"spacing_m": float(spacing), "span_m_mean": float(np.mean(spans)), "EA_N_mean": float(np.mean(EA))}
    return depths_pad, comp_pad, mask, n, meta


def _compute_load_profiles_retaining(rng: np.random.Generator, z: np.ndarray, L: float,
                                     gamma: np.ndarray, K0: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, Dict]:
    """v42 earth-pressure-like lateral load profiles (always non-negative)."""
    surcharge_kPa = float(rng.uniform(0.0, 30.0))
    surcharge = surcharge_kPa * 1e3
    p0 = K0 * (gamma * z + surcharge)

    z01 = z / max(L, 1e-6)
    mod_l = _piecewise_linear(rng, z01, n_knots=7, lo=0.7, hi=1.3)
    mod_r = _piecewise_linear(rng, z01, n_knots=7, lo=0.7, hi=1.3)
    rho = rng.uniform(0.3, 0.9)
    mod_r = rho * mod_l + (1.0 - rho) * mod_r

    for _ in range(int(rng.integers(1, 4))):
        zc = rng.uniform(0.1, 0.9)
        w = rng.uniform(0.03, 0.12)
        a = rng.uniform(-0.25, 0.35)
        bump = 1.0 + a * np.exp(-0.5 * ((z01 - zc) / w) ** 2)
        mod_l *= bump
    for _ in range(int(rng.integers(1, 4))):
        zc = rng.uniform(0.1, 0.9)
        w = rng.uniform(0.03, 0.12)
        a = rng.uniform(-0.25, 0.35)
        bump = 1.0 + a * np.exp(-0.5 * ((z01 - zc) / w) ** 2)
        mod_r *= bump

    ql = np.clip(p0 * mod_l, 0.0, None).astype(np.float32)
    qr = np.clip(p0 * mod_r, 0.0, None).astype(np.float32)
    meta = {"type": "retaining", "surcharge_kPa": float(surcharge_kPa), "rho_lr": float(rho)}
    return ql, qr, float(surcharge), meta


def _compute_load_profiles_industrial_hall(
    rng: np.random.Generator,
    z: np.ndarray,
    L: float,
    wind_p_ref_range=(5e3, 2e5),
    wind_beta_range=(0.0, 0.35),
    leeward_ratio_range=(0.0, 0.30),
    crane_prob: float = 0.7,
    crane_n_max: int = 2,
    crane_F_range=(5e4, 5e5),
    crane_sigma_frac_range=(0.01, 0.03),
) -> Tuple[np.ndarray, np.ndarray, float, Dict]:
    """Industrial hall lateral loads.

    We generate:
      - wind surface pressure p_w(z) (Pa), increasing with height by a power law,
      - optional crane-induced concentrated lateral loads approximated as Gaussian profiles
        so the integral equals a point force (N/m out-of-plane).

    Both are encoded as nominal profiles (q_l0, q_r0) in Pa. The solver will apply
    the closure s_q as: q = s_q * q0.
    """

    z01 = z / max(L, 1e-6)

    # windward side selection: 0 -> left wall, 1 -> right wall
    wind_side = int(rng.integers(0, 2))

    p_ref = _rand_log_uniform(rng, float(wind_p_ref_range[0]), float(wind_p_ref_range[1]))
    beta = float(rng.uniform(float(wind_beta_range[0]), float(wind_beta_range[1])))

    # A smooth-ish envelope: p(z) ~ (z/L)^beta
    # Add a small epsilon to avoid exact zeros for beta>0.
    base = (np.clip(z01, 0.0, 1.0) + 1e-3) ** beta
    wind = p_ref * base

    # turbulence / envelope variability
    mod = _piecewise_linear(rng, z01, n_knots=6, lo=0.85, hi=1.15)
    mod *= _rand_smooth_field(rng, z01, amp=0.25, n_modes=6)
    for _ in range(int(rng.integers(0, 3))):
        zc = rng.uniform(0.10, 0.95)
        w = rng.uniform(0.04, 0.12)
        a = rng.uniform(-0.20, 0.30)
        mod *= (1.0 + a * np.exp(-0.5 * ((z01 - zc) / w) ** 2))
    wind = np.clip(wind * mod, 0.0, None)

    # leeward pressure ratio (0 means one-sided wind)
    leeward_ratio = float(rng.uniform(float(leeward_ratio_range[0]), float(leeward_ratio_range[1])))

    ql = np.zeros_like(wind, dtype=np.float64)
    qr = np.zeros_like(wind, dtype=np.float64)
    if wind_side == 0:
        ql = wind
        qr = leeward_ratio * wind
    else:
        qr = wind
        ql = leeward_ratio * wind

    # crane point loads (horizontal) mapped to equivalent lateral pressure profile
    crane_events = []
    if rng.random() < float(crane_prob):
        n_crane = int(rng.integers(1, max(1, int(crane_n_max)) + 1))
        for _ in range(n_crane):
            # usually acts on the windward side, but allow randomness
            side = wind_side if rng.random() < 0.7 else (1 - wind_side)
            zc01 = float(rng.uniform(0.20, 0.95))
            zc = zc01 * L
            F = _rand_log_uniform(rng, float(crane_F_range[0]), float(crane_F_range[1]))  # N/m
            sigma_frac = float(rng.uniform(float(crane_sigma_frac_range[0]), float(crane_sigma_frac_range[1])))
            sigma = max(1e-3, sigma_frac * L)
            # normalized Gaussian: integral = 1
            g = np.exp(-0.5 * ((z - zc) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))
            q_add = F * g  # Pa (N/m^2) under unit out-of-plane width

            if side == 0:
                ql = ql + q_add
            else:
                qr = qr + q_add

            crane_events.append({"side": int(side), "zc_m": float(zc), "F_N_per_m": float(F), "sigma_m": float(sigma)})

    meta = {
        "type": "industrial_hall",
        "wind_side": int(wind_side),
        "wind_p_ref_Pa": float(p_ref),
        "wind_beta": float(beta),
        "leeward_ratio": float(leeward_ratio),
        "crane_events": crane_events,
    }
    # surcharge is not used in this scenario
    surcharge = 0.0
    return ql.astype(np.float32), qr.astype(np.float32), float(surcharge), meta


def _make_compliance_profile(depths: np.ndarray, comp: np.ndarray, mask: np.ndarray, z: np.ndarray) -> np.ndarray:
    prof = np.zeros_like(z, dtype=np.float32)
    dz = z[1] - z[0]
    for d, c, m in zip(depths, comp, mask):
        if m < 0.5:
            continue
        j = int(np.clip(np.round(d / dz), 0, len(z) - 1))
        prof[j] = c
    return prof


def _sample_closures(rng: np.random.Generator,
                     s_q_range=(0.7, 1.3),
                     s_comp_range=(0.7, 1.3),
                     s_EI_range=(0.7, 1.3),
                     beam: str = "euler",
                     beam_p_timo: float = 0.5) -> Tuple[np.ndarray, str]:
    """theta = [s_q, s_comp, s_EI, beam_alpha]."""
    s_q = float(rng.uniform(float(s_q_range[0]), float(s_q_range[1])))
    s_comp = float(rng.uniform(float(s_comp_range[0]), float(s_comp_range[1])))
    s_EI = float(rng.uniform(float(s_EI_range[0]), float(s_EI_range[1])))

    if beam == "mix":
        use_timo = rng.random() < float(beam_p_timo)
        beam_used = "timo" if use_timo else "euler"
        beam_alpha = 1.0 if use_timo else 0.0
    else:
        beam_used = beam
        beam_alpha = 1.0 if beam == "timo" else 0.0

    theta = np.array([s_q, s_comp, s_EI, beam_alpha], dtype=np.float32)
    return theta, beam_used


def _one_case(
    seed: int,
    nz: int,
    Lmin: float,
    Lmax: float,
    max_supports: int,
    beam: str,
    scenario: str,
    s_q_range=(0.7, 1.3),
    s_comp_range=(0.7, 1.3),
    s_EI_range=(0.7, 1.3),
    beam_p_timo: float = 0.5,
    # industrial load params
    wind_p_ref_range=(5e3, 2e5),
    wind_beta_range=(0.0, 0.35),
    leeward_ratio_range=(0.0, 0.30),
    crane_prob: float = 0.7,
    crane_n_max: int = 2,
    crane_F_range=(5e4, 5e5),
    crane_sigma_frac_range=(0.01, 0.03),
    # sanity filtering + sampling ranges
    EI_nom_range=(1e7, 2e9),
    filter_invalid: int = 0,
    wmax_ratio: float = 0.01,
    wmax_abs_mm: float = 500.0,
    dlt_ratio: float = 0.01,
    max_tries: int = 30,
) -> Tuple[CaseConfigSI, Dict[str, np.ndarray]]:
    """Sample one synthetic case and solve it.

    Notes
    -----
    - `wl_si/wr_si` are in meters.
    - When `filter_invalid=1`, we reject cases that exceed drift / displacement limits
      and resample (rejection sampling) up to `max_tries` times.
    """

    max_tries = max(1, int(max_tries))
    for attempt in range(max_tries):
        rng = np.random.default_rng(int(seed) + attempt * 1_000_003)

        L = float(rng.uniform(Lmin, Lmax))
        x = np.linspace(0.0, 1.0, nz, dtype=np.float32)
        z = x.astype(np.float64) * L

        EI_lo, EI_hi = float(EI_nom_range[0]), float(EI_nom_range[1])
        EI_lo = max(EI_lo, 1e-12)
        EI_hi = max(EI_hi, EI_lo * 1.0001)
        EI_l_nom = float(10 ** rng.uniform(math.log10(EI_lo), math.log10(EI_hi)))
        EI_r_nom = float(10 ** rng.uniform(math.log10(EI_lo), math.log10(EI_hi)))

        theta, beam_used = _sample_closures(
            rng,
            s_q_range=s_q_range,
            s_comp_range=s_comp_range,
            s_EI_range=s_EI_range,
            beam=beam,
            beam_p_timo=beam_p_timo,
        )
        s_q, s_comp, s_EI, beam_alpha = [float(v) for v in theta]
        EI_l = float(EI_l_nom * s_EI)
        EI_r = float(EI_r_nom * s_EI)

        # We keep the same field sampling for both scenarios to preserve the common schema.
        gamma, E, c, K0, soil_meta = _sample_soil_profiles(rng, z, L)

        if scenario == "industrial_hall":
            ql0, qr0, surcharge, load_meta = _compute_load_profiles_industrial_hall(
                rng, z, L,
                wind_p_ref_range=wind_p_ref_range,
                wind_beta_range=wind_beta_range,
                leeward_ratio_range=leeward_ratio_range,
                crane_prob=crane_prob,
                crane_n_max=crane_n_max,
                crane_F_range=crane_F_range,
                crane_sigma_frac_range=crane_sigma_frac_range,
            )
        else:
            ql0, qr0, surcharge, load_meta = _compute_load_profiles_retaining(rng, z, L, gamma, K0)

        # effective loads used by solver
        ql = (s_q * ql0).astype(np.float32)
        qr = (s_q * qr0).astype(np.float32)

        depths, comp0, smask, n_supports, _ = _sample_supports(rng, L, max_supports=max_supports)
        comp = (s_comp * comp0).astype(np.float32)

        cfg = CaseConfigSI(
            Lmax=L,
            EI_l=EI_l_nom,
            EI_r=EI_r_nom,
            n_layers=soil_meta["n_layers"],
            layers=soil_meta["layers"],
            n_supports=n_supports,
            support_depths=depths[:n_supports].tolist(),
            support_comp=comp0[:n_supports].tolist(),
            surcharge=float(surcharge),
            theta=theta.astype(float).tolist(),
            beam=beam_used,
            scenario=str(scenario),
            load_meta=load_meta,
        )

        solver_in = {
            "x": x,
            "Lmax": L,
            "EI_l": EI_l,
            "EI_r": EI_r,
            "q_l": ql,
            "q_r": qr,
            "supports_depths": depths,
            "supports_compliance": comp,
            "supports_mask": smask,
            "beam": beam_used,
        }
        sol = solve_case_si(solver_in)

        # ---- validity checks (reject "failed" structures) ----
        if int(filter_invalid) == 1:
            wl = np.asarray(sol["wl"], dtype=np.float64)  # m
            wr = np.asarray(sol["wr"], dtype=np.float64)  # m
        wl_mm = np.asarray(wl, dtype=np.float64) * 1e3
        wr_mm = np.asarray(wr, dtype=np.float64) * 1e3
            wmax_m = float(max(np.max(np.abs(wl)), np.max(np.abs(wr))))

            if wmax_m > float(wmax_ratio) * L:
                continue
            if float(wmax_abs_mm) > 0.0 and (wmax_m * 1e3) > float(wmax_abs_mm):
                continue

            depths_valid = depths[smask > 0.5].astype(np.float64)
            if depths_valid.size > 0:
                wl_s = np.interp(depths_valid, z, wl)
                wr_s = np.interp(depths_valid, z, wr)
                dlt_m = wr_s - wl_s
                if float(np.max(np.abs(dlt_m))) > float(dlt_ratio) * L:
                    continue

        # --- energy components (SI, Joules) computed from the *true* system used by the solver ---
        Ml = np.asarray(sol["Ml"], dtype=np.float64)  # N*m
        Mr = np.asarray(sol["Mr"], dtype=np.float64)
        Ub_l = float(np.trapz((Ml * Ml) / (2.0 * max(EI_l, 1e-12)), z))
        Ub_r = float(np.trapz((Mr * Mr) / (2.0 * max(EI_r, 1e-12)), z))

        NsN = np.asarray(sol["Ns"], dtype=np.float64)  # N, padded
        Usup = float(0.5 * np.sum((comp.astype(np.float64) * (NsN * NsN)) * smask.astype(np.float64)))
        Utot = float(Ub_l + Ub_r + Usup)

        for k in ["Ml", "Mr", "Vl", "Vr"]:
            if k not in sol:
                raise KeyError(f"Solver must return {k} (or update adapter)")

        mask_l = np.ones((nz,), dtype=np.float32)
        mask_r = np.ones((nz,), dtype=np.float32)

        out = {
            "x": x.astype(np.float32),
            "Lmax": np.float32(L),
            "EI_l": np.float32(EI_l_nom),
            "EI_r": np.float32(EI_r_nom),

            "gamma_si": gamma.astype(np.float32),
            "E_si": E.astype(np.float32),
            "c_si": c.astype(np.float32),
            "K0": K0.astype(np.float32),
            "q_l_si": ql0.astype(np.float32),
            "q_r_si": qr0.astype(np.float32),
            "comp_prof_si": _make_compliance_profile(depths, comp0, smask, z).astype(np.float32),

            "depths_si": depths.astype(np.float32),
            "comp_si": comp0.astype(np.float32),
            "smask": smask.astype(np.float32),
            "n_supports": np.int32(n_supports),

            "wl_si": np.asarray(sol["wl"], dtype=np.float32),
            "wr_si": np.asarray(sol["wr"], dtype=np.float32),
            "Ml_si": np.asarray(sol["Ml"], dtype=np.float32),
            "Mr_si": np.asarray(sol["Mr"], dtype=np.float32),
            "Vl_si": np.asarray(sol["Vl"], dtype=np.float32),
            "Vr_si": np.asarray(sol["Vr"], dtype=np.float32),
            "Ns_si": np.asarray(sol["Ns"], dtype=np.float32),

            "mask_l": mask_l,
            "mask_r": mask_r,

            "surcharge_si": np.float32(surcharge),

            "theta": theta.astype(np.float32),
            "beam_alpha": np.float32(beam_alpha),
            "Ub_l_si": np.float32(Ub_l),
            "Ub_r_si": np.float32(Ub_r),
            "Usup_si": np.float32(Usup),
            "Utot_si": np.float32(Utot),
        }

        out.update({
            "gamma_ml": out["gamma_si"] * SCALES["gamma"],
            "E_ml": out["E_si"] * SCALES["E"],
            "c_ml": out["c_si"] * SCALES["c"],
            "q_l_ml": out["q_l_si"] * SCALES["q"],
            "q_r_ml": out["q_r_si"] * SCALES["q"],
            "comp_prof_ml": out["comp_prof_si"] * SCALES["compliance"],

            "wl_ml": out["wl_si"] * SCALES["w"],
            "wr_ml": out["wr_si"] * SCALES["w"],
            "Ml_ml": out["Ml_si"] * SCALES["M"],
            "Mr_ml": out["Mr_si"] * SCALES["M"],
            "Vl_ml": out["Vl_si"] * SCALES["V"],
            "Vr_ml": out["Vr_si"] * SCALES["V"],
            "Ns_ml": out["Ns_si"] * SCALES["N"],
        })

        for k, v in out.items():
            if isinstance(v, np.ndarray) and not np.all(np.isfinite(v)):
                raise ValueError(f"nonfinite in {k}")

        return cfg, out

    raise RuntimeError(
        "Failed to sample a valid case after max_tries attempts. "
        "Consider loosening limits or adjusting sampling ranges."
    )

def _gen_batch(
    i0: int,
    n: int,
    seed0: int,
    nz: int,
    Lmin: float,
    Lmax: float,
    max_supports: int,
    beam: str,
    scenario: str,
    s_q_range=(0.7, 1.3),
    s_comp_range=(0.7, 1.3),
    s_EI_range=(0.7, 1.3),
    beam_p_timo: float = 0.5,
    wind_p_ref_range=(5e3, 2e5),
    wind_beta_range=(0.0, 0.35),
    leeward_ratio_range=(0.0, 0.30),
    crane_prob: float = 0.7,
    crane_n_max: int = 2,
    crane_F_range=(5e4, 5e5),
    crane_sigma_frac_range=(0.01, 0.03),
    filter_invalid: int = 0,
    wmax_ratio: float = 0.01,
    wmax_abs_mm: float = 500.0,
    dlt_ratio: float = 0.01,
    max_tries: int = 30,
    EI_nom_range=(1e7, 2e9),
):
    """worker: generate a batch [i0, i0+n) and return stacked arrays for fast HDF5 writing."""
    cfg_list: List[Dict] = []

    cfg, out0 = _one_case(
        seed0, nz, Lmin, Lmax, max_supports, beam, scenario,
        s_q_range=s_q_range, s_comp_range=s_comp_range, s_EI_range=s_EI_range, beam_p_timo=beam_p_timo,
        wind_p_ref_range=wind_p_ref_range, wind_beta_range=wind_beta_range,
        leeward_ratio_range=leeward_ratio_range,
        crane_prob=crane_prob, crane_n_max=crane_n_max,
        crane_F_range=crane_F_range, crane_sigma_frac_range=crane_sigma_frac_range,
        EI_nom_range=EI_nom_range,
        filter_invalid=filter_invalid, wmax_ratio=wmax_ratio, wmax_abs_mm=wmax_abs_mm,
        dlt_ratio=dlt_ratio, max_tries=max_tries,
    )

    def alloc_profile():
        return np.empty((n, nz), dtype=np.float32)

    def alloc_support():
        return np.empty((n, max_supports), dtype=np.float32)

    Lmax_arr = np.empty((n,), dtype=np.float32)
    EIl_arr = np.empty((n,), dtype=np.float32)
    EIr_arr = np.empty((n,), dtype=np.float32)
    nsup_arr = np.empty((n,), dtype=np.int32)

    theta = np.empty((n, 4), dtype=np.float32)
    beam_alpha = np.empty((n,), dtype=np.float32)
    Ub_l = np.empty((n,), dtype=np.float32)
    Ub_r = np.empty((n,), dtype=np.float32)
    Usup = np.empty((n,), dtype=np.float32)
    Utot = np.empty((n,), dtype=np.float32)

    gamma_si = alloc_profile(); E_si = alloc_profile(); c_si = alloc_profile(); K0 = alloc_profile()
    ql_si = alloc_profile(); qr_si = alloc_profile(); comp_prof_si = alloc_profile()

    gamma_ml = alloc_profile(); E_ml = alloc_profile(); c_ml = alloc_profile(); ql_ml = alloc_profile(); qr_ml = alloc_profile(); comp_prof_ml = alloc_profile()

    depths = alloc_support(); comp = alloc_support(); smask = alloc_support();

    wl_si = alloc_profile(); wr_si = alloc_profile(); Ml_si = alloc_profile(); Mr_si = alloc_profile(); Vl_si = alloc_profile(); Vr_si = alloc_profile();
    mask_l = alloc_profile(); mask_r = alloc_profile(); Ns_si = alloc_support()

    wl_ml = alloc_profile(); wr_ml = alloc_profile(); Ml_ml = alloc_profile(); Mr_ml = alloc_profile(); Vl_ml = alloc_profile(); Vr_ml = alloc_profile();
    Ns_ml = alloc_support()

    surcharge_si = np.empty((n,), dtype=np.float32)

    # fill first
    cfg_list.append(asdict(cfg))
    Lmax_arr[0] = out0["Lmax"]; EIl_arr[0] = out0["EI_l"]; EIr_arr[0] = out0["EI_r"]; nsup_arr[0] = out0["n_supports"]
    theta[0] = out0["theta"]; beam_alpha[0] = out0["beam_alpha"]
    Ub_l[0] = out0["Ub_l_si"]; Ub_r[0] = out0["Ub_r_si"]; Usup[0] = out0["Usup_si"]; Utot[0] = out0["Utot_si"]

    gamma_si[0] = out0["gamma_si"]; E_si[0] = out0["E_si"]; c_si[0] = out0["c_si"]; K0[0] = out0["K0"]
    ql_si[0] = out0["q_l_si"]; qr_si[0] = out0["q_r_si"]; comp_prof_si[0] = out0["comp_prof_si"]

    gamma_ml[0] = out0["gamma_ml"]; E_ml[0] = out0["E_ml"]; c_ml[0] = out0["c_ml"]; ql_ml[0] = out0["q_l_ml"]; qr_ml[0] = out0["q_r_ml"]; comp_prof_ml[0] = out0["comp_prof_ml"]

    depths[0] = out0["depths_si"]; comp[0] = out0["comp_si"]; smask[0] = out0["smask"]

    wl_si[0] = out0["wl_si"]; wr_si[0] = out0["wr_si"]; Ml_si[0] = out0["Ml_si"]; Mr_si[0] = out0["Mr_si"]; Vl_si[0] = out0["Vl_si"]; Vr_si[0] = out0["Vr_si"]
    mask_l[0] = out0["mask_l"]; mask_r[0] = out0["mask_r"]; Ns_si[0] = out0["Ns_si"]

    wl_ml[0] = out0["wl_ml"]; wr_ml[0] = out0["wr_ml"]; Ml_ml[0] = out0["Ml_ml"]; Mr_ml[0] = out0["Mr_ml"]; Vl_ml[0] = out0["Vl_ml"]; Vr_ml[0] = out0["Vr_ml"]; Ns_ml[0] = out0["Ns_ml"]

    surcharge_si[0] = out0["surcharge_si"]

    for j in range(1, n):
        cfg, out = _one_case(
            seed0 + j, nz, Lmin, Lmax, max_supports, beam, scenario,
            s_q_range=s_q_range, s_comp_range=s_comp_range, s_EI_range=s_EI_range, beam_p_timo=beam_p_timo,
            wind_p_ref_range=wind_p_ref_range, wind_beta_range=wind_beta_range,
            leeward_ratio_range=leeward_ratio_range,
            crane_prob=crane_prob, crane_n_max=crane_n_max,
            crane_F_range=crane_F_range, crane_sigma_frac_range=crane_sigma_frac_range,
            EI_nom_range=EI_nom_range,
            filter_invalid=filter_invalid, wmax_ratio=wmax_ratio, wmax_abs_mm=wmax_abs_mm,
            dlt_ratio=dlt_ratio, max_tries=max_tries,
        )
        cfg_list.append(asdict(cfg))

        Lmax_arr[j] = out["Lmax"]; EIl_arr[j] = out["EI_l"]; EIr_arr[j] = out["EI_r"]; nsup_arr[j] = out["n_supports"]
        theta[j] = out["theta"]; beam_alpha[j] = out["beam_alpha"]
        Ub_l[j] = out["Ub_l_si"]; Ub_r[j] = out["Ub_r_si"]; Usup[j] = out["Usup_si"]; Utot[j] = out["Utot_si"]

        gamma_si[j] = out["gamma_si"]; E_si[j] = out["E_si"]; c_si[j] = out["c_si"]; K0[j] = out["K0"]
        ql_si[j] = out["q_l_si"]; qr_si[j] = out["q_r_si"]; comp_prof_si[j] = out["comp_prof_si"]

        gamma_ml[j] = out["gamma_ml"]; E_ml[j] = out["E_ml"]; c_ml[j] = out["c_ml"]; ql_ml[j] = out["q_l_ml"]; qr_ml[j] = out["q_r_ml"]; comp_prof_ml[j] = out["comp_prof_ml"]

        depths[j] = out["depths_si"]; comp[j] = out["comp_si"]; smask[j] = out["smask"]

        wl_si[j] = out["wl_si"]; wr_si[j] = out["wr_si"]; Ml_si[j] = out["Ml_si"]; Mr_si[j] = out["Mr_si"]; Vl_si[j] = out["Vl_si"]; Vr_si[j] = out["Vr_si"]
        mask_l[j] = out["mask_l"]; mask_r[j] = out["mask_r"]; Ns_si[j] = out["Ns_si"]

        wl_ml[j] = out["wl_ml"]; wr_ml[j] = out["wr_ml"]; Ml_ml[j] = out["Ml_ml"]; Mr_ml[j] = out["Mr_ml"]; Vl_ml[j] = out["Vl_ml"]; Vr_ml[j] = out["Vr_ml"]; Ns_ml[j] = out["Ns_ml"]

        surcharge_si[j] = out["surcharge_si"]

    payload = dict(
        Lmax=Lmax_arr, EI_l=EIl_arr, EI_r=EIr_arr, n_supports=nsup_arr,
        theta=theta, beam_alpha=beam_alpha,
        Ub_l_si=Ub_l, Ub_r_si=Ub_r, Usup_si=Usup, Utot_si=Utot,
        gamma_si=gamma_si, E_si=E_si, c_si=c_si, K0=K0,
        q_l_si=ql_si, q_r_si=qr_si, comp_prof_si=comp_prof_si,
        gamma_ml=gamma_ml, E_ml=E_ml, c_ml=c_ml, q_l_ml=ql_ml, q_r_ml=qr_ml, comp_prof_ml=comp_prof_ml,
        depths_si=depths, comp_si=comp, smask=smask,
        wl_si=wl_si, wr_si=wr_si, Ml_si=Ml_si, Mr_si=Mr_si, Vl_si=Vl_si, Vr_si=Vr_si,
        mask_l=mask_l, mask_r=mask_r, Ns_si=Ns_si,
        wl_ml=wl_ml, wr_ml=wr_ml, Ml_ml=Ml_ml, Mr_ml=Mr_ml, Vl_ml=Vl_ml, Vr_ml=Vr_ml, Ns_ml=Ns_ml,
        surcharge_si=surcharge_si,
    )

    return i0, cfg_list, payload


def _set_unit(ds, unit: str):
    ds.attrs["unit"] = str(unit)


def _dset(parent, name, shape, dtype, chunks=None, compression="gzip", gzip_level=1):
    if compression == "none":
        compression = None
    if compression == "gzip":
        return parent.create_dataset(name, shape=shape, dtype=dtype, chunks=chunks, compression="gzip", compression_opts=int(gzip_level))
    return parent.create_dataset(name, shape=shape, dtype=dtype, chunks=chunks, compression=compression)


def main():
    args = parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total = int(args.n_cases)
    shard_size = int(args.shard_size)
    n_shards = int(math.ceil(total / shard_size))

    nz = int(args.nz)
    max_supports = int(args.max_supports)

    write_batch = int(args.write_batch)
    if write_batch % 256 != 0:
        write_batch = (write_batch // 256 + 1) * 256

    compute_batch = int(args.batch)
    if compute_batch <= 0:
        compute_batch = write_batch

    x = np.linspace(0.0, 1.0, nz, dtype=np.float32)

    for shard_id in range(args.start_shard, args.start_shard + n_shards):
        start = shard_id * shard_size
        end = min((shard_id + 1) * shard_size, total)
        if start >= total:
            break
        n_this = end - start

        out_h5 = out_dir / f"{args.prefix}_shard{shard_id:03d}.h5"
        out_jsonl = out_dir / f"{args.prefix}_shard{shard_id:03d}.jsonl"
        print(f"[shard {shard_id}] scenario={args.scenario} generating {n_this} cases -> {out_h5}")

        with h5py.File(out_h5, "w") as f, open(out_jsonl, "w") as fj:
            f.attrs["schema"] = "v42"  # keep compatibility
            f.attrs["theta_schema"] = str(args.theta_schema)
            f.attrs["beam_mode"] = str(args.beam)
            f.attrs["scenario"] = str(args.scenario)
            f.attrs["generated_at"] = "2026-01-22T00:00:00Z"

            f.create_dataset("x", data=x.astype(np.float32))
            _set_unit(f["x"], "1")

            gsc = f.create_group("ml_scale")
            for k, v in SCALES.items():
                d = gsc.create_dataset(k, data=np.float32(v))
                _set_unit(d, "ML_per_SI")

            gss = f.create_group("scalars_si")
            gcl = f.create_group("closures")
            ges = f.create_group("energies_si")
            gfs = f.create_group("fields_si")
            gfm = f.create_group("fields_ml")
            gls = f.create_group("loads_si")
            glm = f.create_group("loads_ml")
            gsfs = f.create_group("support_fields_si")
            gsfm = f.create_group("support_fields_ml")
            gs = f.create_group("supports")
            gos = f.create_group("outputs_si")
            gom = f.create_group("outputs_ml")

            # scalars
            d_Lmax = _dset(gss, "Lmax", (n_this,), np.float32, chunks=(min(4096, n_this),),
                           compression=args.compression, gzip_level=args.gzip_level)
            _set_unit(d_Lmax, "m")
            d_EIl = _dset(gss, "EI_l", (n_this,), np.float32, chunks=(min(4096, n_this),),
                          compression=args.compression, gzip_level=args.gzip_level)
            _set_unit(d_EIl, "N*m^2")
            d_EIr = _dset(gss, "EI_r", (n_this,), np.float32, chunks=(min(4096, n_this),),
                          compression=args.compression, gzip_level=args.gzip_level)
            _set_unit(d_EIr, "N*m^2")

            # closures (theta)
            d_theta = _dset(gcl, "theta", (n_this, 4), np.float32,
                            chunks=(min(4096, n_this), 4),
                            compression=args.compression, gzip_level=args.gzip_level)
            _set_unit(d_theta, "1")
            d_beam_alpha = _dset(gcl, "beam_alpha", (n_this,), np.float32,
                                 chunks=(min(4096, n_this),),
                                 compression=args.compression, gzip_level=args.gzip_level)
            _set_unit(d_beam_alpha, "1")

            # energy scalars (SI)
            d_Ub_l = _dset(ges, "Ub_l", (n_this,), np.float32,
                           chunks=(min(4096, n_this),),
                           compression=args.compression, gzip_level=args.gzip_level)
            _set_unit(d_Ub_l, "J")
            d_Ub_r = _dset(ges, "Ub_r", (n_this,), np.float32,
                           chunks=(min(4096, n_this),),
                           compression=args.compression, gzip_level=args.gzip_level)
            _set_unit(d_Ub_r, "J")
            d_Usup = _dset(ges, "Usup", (n_this,), np.float32,
                           chunks=(min(4096, n_this),),
                           compression=args.compression, gzip_level=args.gzip_level)
            _set_unit(d_Usup, "J")
            d_Utot = _dset(ges, "Utot", (n_this,), np.float32,
                           chunks=(min(4096, n_this),),
                           compression=args.compression, gzip_level=args.gzip_level)
            _set_unit(d_Utot, "J")

            def prof(parent, name, unit, is_ml=False):
                ds = _dset(parent, name, (n_this, nz), np.float32,
                           chunks=(min(256, n_this), nz),
                           compression=args.compression, gzip_level=args.gzip_level)
                _set_unit(ds, unit if not is_ml else f"scaled({unit})")
                return ds

            # fields/loads
            d_gamma_si = prof(gfs, "gamma", "N/m^3")
            d_E_si = prof(gfs, "E", "Pa")
            d_c_si = prof(gfs, "c", "Pa")
            d_K0 = prof(gfs, "K0", "1")
            d_qL_si = prof(gls, "q_l", "Pa")
            d_qR_si = prof(gls, "q_r", "Pa")
            d_comp_prof_si = prof(gsfs, "compliance_profile", "m/N")

            d_gamma_ml = prof(gfm, "gamma", "kN/m^3", is_ml=True)
            d_E_ml = prof(gfm, "E", "MPa", is_ml=True)
            d_c_ml = prof(gfm, "c", "kPa", is_ml=True)
            d_qL_ml = prof(glm, "q_l", "kPa", is_ml=True)
            d_qR_ml = prof(glm, "q_r", "kPa", is_ml=True)
            d_comp_prof_ml = prof(gsfm, "compliance_profile", "mm/MN", is_ml=True)

            # supports
            d_depths = _dset(gs, "depths", (n_this, max_supports), np.float32,
                             chunks=(min(256, n_this), max_supports),
                             compression=args.compression, gzip_level=args.gzip_level)
            _set_unit(d_depths, "m")
            d_comp = _dset(gs, "compliance", (n_this, max_supports), np.float32,
                           chunks=(min(256, n_this), max_supports),
                           compression=args.compression, gzip_level=args.gzip_level)
            _set_unit(d_comp, "m/N")
            d_mask = _dset(gs, "mask", (n_this, max_supports), np.float32,
                           chunks=(min(256, n_this), max_supports),
                           compression=args.compression, gzip_level=args.gzip_level)
            _set_unit(d_mask, "1")
            d_nsup = _dset(gs, "n_supports", (n_this,), np.int32,
                           chunks=(min(4096, n_this),),
                           compression=args.compression, gzip_level=args.gzip_level)
            _set_unit(d_nsup, "count")

            def out_prof(parent, name, unit):
                ds = _dset(parent, name, (n_this, nz), np.float32,
                           chunks=(min(256, n_this), nz),
                           compression=args.compression, gzip_level=args.gzip_level)
                _set_unit(ds, unit)
                return ds

            # outputs SI
            d_wl_si = out_prof(gos, "wl", "m")
            d_wr_si = out_prof(gos, "wr", "m")
            d_Ml_si = out_prof(gos, "Ml", "N*m")
            d_Mr_si = out_prof(gos, "Mr", "N*m")
            d_Vl_si = out_prof(gos, "Vl", "N")
            d_Vr_si = out_prof(gos, "Vr", "N")
            d_mask_l = out_prof(gos, "mask_l", "1")
            d_mask_r = out_prof(gos, "mask_r", "1")
            d_Ns_si = _dset(gos, "Ns", (n_this, max_supports), np.float32,
                            chunks=(min(256, n_this), max_supports),
                            compression=args.compression, gzip_level=args.gzip_level)
            _set_unit(d_Ns_si, "N")

            # outputs ML
            d_wl_ml = out_prof(gom, "wl", "mm")
            d_wr_ml = out_prof(gom, "wr", "mm")
            d_Ml_ml = out_prof(gom, "Ml", "MN*m")
            d_Mr_ml = out_prof(gom, "Mr", "MN*m")
            d_Vl_ml = out_prof(gom, "Vl", "MN")
            d_Vr_ml = out_prof(gom, "Vr", "MN")
            d_mask_l_ml = out_prof(gom, "mask_l", "1")
            d_mask_r_ml = out_prof(gom, "mask_r", "1")
            d_Ns_ml = _dset(gom, "Ns", (n_this, max_supports), np.float32,
                            chunks=(min(256, n_this), max_supports),
                            compression=args.compression, gzip_level=args.gzip_level)
            _set_unit(d_Ns_ml, "MN")

            # extra scalar: surcharge (kept for compatibility)
            d_surcharge = _dset(gss, "surcharge", (n_this,), np.float32,
                                chunks=(min(4096, n_this),),
                                compression=args.compression, gzip_level=args.gzip_level)
            _set_unit(d_surcharge, "Pa")

            pending = {}
            next_i = 0

            def flush(i0: int, cfg_list: List[Dict], p: Dict[str, np.ndarray]):
                i1 = i0 + len(cfg_list)

                d_Lmax[i0:i1] = p["Lmax"]
                d_EIl[i0:i1] = p["EI_l"]
                d_EIr[i0:i1] = p["EI_r"]
                d_nsup[i0:i1] = p["n_supports"]

                d_theta[i0:i1] = p["theta"]
                d_beam_alpha[i0:i1] = p["beam_alpha"]

                d_Ub_l[i0:i1] = p["Ub_l_si"]
                d_Ub_r[i0:i1] = p["Ub_r_si"]
                d_Usup[i0:i1] = p["Usup_si"]
                d_Utot[i0:i1] = p["Utot_si"]

                d_gamma_si[i0:i1] = p["gamma_si"]
                d_E_si[i0:i1] = p["E_si"]
                d_c_si[i0:i1] = p["c_si"]
                d_K0[i0:i1] = p["K0"]
                d_qL_si[i0:i1] = p["q_l_si"]
                d_qR_si[i0:i1] = p["q_r_si"]
                d_comp_prof_si[i0:i1] = p["comp_prof_si"]

                d_gamma_ml[i0:i1] = p["gamma_ml"]
                d_E_ml[i0:i1] = p["E_ml"]
                d_c_ml[i0:i1] = p["c_ml"]
                d_qL_ml[i0:i1] = p["q_l_ml"]
                d_qR_ml[i0:i1] = p["q_r_ml"]
                d_comp_prof_ml[i0:i1] = p["comp_prof_ml"]

                d_depths[i0:i1] = p["depths_si"]
                d_comp[i0:i1] = p["comp_si"]
                d_mask[i0:i1] = p["smask"]

                d_wl_si[i0:i1] = p["wl_si"]
                d_wr_si[i0:i1] = p["wr_si"]
                d_Ml_si[i0:i1] = p["Ml_si"]
                d_Mr_si[i0:i1] = p["Mr_si"]
                d_Vl_si[i0:i1] = p["Vl_si"]
                d_Vr_si[i0:i1] = p["Vr_si"]
                d_mask_l[i0:i1] = p["mask_l"]
                d_mask_r[i0:i1] = p["mask_r"]
                d_Ns_si[i0:i1] = p["Ns_si"]

                d_wl_ml[i0:i1] = p["wl_ml"]
                d_wr_ml[i0:i1] = p["wr_ml"]
                d_Ml_ml[i0:i1] = p["Ml_ml"]
                d_Mr_ml[i0:i1] = p["Mr_ml"]
                d_Vl_ml[i0:i1] = p["Vl_ml"]
                d_Vr_ml[i0:i1] = p["Vr_ml"]
                d_mask_l_ml[i0:i1] = p["mask_l"]
                d_mask_r_ml[i0:i1] = p["mask_r"]
                d_Ns_ml[i0:i1] = p["Ns_ml"]

                d_surcharge[i0:i1] = p["surcharge_si"]

                for cfg in cfg_list:
                    fj.write(json.dumps(cfg) + "\n")

            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                future_to_i0 = {}
                for i0 in range(0, n_this, compute_batch):
                    n = min(compute_batch, n_this - i0)
                    seed0 = args.seed + start + i0
                    fut = ex.submit(
                        _gen_batch,
                        i0, n, seed0, nz, args.Lmax_min, args.Lmax_max, max_supports,
                        args.beam, args.scenario,
                        tuple(args.s_q_range), tuple(args.s_comp_range), tuple(args.s_EI_range), float(args.beam_p_timo),
                        tuple(args.wind_p_ref_range), tuple(args.wind_beta_range), tuple(args.leeward_ratio_range),
                        float(args.crane_prob), int(args.crane_n_max), tuple(args.crane_F_range), tuple(args.crane_sigma_frac_range),
                        int(args.filter_invalid), float(args.wmax_ratio), float(args.wmax_abs_mm), float(args.dlt_ratio), int(args.max_tries), tuple(args.EI_nom_range),
                    )
                    future_to_i0[fut] = i0

                for fut in tqdm(as_completed(future_to_i0), total=len(future_to_i0), ncols=120, desc=f"shard{shard_id:03d}"):
                    i0, cfg_list, payload = fut.result()
                    pending[i0] = (cfg_list, payload)

                    while next_i in pending:
                        cfg_list2, payload2 = pending[next_i]
                        flush(next_i, cfg_list2, payload2)
                        del pending[next_i]
                        next_i += len(cfg_list2)

    print("[done] all shards generated")


if __name__ == "__main__":
    main()
