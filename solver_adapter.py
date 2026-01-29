#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
solver_adapter.py (v44)

A lightweight *deterministic* solver for the coupled-beam + connector abstraction
used by:
  - generate_database_cases_v41_parallel.py
  - generate_database_cases_v42_parallel.py
  - generate_database_cases_v44_parallel.py

Design goals
------------
1) Same API across generators: solve_case_si(solver_in) -> dict of SI outputs.
2) Fast enough for large-scale synthetic generation (millions of cases):
   we use a low-order polynomial Galerkin/energy discretization (small dense system).
3) Stable and self-contained (NumPy only).

Physics model (synthetic, linear)
---------------------------------
Two lateral members (left/right) are modeled as Euler-Bernoulli beams with bending
stiffness EI_l, EI_r, subjected to lateral distributed loads q_l(z), q_r(z).

They are coupled by S connectors (springs/struts) at depths d_i:
  compatibility:  (w_r(d_i) - w_l(d_i)) - comp_i * N_i = 0
  => N_i = (w_r(d_i) - w_l(d_i)) / comp_i

Here comp_i is compliance (m/N). Spring stiffness k_i = 1/comp_i (N/m).
Coupling energy: 0.5 * Σ k_i * (w_r(d_i) - w_l(d_i))^2

Boundary conditions are embedded by construction using a basis that satisfies:
  w(0)=0  (top hinged / reference)
  w(L)=0, w'(L)=0  (bottom fixed)

This matches typical "top hinged, bottom fixed" option in the reference paper's
boundary conditions table, while remaining simple and stable.

Timoshenko switch (approx.)
---------------------------
If solver_in["beam"] == "timo", we mimic increased flexibility by scaling EI down
by a fixed factor (default 0.7). This is a *proxy* for shear deformation effects.
If you have a more faithful Timoshenko solver, you can replace this module as long
as you keep the same API and return keys.

Returned fields (SI)
--------------------
- wl, wr : deflection profiles in meters, shape (nz,)
- Ml, Mr : bending moment in N*m, shape (nz,)
- Vl, Vr : shear force in N, shape (nz,)
- Ns     : connector forces in N, shape (S,) padded (use mask to interpret)

Notes
-----
- q_l/q_r are treated as line loads (N/m). In the generators, they are produced
  from pressures (Pa) assuming unit width; the numerical scale remains consistent
  across the pipeline.
"""

from __future__ import annotations

from typing import Dict, Any
import numpy as np


# ------------------------ configuration ------------------------
_BASIS_M = 10           # number of basis functions per beam (small -> fast)
_EPS = 1e-12
_TIMO_EI_FACTOR = 0.70  # EI scaling for "timo" proxy


def _basis_matrix(z: np.ndarray, L: float, m: int) -> np.ndarray:
    """
    Build basis matrix B (nz,m) for w(z) = Σ a_k * b_k(z),
    with b_k(z) = g(z) * (z/L)^k, g(z)=z*(L-z)^2.

    This enforces: w(0)=0, w(L)=0, w'(L)=0 automatically.
    """
    z = z.astype(np.float64)
    xi = z / max(L, _EPS)
    g = z * (L - z) ** 2
    B = np.empty((z.shape[0], m), dtype=np.float64)
    p = np.ones_like(xi)
    for k in range(m):
        B[:, k] = g * p
        p = p * xi
    return B


def _second_derivative_fd(y: np.ndarray, dz: float) -> np.ndarray:
    """Second derivative along axis=0 for (nz, m) or (nz,) using central differences."""
    y = np.asarray(y, dtype=np.float64)
    out = np.zeros_like(y, dtype=np.float64)
    if y.ndim == 1:
        out[1:-1] = (y[:-2] - 2.0 * y[1:-1] + y[2:]) / (dz * dz)
    else:
        out[1:-1, :] = (y[:-2, :] - 2.0 * y[1:-1, :] + y[2:, :]) / (dz * dz)
    return out


def _third_derivative_grad(y: np.ndarray, dz: float) -> np.ndarray:
    """
    Third derivative for profiles (nz,) using successive np.gradient.
    This is robust enough for synthetic labels.
    """
    y = np.asarray(y, dtype=np.float64)
    y1 = np.gradient(y, dz, edge_order=1)
    y2 = np.gradient(y1, dz, edge_order=1)
    y3 = np.gradient(y2, dz, edge_order=1)
    return y3


def solve_case_si(solver_in: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """
    Parameters
    ----------
    solver_in keys (expected):
      x : (nz,) in [0,1]
      Lmax : float (m)
      EI_l, EI_r : float (N*m^2)
      q_l, q_r : (nz,) (N/m)  (pressure*unit-width)
      supports_depths : (S,) (m)
      supports_compliance : (S,) (m/N)
      supports_mask : (S,) {0,1}
      beam : 'euler' or 'timo' (optional)

    Returns
    -------
    dict with keys: wl, wr, Ml, Mr, Vl, Vr, Ns
    """
    x = np.asarray(solver_in["x"], dtype=np.float64)
    L = float(solver_in["Lmax"])
    nz = int(x.shape[0])
    z = x * L
    dz = float(z[1] - z[0]) if nz > 1 else 1.0

    EI_l = float(solver_in["EI_l"])
    EI_r = float(solver_in["EI_r"])
    ql = np.asarray(solver_in["q_l"], dtype=np.float64).reshape(nz)
    qr = np.asarray(solver_in["q_r"], dtype=np.float64).reshape(nz)

    depths = np.asarray(solver_in["supports_depths"], dtype=np.float64)
    comp = np.asarray(solver_in["supports_compliance"], dtype=np.float64)
    mask = np.asarray(solver_in["supports_mask"], dtype=np.float64)

    beam = str(solver_in.get("beam", "euler")).lower()
    if beam.startswith("timo"):
        EI_l_eff = EI_l * _TIMO_EI_FACTOR
        EI_r_eff = EI_r * _TIMO_EI_FACTOR
    else:
        EI_l_eff = EI_l
        EI_r_eff = EI_r

    m = int(solver_in.get("basis_m", _BASIS_M))
    m = max(6, min(16, m))

    # basis on grid (for quadrature) and at support points
    B = _basis_matrix(z, L, m)                      # (nz,m)
    B2 = _second_derivative_fd(B, dz)               # (nz,m)

    # Bending stiffness in coefficient space: K = EI * ∫ (b''_i b''_j) dz
    w = dz * np.ones((nz,), dtype=np.float64)
    Kb_l = (B2.T * w) @ B2 * EI_l_eff               # (m,m)
    Kb_r = (B2.T * w) @ B2 * EI_r_eff

    # Load vector: f = ∫ q(z) b(z) dz
    f_l = (B.T @ (ql * w))                          # (m,)
    f_r = (B.T @ (qr * w))

    # Coupling stiffness in coefficient space: Σ k_i * b(d_i)b(d_i)^T
    Ksup = np.zeros((m, m), dtype=np.float64)
    # Evaluate basis at connector depths
    # (snap depth to within [0,L])
    d_clip = np.clip(depths, 0.0, L)
    xi_d = d_clip / max(L, _EPS)
    g_d = d_clip * (L - d_clip) ** 2
    for i in range(depths.shape[0]):
        if mask[i] < 0.5:
            continue
        ci = float(comp[i])
        if ci <= _EPS:
            continue
        ki = 1.0 / ci  # N/m
        # b(d): (m,)
        bd = np.empty((m,), dtype=np.float64)
        p = 1.0
        for k in range(m):
            bd[k] = g_d[i] * p
            p *= xi_d[i]
        Ksup += ki * np.outer(bd, bd)

    # Solve 2m x 2m system
    A = np.zeros((2 * m, 2 * m), dtype=np.float64)
    A[:m, :m] = Kb_l + Ksup + 1e-12 * np.eye(m)
    A[m:, m:] = Kb_r + Ksup + 1e-12 * np.eye(m)
    A[:m, m:] = -Ksup
    A[m:, :m] = -Ksup
    rhs = np.concatenate([f_l, f_r], axis=0)

    coef = np.linalg.solve(A, rhs)
    a_l = coef[:m]
    a_r = coef[m:]

    wl = (B @ a_l).astype(np.float64)
    wr = (B @ a_r).astype(np.float64)

    # Connector forces (padded): N_i = (wr(d_i)-wl(d_i))/comp_i
    Ns = np.zeros_like(comp, dtype=np.float64)
    for i in range(depths.shape[0]):
        if mask[i] < 0.5:
            continue
        ci = float(comp[i])
        if ci <= _EPS:
            continue
        # evaluate at d_i using same basis eval
        bd = np.empty((m,), dtype=np.float64)
        p = 1.0
        for k in range(m):
            bd[k] = g_d[i] * p
            p *= xi_d[i]
        wl_i = float(bd @ a_l)
        wr_i = float(bd @ a_r)
        Ns[i] = (wr_i - wl_i) / ci

    # Moments/shears from numerical derivatives
    wll = _second_derivative_fd(wl, dz)
    wrr = _second_derivative_fd(wr, dz)
    Ml = (EI_l_eff * wll).astype(np.float64)   # N*m (up to sign)
    Mr = (EI_r_eff * wrr).astype(np.float64)

    Vl = (EI_l_eff * _third_derivative_grad(wl, dz)).astype(np.float64)  # N
    Vr = (EI_r_eff * _third_derivative_grad(wr, dz)).astype(np.float64)

    return {
        "wl": wl.astype(np.float32),
        "wr": wr.astype(np.float32),
        "Ml": Ml.astype(np.float32),
        "Mr": Mr.astype(np.float32),
        "Vl": Vl.astype(np.float32),
        "Vr": Vr.astype(np.float32),
        "Ns": Ns.astype(np.float32),
    }


if __name__ == "__main__":
    # Minimal sanity check
    nz = 256
    x = np.linspace(0, 1, nz, dtype=np.float32)
    L = 20.0
    z = x * L
    q = 20e3 * (z / L)  # linear load
    S = 12
    depths = np.linspace(3.0, 18.0, S).astype(np.float32)
    comp = (15.0 / (1e9)) * np.ones((S,), dtype=np.float32)  # span/EA
    mask = np.ones((S,), dtype=np.float32)

    out = solve_case_si({
        "x": x, "Lmax": L,
        "EI_l": 1e9, "EI_r": 1e9,
        "q_l": q.astype(np.float32), "q_r": q.astype(np.float32),
        "supports_depths": depths, "supports_compliance": comp, "supports_mask": mask,
        "beam": "euler",
    })
    for k, v in out.items():
        print(k, v.shape, float(np.nanmax(np.abs(v))))
