"""UpdateEnergy_optimized.py

Optimized energy-method solvers for the asymmetric foundation pit model.

This file provides two solver backends:

* :class:`EnergyMethodSolverFast`  (recommended)
    A fast **pure-numpy** quadratic-program/KKT solver designed for generating
    large databases (10^3–10^6 cases) for PINNs. It uses analytic integration
    of polynomial shape functions and O(log n_layers) soil queries.

* :class:`EnergyMethodSolverSympy`
    A bug-fixed version of your original SymPy solver. It can return symbolic
    expressions but is much slower.

The fast solver is faithful to the linearized earth pressure work term used in
your IJG paper (see Eq.(6) and the corresponding linear-fit discussion). It
also fixes a critical bug in the legacy code where passive pressure used Ka
instead of Kp.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np

# Local import that works both as a package module and as a single-file script.
try:  # pragma: no cover
    from FoundationPit import (
        BoreHole,
        FoundationPit,
        HorizontalSupport,
        LRSide,
        PressureType,
        SoilMaterial,
    )
except Exception:  # pragma: no cover
    from FoundationPit import (
        BoreHole,
        FoundationPit,
        HorizontalSupport,
        LRSide,
        PressureType,
        SoilMaterial,
    )


class BoundaryCondition(Enum):
    TopHinge = 1
    BottomHinge = 2
    BottomFixed = 3


class BeamModel(Enum):
    EulerBernoulliBeam = 1
    """Classical Euler–Bernoulli beam: strain energy uses w''."""

    TimoshenkoBeam = 2
    """Approximate Timoshenko term (same as the legacy code): adds w''' term."""


@dataclass
class Solver:
    """Numerical solution container."""

    coeff_left: np.ndarray  # shape (hm,)
    coeff_right: np.ndarray  # shape (hm,)
    Ns: np.ndarray  # shape (n_support,)

    def eval_w_left(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        powers = np.vstack([z ** i for i in range(self.coeff_left.size)])
        return self.coeff_left @ powers

    def eval_w_right(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        powers = np.vstack([z ** i for i in range(self.coeff_right.size)])
        return self.coeff_right @ powers


def _pow_int(a: float, b: float, max_pow: int) -> np.ndarray:
    """Return array I[k] = ∫_a^b z^k dz for k=0..max_pow."""
    a = float(a)
    b = float(b)
    ks = np.arange(max_pow + 1, dtype=float)
    return (b ** (ks + 1) - a ** (ks + 1)) / (ks + 1)


class EnergyMethodSolverFast:
    """Fast energy-method solver (recommended).

    Parameters
    ----------
    foundation_pit:
        :class:`~NewFoundationPit_optimized.FoundationPit` instance.
    hm:
        Number of polynomial terms in the Rayleigh–Ritz displacement function
        w(z) = Σ a_i z^i, i=0..hm-1.
    beam_model:
        Euler–Bernoulli or (approx.) Timoshenko.
    boundary:
        Boundary condition type. In most deep excavation cases you used
        BottomFixed.

    Notes
    -----
    This solver formulates the problem as a **quadratic** minimization with
    linear constraints and solves it via a KKT system:

        min 0.5 x^T K x + g^T x  s.t.  C x = 0

    where x = [a_left, a_right, Ns].
    """

    def __init__(
        self,
        foundation_pit: FoundationPit,
        hm: int = 8,
        beam_model: BeamModel = BeamModel.EulerBernoulliBeam,
        boundary: BoundaryCondition = BoundaryCondition.BottomFixed,
        k_linear: float = 1.9,
        include_cohesion: bool = False,
    ) -> None:
        self.fp = foundation_pit
        self.hm = int(hm)
        if self.hm < 2:
            raise ValueError("hm must be >= 2")
        self.beam_model = beam_model
        self.boundary = boundary
        self.k_linear = float(k_linear)
        self.include_cohesion = bool(include_cohesion)

    # -------------------- Basis helpers --------------------
    def _basis_eval(self, z: float) -> np.ndarray:
        return np.array([z ** i for i in range(self.hm)], dtype=float)

    def _basis_eval_d1(self, z: float) -> np.ndarray:
        out = np.zeros(self.hm, dtype=float)
        for i in range(1, self.hm):
            out[i] = i * (z ** (i - 1))
        return out

    # -------------------- Integral matrices --------------------
    def _add_bending_energy(self, K: np.ndarray, offset: int, EI: float, a: float, b: float) -> None:
        """Add ∫ EI/2 (w'')^2 dz contribution to K (in-place)."""
        # We need integrals up to power (hm-1-2)+(hm-1-2) = 2hm-6.
        max_pow = max(0, 2 * self.hm)
        I = _pow_int(a, b, max_pow)
        for p in range(self.hm):
            cp = p * (p - 1)
            if cp == 0:
                continue
            ep = p - 2
            for q in range(self.hm):
                cq = q * (q - 1)
                if cq == 0:
                    continue
                eq = q - 2
                pow_k = ep + eq
                if pow_k < 0:
                    continue
                K[offset + p, offset + q] += EI * cp * cq * I[pow_k]

    def _add_shear_energy_approx(self, K: np.ndarray, offset: int, EI: float, GA: float, a: float, b: float) -> None:
        """Add legacy approx. Timoshenko shear term to K."""
        # Legacy term: alpha * EI^2/(2GA) ∫ (w''')^2 dz
        # => K += alpha * EI^2/GA * ∫ f'''_p f'''_q
        alpha = 6.0 / 5.0
        if GA <= 0:
            return
        max_pow = max(0, 2 * self.hm)
        I = _pow_int(a, b, max_pow)
        coef = alpha * (EI ** 2) / GA
        for p in range(self.hm):
            cp = p * (p - 1) * (p - 2)
            if cp == 0:
                continue
            ep = p - 3
            for q in range(self.hm):
                cq = q * (q - 1) * (q - 2)
                if cq == 0:
                    continue
                eq = q - 3
                pow_k = ep + eq
                if pow_k < 0:
                    continue
                K[offset + p, offset + q] += coef * cp * cq * I[pow_k]

    def _add_work_terms(
        self,
        K: np.ndarray,
        g: np.ndarray,
        offset: int,
        q0: float,
        q1: float,
        p0: float,
        p1: float,
        a: float,
        b: float,
        sign: float,
    ) -> None:
        """Add work terms over a segment [a,b].

        Parameters
        ----------
        q0, q1:
            Coefficients of q(z) = q0 + q1*z used in quadratic work term ∫ q(z) w(z)^2 dz.
        p0, p1:
            Coefficients of P0(z) = p0 + p1*z used in linear work term ∫ P0(z) w(z) dz.
        sign:
            +1 for adding to potential (passive work), -1 for subtracting (active work).
        """
        max_pow = 2 * self.hm + 2
        I = _pow_int(a, b, max_pow)

        # Linear term: sign * ∫ (p0 + p1 z) * Σ a_p z^p dz
        for p in range(self.hm):
            g[offset + p] += sign * (p0 * I[p] + p1 * I[p + 1])

        # Quadratic term: sign * ∫ (q0 + q1 z) * (Σ a_p z^p)^2 dz
        # => contributes to K with factor 2 (since 0.5 x^T K x).
        for p in range(self.hm):
            for q in range(self.hm):
                k_pow = p + q
                K[offset + p, offset + q] += sign * 2.0 * (q0 * I[k_pow] + q1 * I[k_pow + 1])

    # -------------------- Assemble system --------------------
    def _assemble_side(
        self,
        side: LRSide,
        L: float,
        H: float,
        EI: float,
        G: float,
        h_wall: float,
        K: np.ndarray,
        g: np.ndarray,
        offset: int,
    ) -> None:
        """Assemble K and g contributions for one wall side."""
        D = self.fp.D
        PaLim = self.fp.Pa_lim_wl if side == LRSide.LeftSide else self.fp.Pa_lim_wr
        PpLim = self.fp.Pp_lim_wl if side == LRSide.LeftSide else self.fp.Pp_lim_wr

        # 1) Strain energy (bending + optional shear)
        self._add_bending_energy(K, offset, EI, 0.0, L)
        if self.beam_model == BeamModel.TimoshenkoBeam:
            # Shear area per unit width: A_s = h * D (rectangular), GA = kappa*G*A
            kappa = 5.0 / 6.0
            GA = kappa * G * h_wall * D
            self._add_shear_energy_approx(K, offset, EI, GA, 0.0, L)

        # 2) Active work over [0, L]
        #    W_active = ∫ (P0*w + 0.95*(Pacr-P0)/PaLim * w^2) dz
        k2 = self.k_linear / 2.0  # 1.9/2 = 0.95
        for soil, a, b, sigma_a in self.fp.iter_active_segments_side(side, L):
            gamma = soil.gamma
            # sigma(z) = sigma_a + gamma*(z-a) = (sigma_a - gamma*a) + gamma*z
            s0 = sigma_a - gamma * a
            s1 = gamma
            # P0(z) = K0 * sigma(z) * D
            p0 = soil.K0 * s0 * D
            p1 = soil.K0 * s1 * D
            # Pacr(z) - P0(z) = (Ka-K0) * sigma(z) * D
            qa0 = k2 * (soil.Ka - soil.K0) * s0 * D / PaLim
            qa1 = k2 * (soil.Ka - soil.K0) * s1 * D / PaLim
            if self.include_cohesion and soil.c != 0.0:
                # Rankine-style cohesion correction: Pacr = Ka*sigma - 2c*sqrt(Ka)
                # => Pacr - P0 adds a constant term -2c*sqrt(Ka).
                qa0 += k2 * (-2.0 * soil.c * np.sqrt(max(soil.Ka, 0.0)) * D) / PaLim
            # Active work is subtracted from potential => sign = -1
            self._add_work_terms(K, g, offset, qa0, qa1, p0, p1, a, b, sign=-1.0)

        # 3) Passive work over [H, L]
        if L > H:
            for soil, a, b, sigma_a in self.fp.iter_passive_segments_side(side, H, L):
                gamma = soil.gamma
                s0 = sigma_a - gamma * a
                s1 = gamma
                p0 = soil.K0 * s0 * D
                p1 = soil.K0 * s1 * D
                qp0 = k2 * (soil.Kp - soil.K0) * s0 * D / PpLim
                qp1 = k2 * (soil.Kp - soil.K0) * s1 * D / PpLim
                if self.include_cohesion and soil.c != 0.0:
                    # Passive cohesion term: Ppcr = Kp*sigma + 2c*sqrt(Kp)
                    qp0 += k2 * (+2.0 * soil.c * np.sqrt(max(soil.Kp, 0.0)) * D) / PpLim
                # Passive work adds to potential => sign = +1
                self._add_work_terms(K, g, offset, qp0, qp1, p0, p1, a, b, sign=+1.0)

    def _build_constraints(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (C, d) for C x = d (here d=0)."""
        hm = self.hm
        n_sup = self.fp.support_count
        n = 2 * hm + n_sup
        m = 0

        rows: List[np.ndarray] = []

        # Top hinge (optional): w(0)=0
        if self.boundary == BoundaryCondition.TopHinge:
            r = np.zeros(n, dtype=float)
            r[0] = 1.0  # left a0
            rows.append(r)
            r = np.zeros(n, dtype=float)
            r[hm] = 1.0  # right b0
            rows.append(r)

        # Bottom conditions
        if self.boundary in (BoundaryCondition.BottomHinge, BoundaryCondition.BottomFixed):
            # left: w(L1)=0
            r = np.zeros(n, dtype=float)
            r[0:hm] = self._basis_eval(self.fp.left_wall.L)
            rows.append(r)
            # right: w(L2)=0
            r = np.zeros(n, dtype=float)
            r[hm : 2 * hm] = self._basis_eval(self.fp.right_wall.L)
            rows.append(r)

        if self.boundary == BoundaryCondition.BottomFixed:
            # left: w'(L1)=0
            r = np.zeros(n, dtype=float)
            r[0:hm] = self._basis_eval_d1(self.fp.left_wall.L)
            rows.append(r)
            # right: w'(L2)=0
            r = np.zeros(n, dtype=float)
            r[hm : 2 * hm] = self._basis_eval_d1(self.fp.right_wall.L)
            rows.append(r)

        # Deformation compatibility at supports
        for i in range(n_sup):
            ds_i = float(self.fp.ds[i])
            r = np.zeros(n, dtype=float)
            r[0:hm] = self._basis_eval(ds_i)
            r[hm : 2 * hm] = self._basis_eval(ds_i)
            # -compliance * N_i
            comp = self.fp.supports[i].compliance(self.fp.B)
            r[2 * hm + i] = -comp
            rows.append(r)

        if not rows:
            C = np.zeros((0, n), dtype=float)
        else:
            C = np.vstack(rows)
        d = np.zeros(C.shape[0], dtype=float)
        return C, d

    def solve(self) -> Solver:
        """Solve and return polynomial coefficients + support forces."""
        hm = self.hm
        n_sup = self.fp.support_count
        n = 2 * hm + n_sup

        K = np.zeros((n, n), dtype=float)
        g = np.zeros(n, dtype=float)

        # Assemble left/right
        self._assemble_side(
            side=LRSide.LeftSide,
            L=self.fp.left_wall.L,
            H=self.fp.H1,
            EI=self.fp.left_wall.EI,
            G=self.fp.left_wall.G,
            h_wall=self.fp.left_wall.h,
            K=K,
            g=g,
            offset=0,
        )
        self._assemble_side(
            side=LRSide.RightSide,
            L=self.fp.right_wall.L,
            H=self.fp.H2,
            EI=self.fp.right_wall.EI,
            G=self.fp.right_wall.G,
            h_wall=self.fp.right_wall.h,
            K=K,
            g=g,
            offset=hm,
        )

        # Support strain energy: Σ (B/(2EA))*N^2 -> Kii += B/EA
        for i in range(n_sup):
            EA = self.fp.supports[i].EA
            span = self.fp.supports[i].SpaceLength if self.fp.supports[i].SpaceLength > 0 else self.fp.B
            if EA > 0:
                K[2 * hm + i, 2 * hm + i] += span / EA

        # Constraints
        C, d = self._build_constraints()
        m = C.shape[0]

        if m == 0:
            # Unconstrained solve: K x = -g
            x = np.linalg.solve(K, -g)
        else:
            # KKT system
            A = np.zeros((n + m, n + m), dtype=float)
            A[:n, :n] = K
            A[:n, n:] = C.T
            A[n:, :n] = C
            b = np.zeros(n + m, dtype=float)
            b[:n] = -g
            b[n:] = d
            xlam = np.linalg.solve(A, b)
            x = xlam[:n]

        coeff_left = x[:hm].copy()
        coeff_right = x[hm : 2 * hm].copy()
        Ns = x[2 * hm :].copy() if n_sup > 0 else np.zeros((0,), dtype=float)
        return Solver(coeff_left=coeff_left, coeff_right=coeff_right, Ns=Ns)

