"""NewFoundationPit_optimized.py

This module is an optimized and more robust variant of the original
`NewFoundationPit.py` you uploaded.

Design goals
------------
* **Speed**: provide O(log n)-time vertical stress queries and fast layer
  segmentation utilities.
* **Correctness**: fix several bugs (angle units, Ka/Kp usage downstream,
  missing/typo attributes) and make unit conventions explicit.
* **Dataset readiness**: make it easy to generate large synthetic databases
  for PINN training.

Unit conventions (recommended)
------------------------------
* Soil unit weight ``gamma``: kN/m^3 (or N/m^3) as a **volumetric** unit weight.
* Surcharge/overload ``q``: kPa (kN/m^2).
* All pressures/stresses returned by ``BoreHole``/``FoundationPit`` methods are
  **stress** (kPa). The conversion to line load (kN/m) is done by multiplying
  by out-of-plane width ``D`` (m) in the solver.

If your legacy code previously mixed stress and line-load, this file will help
you keep them separated, which is important for accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Iterable, List, Optional, Tuple

import math


class Material:
    """Base class of materials."""

    def __init__(self, name: str, gamma: float, E: float) -> None:
        self.name = name
        self.gamma = float(gamma)
        self.E = float(E)

    @staticmethod
    def loads(instance: Dict) -> "Material":
        return Material(instance["name"], instance["gamma"], instance["E"])

    def to_dict(self) -> Dict:
        return self.__dict__.copy()


class ConcreteMaterial(Material):
    """Concrete-like material."""

    def __init__(self, name: str, gamma: float, E: float, v: float, G: Optional[float] = None) -> None:
        super().__init__(name, gamma, E)
        self.v = float(v)
        self.G = float(G) if G is not None else float(E) / (2.0 * (1.0 + float(v)))

    @staticmethod
    def loads(instance: Dict) -> "ConcreteMaterial":
        return ConcreteMaterial(
            name=instance["name"],
            gamma=instance["gamma"],
            E=instance["E"],
            v=instance["v"],
            G=instance.get("G", None),
        )


class SupportMaterial(Material):
    """Material for struts/anchors."""

    def __init__(self, name: str, gamma: float, E: float, A: float) -> None:
        super().__init__(name, gamma, E)
        self.A = float(A)
        self.EA = float(E) * float(A)

    @staticmethod
    def loads(instance: Dict) -> "SupportMaterial":
        return SupportMaterial(instance["name"], instance["gamma"], instance["E"], instance["A"])


class EarthType(Enum):
    Rankine = 1
    Coulomb = 2


class SoilMaterial(Material):
    """Soil layer parameters.

    Angles are provided in **degrees**.
    """

    def __init__(
        self,
        name: str,
        gamma: float,
        E: float,
        phi: float,
        c: float = 0.0,
        sandy: bool = True,
        varepsilon: float = 0.0,
        varphi: float = 0.0,
        alpha: float = 0.0,
    ) -> None:
        super().__init__(name, gamma, E)
        self.phi = float(phi)  # degrees
        self.c = float(c)
        self.sandy = bool(sandy)

        # Coulomb extra angles (degrees)
        self.varepsilon = float(varepsilon)
        self.varphi = float(varphi)
        self.alpha = float(alpha)

        # At-rest coefficient (commonly used empirical form)
        phi_rad = math.radians(self.phi)
        self.K0 = (1.0 - math.sin(phi_rad)) if self.sandy else (0.95 - math.sin(phi_rad))

        # Default Ka/Kp using Coulomb with provided angles.
        self.Ka = self.get_Ka(self.phi, EarthType.Coulomb)
        self.Kp = self.get_Kp(self.phi, EarthType.Coulomb)

        # Convenience: an "equivalent" friction angle placeholder.
        # (In many derivations, phi_d depends on effective stress; keep as phi for storage.)
        self.phid = float(self.phi)

    def _rad_angles(self, phi_deg: float) -> Tuple[float, float, float, float]:
        """Return (phi, varepsilon, varphi, alpha) in radians."""
        return (
            math.radians(phi_deg),
            math.radians(self.varepsilon),
            math.radians(self.varphi),
            math.radians(self.alpha),
        )

    def get_Ka(self, phi: float, type: EarthType) -> float:
        """Active earth pressure coefficient."""
        phi_r, eps_r, varphi_r, alpha_r = self._rad_angles(phi)
        if type == EarthType.Rankine:
            return math.tan(math.pi / 4.0 - phi_r / 2.0) ** 2
        # Coulomb
        # Reference form consistent with the original code, but with angle-unit fixes.
        # NOTE: for unusual angle combinations, the sqrt argument can become negative.
        num = math.sin(phi_r + varphi_r) * math.sin(phi_r - alpha_r)
        den = math.cos(eps_r + varphi_r) * math.cos(eps_r - alpha_r)
        if den <= 0.0 or num <= 0.0:
            # Fallback to Rankine if geometry is not admissible.
            return math.tan(math.pi / 4.0 - phi_r / 2.0) ** 2
        A = math.sqrt(num / den)
        return (math.cos(phi_r - eps_r) ** 2) / (
            (math.cos(eps_r) ** 2) * math.cos(eps_r + varphi_r) * (1.0 + A) ** 2
        )

    def get_Kp(self, phi: float, type: EarthType) -> float:
        """Passive earth pressure coefficient."""
        phi_r, eps_r, varphi_r, alpha_r = self._rad_angles(phi)
        if type == EarthType.Rankine:
            return math.tan(math.pi / 4.0 + phi_r / 2.0) ** 2
        # Coulomb
        num = math.sin(phi_r + varphi_r) * math.sin(phi_r + alpha_r)
        den = math.cos(eps_r - varphi_r) * math.cos(eps_r - alpha_r)
        if den <= 0.0 or num <= 0.0:
            return math.tan(math.pi / 4.0 + phi_r / 2.0) ** 2
        B = math.sqrt(num / den)
        # Avoid division by zero when B -> 1
        denom = (math.cos(eps_r) ** 2) * math.cos(eps_r - varphi_r) * (1.0 - B) ** 2
        if denom <= 0.0:
            return math.tan(math.pi / 4.0 + phi_r / 2.0) ** 2
        return (math.cos(phi_r + eps_r) ** 2) / denom

    @staticmethod
    def loads(instance: Dict) -> "SoilMaterial":
        # Be tolerant to legacy key typos.
        eps = instance.get("varepsilon", None)
        if eps is None:
            # Some legacy JSON may have a typo without the leading 'v'.
            eps = instance.get("arepsilon", None)
        if eps is None:
            eps = instance.get("epsilon", None)
        if eps is None:
            eps = 0.0

        return SoilMaterial(
            name=instance["name"],
            gamma=instance["gamma"],
            E=instance["E"],
            phi=instance["phi"],
            c=instance.get("c", 0.0),
            sandy=instance.get("sandy", True),
            varepsilon=float(eps),
            varphi=instance.get("varphi", 0.0),
            alpha=instance.get("alpha", 0.0),
        )

    def to_dict(self) -> Dict:
        obj = self.__dict__.copy()
        return obj


class SupportType(Enum):
    """Only used for dataset generation / bookkeeping."""

    Strut = 1
    Anchor = 2
    Spring = 3


class HorizontalSupport:
    """Horizontal support element.

    Notes
    -----
    * The original formulation uses axial stiffness EA and a span length.
    * The compatibility equation can be expressed using **compliance**
      (displacement per unit force) = span / EA.
    """

    def __init__(
        self,
        material: SupportMaterial,
        spaceLength: float,
        support_type: SupportType = SupportType.Strut,
        k_spring: Optional[float] = None,
    ) -> None:
        self.Material = material
        self.SpaceLength = float(spaceLength)
        self.Type = support_type
        # Optional direct spring stiffness (kN/m per m out-of-plane).
        self.k_spring = float(k_spring) if k_spring is not None else None
        # Result: axial force
        self.N: Optional[float] = None

    @property
    def EA(self) -> float:
        return float(self.Material.EA)

    def compliance(self, default_span: float) -> float:
        """Return compliance δ/F used in compatibility equation."""
        if self.k_spring is not None and self.k_spring > 0.0:
            return 1.0 / self.k_spring
        span = self.SpaceLength if self.SpaceLength > 0.0 else float(default_span)
        if self.EA <= 0.0:
            raise ValueError("Support EA must be positive.")
        return span / self.EA

    @staticmethod
    def loads(instance: Dict) -> "HorizontalSupport":
        material = SupportMaterial.loads(instance["Material"])
        space_length = instance.get("SpaceLength", instance.get("spaceLength", 0.0))
        support_type = SupportType[instance.get("Type", "Strut")] if "Type" in instance else SupportType.Strut
        k_spring = instance.get("k_spring", None)
        obj = HorizontalSupport(material, space_length, support_type=support_type, k_spring=k_spring)
        obj.N = instance.get("N", None)
        return obj

    def to_dict(self) -> Dict:
        obj = self.__dict__.copy()
        obj["Material"] = self.Material.to_dict()
        obj["Type"] = self.Type.name
        return obj


@dataclass(frozen=True)
class LayerInterval:
    top: float
    bottom: float

    @property
    def thickness(self) -> float:
        return float(self.bottom - self.top)


class BoreHole:
    """Soil profile with multiple layers.

    The profile supports fast vertical-stress queries and returns layers
    sorted by depth.
    """

    def __init__(self, soils: List[SoilMaterial], intervals: List[Dict]) -> None:
        if len(soils) != len(intervals):
            raise ValueError("The lengths of soils and intervals must be equal!")

        layers: List[Tuple[SoilMaterial, LayerInterval]] = []
        for s, itv in zip(soils, intervals):
            layers.append((s, LayerInterval(float(itv["top"]), float(itv["bottom"]))))
        layers.sort(key=lambda x: x[1].top)
        self._layers = layers

        # Cache arrays for fast queries.
        self._tops = [itv.top for _, itv in self._layers]
        self._bottoms = [itv.bottom for _, itv in self._layers]
        self._gammas = [soil.gamma for soil, _ in self._layers]

        # Prefix vertical stress at each layer top due to self-weight (no surcharge).
        self._sigma_v_at_top: List[float] = [0.0]
        for k in range(1, len(self._layers)):
            prev_soil, prev_itv = self._layers[k - 1]
            self._sigma_v_at_top.append(self._sigma_v_at_top[k - 1] + prev_soil.gamma * prev_itv.thickness)

        # Extend last to speed edge handling.
        self._max_depth = self._bottoms[-1] if self._bottoms else 0.0

    @property
    def soils(self) -> List[Dict]:
        """Backward-compatible representation used by the legacy solver."""
        out = []
        for soil, itv in self._layers:
            out.append({"soil": soil, "interval": {"top": itv.top, "bottom": itv.bottom}})
        return out

    def layer_count(self) -> int:
        return len(self._layers)

    def get_soil_by_depth(self, depth: float) -> SoilMaterial:
        idx = self.get_layer_index(depth)
        if idx < 0:
            return self._layers[0][0]
        return self._layers[idx][0]

    def get_layer_index(self, depth: float) -> int:
        """Return layer index such that top <= depth <= bottom."""
        if not self._layers:
            return -1
        if depth <= self._tops[0]:
            return 0
        # Binary search over bottoms
        lo, hi = 0, len(self._bottoms) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if depth < self._tops[mid]:
                hi = mid - 1
            elif depth > self._bottoms[mid]:
                lo = mid + 1
            else:
                return mid
        return len(self._layers) - 1

    def sigma_v_total(self, depth: float) -> float:
        """Vertical effective stress (self-weight only) at depth (kPa).

        This assumes saturated effects etc. are already folded into ``gamma``
        if needed.
        """
        if not self._layers:
            return 0.0
        if depth <= 0.0:
            return 0.0
        idx = self.get_layer_index(depth)
        soil, itv = self._layers[idx]
        sigma_top = self._sigma_v_at_top[idx]
        return sigma_top + soil.gamma * (depth - itv.top)

    def iter_segments(self, z0: float, z1: float) -> Iterable[Tuple[int, float, float]]:
        """Iterate (layer_index, a, b) covering [z0, z1] with layer boundaries."""
        if z1 <= z0:
            return
        if not self._layers:
            return
        a = float(max(0.0, z0))
        b = float(z1)
        idx = self.get_layer_index(a)
        while a < b - 1e-12:
            soil, itv = self._layers[idx]
            seg_end = min(b, itv.bottom)
            yield idx, a, seg_end
            a = seg_end
            if a >= b - 1e-12:
                break
            idx = min(idx + 1, len(self._layers) - 1)

    def get_average_soil(self) -> SoilMaterial:
        """Thickness-weighted average soil (coarse approximation)."""
        if not self._layers:
            return SoilMaterial("Average", 0.0, 0.0, 0.0)
        total_thk = sum(itv.thickness for _, itv in self._layers)
        if total_thk <= 0.0:
            return self._layers[0][0]
        gamma = sum(soil.gamma * itv.thickness for soil, itv in self._layers) / total_thk
        E = sum(soil.E * itv.thickness for soil, itv in self._layers) / total_thk
        phi = sum(soil.phi * itv.thickness for soil, itv in self._layers) / total_thk
        c = sum(soil.c * itv.thickness for soil, itv in self._layers) / total_thk
        varepsilon = sum(soil.varepsilon * itv.thickness for soil, itv in self._layers) / total_thk
        varphi = sum(soil.varphi * itv.thickness for soil, itv in self._layers) / total_thk
        alpha = sum(soil.alpha * itv.thickness for soil, itv in self._layers) / total_thk
        return SoilMaterial(
            name="Average soil",
            gamma=gamma,
            E=E,
            phi=phi,
            c=c,
            sandy=True,
            varepsilon=varepsilon,
            varphi=varphi,
            alpha=alpha,
        )

    @staticmethod
    def loads(instance: List[Dict]) -> "BoreHole":
        soils: List[SoilMaterial] = []
        intervals: List[Dict] = []
        for item in instance:
            soils.append(SoilMaterial.loads(item["soil"]))
            intervals.append(item["interval"])
        return BoreHole(soils, intervals)

    def to_dict(self) -> List[Dict]:
        out: List[Dict] = []
        for soil, itv in self._layers:
            out.append({"soil": soil.to_dict(), "interval": {"top": itv.top, "bottom": itv.bottom}})
        return out


class UndergroundDiaphragmWall:
    """Retaining wall / diaphragm wall."""

    def __init__(self, L: float, h: float, material: ConcreteMaterial) -> None:
        self.L = float(L)  # embedment depth / length (m)
        self.h = float(h)  # thickness (m)
        self.Material = material
        self.E = float(material.E)
        self.G = float(material.G)
        # Second moment of area per unit out-of-plane width (plane strain): I = h^3/12
        self.I = self.h ** 3 / 12.0
        self.EI = self.E * self.I
        # Timoshenko shear correction factor (rectangular section)
        self.kar = 5.0 / 6.0
        # Excavation depth (used downstream)
        self.H = 0.0

    def set_H(self, H: float) -> None:
        self.H = float(H)

    @staticmethod
    def loads(instance: Dict) -> "UndergroundDiaphragmWall":
        material = ConcreteMaterial.loads(instance["Material"])
        return UndergroundDiaphragmWall(instance["L"], instance["h"], material)

    def to_dict(self) -> Dict:
        obj = self.__dict__.copy()
        obj["Material"] = self.Material.to_dict()
        return obj


class LRSide(Enum):
    LeftSide = 1
    RightSide = 2


class PressureType(Enum):
    Pa = 1
    Pp = 2


class FoundationPit:
    """All parameters of a (2D) foundation pit with two retaining walls."""

    def __init__(
        self,
        left_wall: UndergroundDiaphragmWall,
        right_wall: UndergroundDiaphragmWall,
        H1: float,
        H2: float,
        supports: List[HorizontalSupport],
        support_count: int,
        ds: Optional[List[float]],
        B: float,
        D: float,
        bore_hole: BoreHole,
        Palim: float = 0.005,
        Pplim: float = 0.05,
        left_over_load: float = 0.0,
        right_over_load: float = 0.0,
        left_strength_load: float = 0.0,
        right_strength_load: float = 0.0,
    ) -> None:
        self.left_wall = left_wall
        self.right_wall = right_wall

        self.H1 = float(H1)
        self.H2 = float(H2)
        self.excave_depth = {LRSide.LeftSide: self.H1, LRSide.RightSide: self.H2}
        self.left_wall.set_H(self.H1)
        self.right_wall.set_H(self.H2)

        self.support_count = int(support_count)
        self.supports = list(supports)

        self.B = float(B)  # pit width (used in compatibility)
        self.D = float(D)  # out-of-plane width for converting stress->line load

        self.bore_hole = bore_hole
        self.average_soil = bore_hole.get_average_soil()

        self.ds = list(ds) if ds is not None else [3.0 * i for i in range(self.support_count)]

        self.update_lim(Palim=Palim, Pplim=Pplim)

        # Surcharge loads (stress, kPa)
        self.left_over_load = float(left_over_load)
        self.right_over_load = float(right_over_load)
        # Additional vertical stress used for passive-side calculation (stress, kPa)
        self.left_strength_load = float(left_strength_load)
        self.right_strength_load = float(right_strength_load)

    def update_lim(self, Palim: float = 0.005, Pplim: float = 0.05) -> None:
        """Update ultimate displacement ratios (dimensionless)."""
        self.Pa_lim = float(Palim)
        self.Pp_lim = float(Pplim)
        self.Pa_lim_wl = self.left_wall.L * self.Pa_lim
        self.Pp_lim_wl = self.left_wall.L * self.Pp_lim
        self.Pa_lim_wr = self.right_wall.L * self.Pa_lim
        self.Pp_lim_wr = self.right_wall.L * self.Pp_lim

    # --- Loads (stress) ---
    def get_overload_stress(self, side: LRSide) -> float:
        return self.left_over_load if side == LRSide.LeftSide else self.right_over_load

    def get_strength_load_stress(self, side: LRSide) -> float:
        return self.left_strength_load if side == LRSide.LeftSide else self.right_strength_load

    # --- Soil stress helpers ---
    def sigma_v_active(self, depth: float, side: LRSide) -> float:
        """Vertical stress for active pressure side (kPa)."""
        return self.bore_hole.sigma_v_total(depth) + self.get_overload_stress(side)

    def sigma_v_passive(self, depth: float, side: LRSide) -> float:
        """Vertical stress for passive pressure (relative to excavation surface) (kPa)."""
        H = self.excave_depth[side]
        if depth <= H:
            return 0.0
        return (self.bore_hole.sigma_v_total(depth) - self.bore_hole.sigma_v_total(H)) + self.get_strength_load_stress(side)

    def get_soil_layer(self, depth: float) -> int:
        return self.bore_hole.get_layer_index(depth)

    # --- Segment iterators used by fast solver ---
    def iter_active_segments(self, L: float) -> Iterable[Tuple[SoilMaterial, float, float, float]]:
        """Yield (soil, a, b, sigma_a) for active zone over [0, L].

        sigma_a is vertical stress (kPa) at the segment start ``a`` including surcharge.
        """
        for idx, a, b in self.bore_hole.iter_segments(0.0, float(L)):
            soil = self.bore_hole._layers[idx][0]
            sigma_a = self.sigma_v_active(a, LRSide.LeftSide)  # side surcharge will be handled upstream if needed
            # NOTE: surcharge is side-dependent; fast solver will supply correct side.
            yield soil, a, b, sigma_a

    def iter_active_segments_side(self, side: LRSide, L: float) -> Iterable[Tuple[SoilMaterial, float, float, float]]:
        for idx, a, b in self.bore_hole.iter_segments(0.0, float(L)):
            soil = self.bore_hole._layers[idx][0]
            sigma_a = self.sigma_v_active(a, side)
            yield soil, a, b, sigma_a

    def iter_passive_segments_side(self, side: LRSide, H: float, L: float) -> Iterable[Tuple[SoilMaterial, float, float, float]]:
        """Yield (soil, a, b, sigma_a) for passive zone over [H, L].

        sigma_a is vertical stress (kPa) at segment start a, measured from excavation surface.
        """
        H = float(H)
        L = float(L)
        if L <= H:
            return
        for idx, a, b in self.bore_hole.iter_segments(H, L):
            soil = self.bore_hole._layers[idx][0]
            sigma_a = self.sigma_v_passive(a, side)
            yield soil, a, b, sigma_a

    # --- Serialization ---
    @staticmethod
    def loads(instance: Dict) -> "FoundationPit":
        H1 = instance["ExcavaDepth"]["LeftSide"]
        H2 = instance["ExcavaDepth"]["RightSide"]
        left_wall = UndergroundDiaphragmWall.loads(instance["LeftWall"])
        right_wall = UndergroundDiaphragmWall.loads(instance["RightWall"])
        supports = [HorizontalSupport.loads(i) for i in instance.get("Supports", [])]
        support_count = instance.get("SupportCount", len(supports))
        ds = instance.get("ds", None)
        B = instance["B"]
        D = instance.get("D", 1.0)
        borehole = BoreHole.loads(instance["BoreHole"])
        return FoundationPit(
            left_wall=left_wall,
            right_wall=right_wall,
            H1=H1,
            H2=H2,
            supports=supports,
            support_count=support_count,
            ds=ds,
            B=B,
            D=D,
            bore_hole=borehole,
            Palim=instance.get("Palim", 0.005),
            Pplim=instance.get("Pplim", 0.05),
            left_over_load=instance.get("LeftOverLoad", 0.0),
            right_over_load=instance.get("RightOverLoad", 0.0),
            left_strength_load=instance.get("LeftStrengthLoad", 0.0),
            right_strength_load=instance.get("RightStrengthLoad", 0.0),
        )

    def to_dict(self) -> Dict:
        obj = self.__dict__.copy()
        obj["LeftWall"] = self.left_wall.to_dict()
        obj["RightWall"] = self.right_wall.to_dict()
        obj["Supports"] = [i.to_dict() for i in self.supports]
        obj["BoreHole"] = self.bore_hole.to_dict()
        obj["AverageSoil"] = self.average_soil.to_dict()
        obj["ExcavaDepth"] = {"LeftSide": self.H1, "RightSide": self.H2}
        return obj
