"""Helpers around the icp-lattice-calculator package."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

try:  # pragma: no cover - optional dependency wrapper
    from lattice_calculator import Lattice as _Lattice
except Exception:  # pragma: no cover
    _Lattice = None


@dataclass
class LatticeContext:
    """High-level convenience wrapper around :mod:`lattice_calculator`."""

    a: float
    b: float
    c: float
    alpha: float
    beta: float
    gamma: float
    orient1: Optional[Sequence[float]] = None
    orient2: Optional[Sequence[float]] = None

    def __post_init__(self):
        if _Lattice is None:  # pragma: no cover - environment guard
            raise ImportError(
                "icp-lattice-calculator is required for lattice operations"
            )
        self._lattice = _Lattice(
            a=self.a,
            b=self.b,
            c=self.c,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            orient1=self.orient1,
            orient2=self.orient2,
        )

    def q_magnitude(self, h: float, k: float, l: float) -> float:
        return float(self._lattice.calc_dhkl_star(h, k, l))

    def two_theta(self, wavelength: float, h: float, k: float, l: float) -> float:
        return float(self._lattice.calc_twotheta(wavelength, h, k, l))

    def reciprocal_vectors(self, h: Sequence[float], k: Sequence[float], l: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h_arr = np.asarray(h, dtype=float)
        k_arr = np.asarray(k, dtype=float)
        l_arr = np.asarray(l, dtype=float)
        return self._lattice.reciprocate(h_arr, k_arr, l_arr, 'latticestar', self._lattice)


def lattice_from_metadata(metadata) -> Optional[LatticeContext]:
    lattice = metadata.get("Lattice") if hasattr(metadata, "get") else None
    if not lattice:
        return None
    return LatticeContext(
        a=float(lattice.get("unit_cell_a", lattice.get("a", 1.0))),
        b=float(lattice.get("unit_cell_b", lattice.get("b", 1.0))),
        c=float(lattice.get("unit_cell_c", lattice.get("c", 1.0))),
        alpha=float(lattice.get("unit_cell_alpha", lattice.get("alpha", 90.0))),
        beta=float(lattice.get("unit_cell_beta", lattice.get("beta", 90.0))),
        gamma=float(lattice.get("unit_cell_gamma", lattice.get("gamma", 90.0))),
    )


__all__ = ["LatticeContext", "lattice_from_metadata"]
