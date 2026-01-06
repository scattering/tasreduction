"""Resolution utilities wrapping the legacy python calculator."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

from .metadata import TripleAxisMetadata

try:  # pragma: no cover - optional dependency
    from rescalculator import rescalc
    from lattice_calculator import Lattice as _Lattice
except Exception:  # pragma: no cover
    rescalc = None
    _Lattice = None


def resolution_available() -> bool:
    return rescalc is not None and _Lattice is not None


def _build_lattice(metadata: TripleAxisMetadata):
    lattice = metadata.get("Lattice")
    if lattice is None:
        raise ValueError("Lattice parameters missing from metadata")
    return _Lattice(
        a=float(lattice.get("unit_cell_a", lattice.get("a", 1.0))),
        b=float(lattice.get("unit_cell_b", lattice.get("b", 1.0))),
        c=float(lattice.get("unit_cell_c", lattice.get("c", 1.0))),
        alpha=float(lattice.get("unit_cell_alpha", lattice.get("alpha", 90.0))),
        beta=float(lattice.get("unit_cell_beta", lattice.get("beta", 90.0))),
        gamma=float(lattice.get("unit_cell_gamma", lattice.get("gamma", 90.0))),
    )


def _collimator_value(value: Optional[Any]) -> float:
    if value is None:
        return 50.0
    if isinstance(value, str):
        try:
            return float(value.split()[0])
        except Exception:
            return 50.0
    return float(value)


def build_resolution_setup(scan, *, efixed: Optional[float] = None) -> Dict[str, Any]:
    inst = scan.instrument
    meta = scan.metadata if isinstance(scan.metadata, TripleAxisMetadata) else TripleAxisMetadata.from_mapping(scan.metadata)
    fixed_energy = efixed if efixed is not None else meta.get("FixedE")
    if fixed_energy is None:
        fixed_energy = 14.7
    analyzer_mode = meta.get("AnalyzerDetectorMode") or inst.analyzer.detector_mode or "psd"
    mono_tau = meta.get("MonochromatorTau") or "pg(002)"
    ana_tau = meta.get("AnalyzerTau") or "pg(002)"
    setup = {
        "hcol": [
            _collimator_value(inst.collimators.premonochromator),
            _collimator_value(inst.collimators.postmonochromator),
            _collimator_value(inst.collimators.preanalyzer),
            _collimator_value(inst.collimators.postanalyzer),
        ],
        "vcol": [50.0, 50.0, 50.0, 50.0],
        "mono": {
            "mosaic": float(inst.monochromator.horizontal_focus or 30.0),
            "tau": mono_tau,
        },
        "ana": {
            "mosaic": float(inst.analyzer.focus_mode or 30.0),
            "tau": ana_tau,
            "mode": analyzer_mode,
        },
        "sample": {
            "shape": np.eye(3),
        },
        "efixed": float(fixed_energy),
        "dir1": 1,
        "dir2": 1,
    }
    return setup


def compute_resolution(scan, q_vectors: Sequence[Sequence[float]], energy: Sequence[float], *, setup: Optional[Dict[str, Any]] = None):
    if not resolution_available():  # pragma: no cover - environment guard
        raise ImportError("rescalculator and icp-lattice-calculator are required for resolution calculations")
    lattice = _build_lattice(scan.metadata)
    engine = rescalc.rescalculator(lattice)
    exp = setup or build_resolution_setup(scan)
    q_array = np.asarray(q_vectors, dtype=float)
    energy_array = np.asarray(energy, dtype=float)
    return engine.ResMat(q_array, energy_array, [exp])


__all__ = ["resolution_available", "build_resolution_setup", "compute_resolution"]
