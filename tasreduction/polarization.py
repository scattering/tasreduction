"""Polarization correction utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable

import numpy as np

from .dataset import TripleAxisScan

SPIN_STATES = ("++", "+-", "-+", "--")
STATE_TO_SIGN = {"+": 1.0, "-": -1.0}


@dataclass
class PolarizationConfig:
    """Instrument polarization efficiencies."""

    incident_polarization: float = 1.0
    analyzer_polarization: float = 1.0
    target_monitor: float | None = None


def _polarization_matrix(pi: float, pf: float) -> np.ndarray:
    matrix = np.zeros((4, 4), dtype=float)
    meas_states = [("+", "+"), ("+", "-"), ("-", "+"), ("-", "-")]
    cross_states = meas_states
    for row, (ci, ai) in enumerate(meas_states):
        for col, (si, sf) in enumerate(cross_states):
            matrix[row, col] = 0.25 * (1 + STATE_TO_SIGN[ci] * pi * STATE_TO_SIGN[si]) * (
                1 + STATE_TO_SIGN[ai] * pf * STATE_TO_SIGN[sf]
            )
    return matrix


def polarization_correct(
    channels: Dict[str, TripleAxisScan],
    config: PolarizationConfig,
) -> Dict[str, TripleAxisScan]:
    """Correct a set of spin-channel scans for finite polarizer efficiency.

    Parameters
    ----------
    channels:
        Mapping from spin state labels (``"++"``, ``"+-"``, ``"-+"``, ``"--"``)
        to the corresponding :class:`TripleAxisScan` objects.
    config:
        Polarization efficiencies for the incident and analyzer sides.

    Returns
    -------
    dict
        Dictionary mapping spin-state labels to corrected :class:`TripleAxisScan`
        objects containing the inferred cross sections.
    """

    missing = [state for state in SPIN_STATES if state not in channels]
    if missing:
        raise ValueError(f"Missing polarization channels: {', '.join(missing)}")

    base = next(iter(channels.values()))
    for state in SPIN_STATES:
        if not base.compatible_with(channels[state]):
            raise ValueError(f"Channel {state} is incompatible with the reference scan")

    target_monitor = (
        float(config.target_monitor)
        if config.target_monitor is not None
        else float(np.mean([np.mean(scan.monitor) for scan in channels.values()]))
    )

    matrix = _polarization_matrix(config.incident_polarization, config.analyzer_polarization)
    Minv = np.linalg.inv(matrix)

    corrected_counts = {state: np.zeros_like(base.counts) for state in SPIN_STATES}
    corrected_errors = {state: np.zeros_like(base.errors) for state in SPIN_STATES}

    for idx in range(base.axis.size):
        intensities = []
        variances = []
        for state in SPIN_STATES:
            scan = channels[state]
            monitor = np.clip(scan.monitor[idx], 1e-8, None)
            intensities.append(scan.counts[idx] / monitor)
            variances.append((scan.errors[idx] / monitor) ** 2)
        I = np.asarray(intensities)
        cov_I = np.diag(variances)
        S_rate = Minv @ I
        cov_S = Minv @ cov_I @ Minv.T
        for state_index, state in enumerate(SPIN_STATES):
            corrected_counts[state][idx] = S_rate[state_index] * target_monitor
            corrected_errors[state][idx] = np.sqrt(max(cov_S[state_index, state_index], 0.0)) * target_monitor

    corrected_scans: Dict[str, TripleAxisScan] = {}
    for state in SPIN_STATES:
        result = base.clone()
        result.counts = corrected_counts[state]
        result.errors = corrected_errors[state]
        result.monitor = np.full_like(base.monitor, target_monitor)
        result.metadata.set("SpinState", state)
        result.metadata.set("PolarizationCorrected", True)
        result.record_treatment(f"Polarization corrected for channel {state}")
        corrected_scans[state] = result
    return corrected_scans


__all__ = ["PolarizationConfig", "polarization_correct", "SPIN_STATES"]
