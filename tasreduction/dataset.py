from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .instrument import TripleAxisInstrument
from .metadata import TripleAxisMetadata
from .uncertainty import Measurement

BOLTZMANN = 0.086173324  # meV/K


def _ensure_array(values):
    if values is None:
        return None
    if isinstance(values, np.ndarray):
        return values
    return np.asarray(values)


@dataclass
class TripleAxisScan:
    instrument: TripleAxisInstrument
    axis: np.ndarray
    counts: np.ndarray
    errors: np.ndarray
    monitor: np.ndarray
    time: Optional[np.ndarray] = None
    metadata: TripleAxisMetadata = field(default_factory=TripleAxisMetadata)
    spectator_channels: Dict[str, np.ndarray] = field(default_factory=dict)
    treatments: List[str] = field(default_factory=list)

    def __post_init__(self):
        if not isinstance(self.metadata, TripleAxisMetadata):
            source = self.metadata or {}
            self.metadata = TripleAxisMetadata.from_mapping(source)

    def clone(self) -> "TripleAxisScan":
        return TripleAxisScan(
            instrument=self.instrument.clone(),
            axis=self.axis.copy(),
            counts=self.counts.copy(),
            errors=self.errors.copy(),
            monitor=self.monitor.copy(),
            time=None if self.time is None else self.time.copy(),
            metadata=TripleAxisMetadata.from_mapping(self.metadata.as_dict()),
            spectator_channels={k: v.copy() for k, v in self.spectator_channels.items()},
            treatments=list(self.treatments),
        )

    def record_treatment(self, description: str):
        self.treatments.append(description)

    def add_spectator_channel(self, name: str, values):
        array = _ensure_array(values)
        if array is None:
            return
        if array.shape[0] != self.axis.shape[0]:
            raise ValueError("Spectator channel length mismatch")
        self.spectator_channels[name] = array

    def interpolate_spectators(self, new_axis: np.ndarray):
        for key, data in list(self.spectator_channels.items()):
            if data.size == 0:
                continue
            interp = np.interp(new_axis, self.axis, data, left=data[0], right=data[-1])
            self.spectator_channels[key] = interp

    def normalize_to_monitor(self, target_monitor: Optional[float] = None):
        if target_monitor is None:
            target_monitor = float(np.mean(self.monitor))
        scale = target_monitor / np.clip(self.monitor, 1e-8, None)
        measurement = Measurement.from_counts_errors(self.counts, self.errors)
        measurement.scale_inplace(scale)
        self.counts = measurement.values
        self.errors = measurement.errors
        self.monitor[:] = target_monitor
        self.record_treatment(f"Normalized to monitor {target_monitor:.3f}")

    def normalize_to_time(self, target_time: Optional[float] = None):
        if self.time is None:
            raise ValueError("Time channel missing")
        if target_time is None:
            target_time = float(np.mean(self.time))
        scale = target_time / np.clip(self.time, 1e-8, None)
        measurement = Measurement.from_counts_errors(self.counts, self.errors)
        measurement.scale_inplace(scale)
        self.counts = measurement.values
        self.errors = measurement.errors
        self.time[:] = target_time
        self.record_treatment(f"Normalized to time {target_time:.3f}")

    def monitor_correction(self, coefficients: Sequence[float]):
        coeffs = np.asarray(coefficients)
        if coeffs.ndim != 1:
            raise ValueError("Coefficients must be 1-D")
        # energy transfer axis assumed to be metadata key 'E'
        energy = _ensure_array(self.metadata.get("E"))
        if energy is None:
            raise ValueError("Energy transfer array required for monitor correction")
        correction = np.polyval(coeffs[::-1], energy)
        measurement = Measurement.from_counts_errors(self.counts, self.errors)
        measurement.scale_inplace(correction)
        self.counts = measurement.values
        self.errors = measurement.errors
        self.record_treatment("Monitor correction applied")

    def resolution_correction(self, Ei: float, analyzer_dspacing: float):
        energy = self.metadata.get("E")
        if energy is None:
            raise ValueError("Energy transfer array required for resolution correction")
        energy = np.asarray(energy, dtype=float)
        Ef = np.clip(Ei - energy, 1e-8, None)
        lambda_i = np.sqrt(81.80425 / np.clip(Ei, 1e-8, None))
        theta_i = np.arcsin(np.clip(lambda_i / (2.0 * analyzer_dspacing), -1.0, 1.0))
        lambda_f = np.sqrt(81.80425 / Ef)
        theta_f = np.arcsin(np.clip(lambda_f / (2.0 * analyzer_dspacing), -1.0, 1.0))
        norm = (Ei ** 1.5) / np.tan(theta_i)
        rescor = norm / (np.tan(theta_f) * np.power(Ef, 1.5))
        measurement = Measurement.from_counts_errors(self.counts, self.errors)
        measurement.scale_inplace(rescor)
        self.counts = measurement.values
        self.errors = measurement.errors
        self.record_treatment("Resolution volume correction applied")

    def detailed_balance(self):
        energy = self.metadata.get("E")
        temperature = self.metadata.get("Temp")
        if energy is None or temperature is None:
            raise ValueError("Energy and temperature metadata required for detailed balance")
        beta = 1.0 / (BOLTZMANN * np.asarray(temperature, dtype=float))
        factor = np.exp(-0.5 * beta * np.asarray(energy, dtype=float))
        measurement = Measurement.from_counts_errors(self.counts, self.errors)
        measurement.scale_inplace(factor)
        self.counts = measurement.values
        self.errors = measurement.errors
        self.record_treatment("Detailed balance correction applied")

    def apply_mask(self, mask):
        self.axis = self.axis[mask]
        self.counts = self.counts[mask]
        self.errors = self.errors[mask]
        self.monitor = self.monitor[mask]
        if self.time is not None:
            self.time = self.time[mask]
        for key in list(self.spectator_channels):
            self.spectator_channels[key] = self.spectator_channels[key][mask]

    def compatible_with(self, other: "TripleAxisScan") -> bool:
        if not self.metadata.compatible_with(other.metadata):
            return False
        keys = set(self.instrument.metadata.keys()) | set(other.instrument.metadata.keys())
        for key in keys:
            if key not in self.instrument.metadata or key not in other.instrument.metadata:
                continue
            if self.instrument.metadata[key] != other.instrument.metadata[key]:
                return False
        return True

    def merge(self, *others: "TripleAxisScan", axis_eps: float = 1e-4) -> "TripleAxisScan":
        scans = [self] + list(others)
        for scan in scans[1:]:
            if not self.compatible_with(scan):
                raise ValueError("Incompatible scans")
        axis = np.concatenate([scan.axis for scan in scans])
        counts = np.concatenate([scan.counts for scan in scans])
        errors = np.concatenate([scan.errors for scan in scans])
        monitor = np.concatenate([scan.monitor for scan in scans])
        order = np.argsort(axis)
        axis = axis[order]
        counts = counts[order]
        errors = errors[order]
        monitor = monitor[order]
        merged = self.clone()
        merged.axis = axis
        merged.counts = counts
        merged.errors = errors
        merged.monitor = monitor
        merged.record_treatment(f"Merged {len(scans)} scans")
        return merged

    def subtract_background(self, background: "TripleAxisScan", axis_name: Optional[str] = None) -> "TripleAxisScan":
        if axis_name is None:
            axis_name = self.metadata.get("ScanVariable", "axis")
        foreground = self.clone()
        background_interp = np.interp(foreground.axis, background.axis, background.counts)
        err_interp = np.interp(foreground.axis, background.axis, background.errors)
        fg_meas = Measurement.from_counts_errors(foreground.counts, foreground.errors)
        bg_meas = Measurement.from_counts_errors(background_interp, err_interp)
        diff = fg_meas.subtract(bg_meas)
        foreground.counts = diff.values
        foreground.errors = diff.errors
        foreground.record_treatment("Background subtracted")
        return foreground


__all__ = ["TripleAxisScan"]
