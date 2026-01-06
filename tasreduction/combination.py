from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np

from .dataset import TripleAxisScan
from .uncertainty import Measurement


def check_distinct(scans: Iterable[TripleAxisScan]):
    scans = list(scans)
    if not scans:
        return
    for scan in scans[1:]:
        if not scans[0].compatible_with(scan):
            raise ValueError("Scans violate distinct metadata rules")


def _normalize_for_combination(scan: TripleAxisScan, target_monitor: float) -> TripleAxisScan:
    normalized = scan.clone()
    normalized.normalize_to_monitor(target_monitor)
    return normalized


def _collect_points(scans: Sequence[TripleAxisScan]) -> Sequence[str]:
    names: List[str] = []
    for scan in scans:
        for name in scan.spectator_channels.keys():
            if name not in names:
                names.append(name)
    return names


def _combine_points(scans: Sequence[TripleAxisScan], axis_eps: float = 1e-4) -> TripleAxisScan:
    if not scans:
        raise ValueError("No scans provided")
    target_monitor = float(np.mean(scans[0].monitor))
    normalized = [_normalize_for_combination(scan, target_monitor) for scan in scans]
    spectator_names = _collect_points(normalized)
    points: List[Dict[str, object]] = []
    for scan in normalized:
        for idx, value in enumerate(scan.axis):
            spec = {}
            for name in spectator_names:
                channel = scan.spectator_channels.get(name)
                spec[name] = None if channel is None else channel[idx]
            points.append(
                {
                    "axis": float(value),
                    "measurement": Measurement.from_counts_errors(
                        [scan.counts[idx]],
                        [scan.errors[idx]],
                    ),
                    "spectators": spec,
                }
            )
    points.sort(key=lambda item: item["axis"])
    combined_axis: List[float] = []
    combined_counts: List[float] = []
    combined_errors: List[float] = []
    combined_spectators: Dict[str, List[float]] = {name: [] for name in spectator_names}
    i = 0
    total = len(points)
    while i < total:
        run_axis = [points[i]["axis"]]
        run_measurements = [points[i]["measurement"]]
        spectator_values: Dict[str, List[float]] = {name: [] for name in spectator_names}
        for name in spectator_names:
            value = points[i]["spectators"].get(name)
            if value is not None:
                spectator_values[name].append(float(value))
        j = i + 1
        while j < total and abs(points[j]["axis"] - points[i]["axis"]) <= axis_eps:
            run_axis.append(points[j]["axis"])
            run_measurements.append(points[j]["measurement"])
            for name in spectator_names:
                value = points[j]["spectators"].get(name)
                if value is not None:
                    spectator_values[name].append(float(value))
            j += 1
        combined_axis.append(float(np.mean(run_axis)))
        averaged = Measurement.mean(run_measurements)
        combined_counts.append(float(averaged.values.squeeze()))
        combined_errors.append(float(averaged.errors.squeeze()))
        for name in spectator_names:
            values = spectator_values[name]
            if not values:
                combined_spectators[name].append(np.nan)
            else:
                combined_spectators[name].append(float(np.mean(values)))
        i = j

    template = normalized[0]
    merged = template.clone()
    merged.axis = np.asarray(combined_axis)
    merged.counts = np.asarray(combined_counts)
    merged.errors = np.asarray(combined_errors)
    merged.monitor = np.full_like(merged.axis, target_monitor, dtype=float)
    if merged.time is not None:
        reference = template.time if template.time is not None else template.monitor
        merged.time = np.full_like(merged.axis, float(np.mean(reference)))
    for name, values in combined_spectators.items():
        merged.spectator_channels[name] = np.asarray(values)
    return merged


def add_scans(scans: Sequence[TripleAxisScan], axis_eps: float = 1e-4) -> TripleAxisScan:
    check_distinct(scans)
    merged = _combine_points(scans, axis_eps=axis_eps)
    merged.record_treatment(f"Combined {len(scans)} scans with monitor normalization")
    return merged


def subtract_scans(signal: TripleAxisScan, background: TripleAxisScan, *, axis_eps: float = 1e-4) -> TripleAxisScan:
    check_distinct([signal, background])
    normalized_signal = _normalize_for_combination(signal, float(np.mean(signal.monitor)))
    normalized_background = _normalize_for_combination(background, float(np.mean(signal.monitor)))
    interpolated_counts = np.interp(
        normalized_signal.axis,
        normalized_background.axis,
        normalized_background.counts,
        left=normalized_background.counts[0],
        right=normalized_background.counts[-1],
    )
    interpolated_errors = np.interp(
        normalized_signal.axis,
        normalized_background.axis,
        normalized_background.errors,
        left=normalized_background.errors[0],
        right=normalized_background.errors[-1],
    )
    result = normalized_signal.clone()
    measurement = Measurement.from_counts_errors(normalized_signal.counts, normalized_signal.errors)
    interpolated = Measurement.from_counts_errors(interpolated_counts, interpolated_errors)
    diff = measurement.subtract(interpolated)
    result.counts = diff.values
    result.errors = diff.errors
    result.record_treatment("Background subtracted with interpolation")
    return result


def interpolate_spectators(scan: TripleAxisScan, spectators: Sequence[str]):
    for channel in spectators:
        if channel not in scan.spectator_channels:
            continue
        data = scan.spectator_channels[channel]
        scan.spectator_channels[channel] = np.interp(scan.axis, scan.axis, data)


__all__ = ["add_scans", "subtract_scans", "interpolate_spectators", "check_distinct"]
