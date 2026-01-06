"""Peak finding and fitting utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import find_peaks, peak_widths, savgol_filter

from bumps.curve import Curve
from bumps.fitproblem import FitProblem
from bumps.fitters import fit as bumps_fit


@dataclass
class Peak:
    amplitude: float
    center: float
    width: float


@dataclass
class PeakFitResult:
    background: float
    peaks: List[Peak]
    bic: float
    problem: FitProblem
    result: object


def _smooth(y: np.ndarray, window: int, poly: int) -> np.ndarray:
    window = max(window // 2 * 2 + 1, poly + 2)
    return savgol_filter(y, window_length=window, polyorder=poly)


def _scipy_candidates(smoothed: np.ndarray, prominence: float) -> np.ndarray:
    candidate_idx, _ = find_peaks(smoothed, prominence=prominence)
    return candidate_idx


def _legacy_candidates(y: np.ndarray, window: int, poly: int) -> np.ndarray:
    if window % 2 == 0:
        window += 1
    if window <= poly:
        window = poly + 3
    delta = 1.0
    first = savgol_filter(y, window_length=window, polyorder=poly, deriv=1, delta=delta)
    second = savgol_filter(y, window_length=window, polyorder=poly, deriv=2, delta=delta)
    signs = np.sign(first)
    diff = np.diff(signs)
    candidates = np.where((np.abs(diff) == 2) & (second[1:] < 0))[0] + 1
    if candidates.size == 0:
        return candidates
    heights = y[candidates]
    order = np.argsort(heights)[::-1]
    return candidates[order]


def _build_model(n_peaks: int):
    params = []
    for i in range(n_peaks):
        params.extend([f"amp{i}", f"center{i}", f"width{i}"])
    signature = ", ".join(["background"] + params)
    lines = ["def model(x, " + signature + "):", "    y = background"]
    for i in range(n_peaks):
        lines.append(
            f"    y = y + amp{i} * np.exp(-0.5 * ((x - center{i}) / (np.clip(width{i}, 1e-8, None))) ** 2)"
        )
    lines.append("    return y")
    namespace = {"np": np}
    exec("\n".join(lines), namespace)
    return namespace["model"]


def _initial_guesses(
    x: np.ndarray, y: np.ndarray, idx: Sequence[int], widths: Sequence[float], background: float
) -> List[Tuple[float, float, float]]:
    guesses: List[Tuple[float, float, float]] = []
    for peak_index, width in zip(idx, widths):
        amp = max(y[peak_index] - background, 1.0)
        center = x[peak_index]
        sigma = max(width, np.diff(x).min())
        guesses.append((amp, center, sigma))
    return guesses


def _configure_model(model: Curve, guesses: List[Tuple[float, float, float]], background: float, x: np.ndarray):
    model.background.value = background
    model.background.range(min(background * 0.5, background), max(np.max(model.y), background * 2 + 1))
    x_min = float(np.min(x))
    x_max = float(np.max(x))
    span = max(x_max - x_min, 1.0)
    for i, (amp, center, width) in enumerate(guesses):
        peak_amp = getattr(model, f"amp{i}")
        peak_center = getattr(model, f"center{i}")
        peak_width = getattr(model, f"width{i}")
        peak_amp.value = amp
        peak_amp.range(0.0, max(np.max(model.y) * 2.0, amp * 5))
        peak_center.value = center
        peak_center.range(x_min - 0.1 * span, x_max + 0.1 * span)
        peak_width.value = width
        peak_width.range(span * 1e-3, span)


def _fit_model(x, y, dy, guesses, background) -> Tuple[PeakFitResult, FitProblem, object]:
    fn = _build_model(len(guesses))
    init_kwargs = {"background": background}
    for i, (amp, center, width) in enumerate(guesses):
        init_kwargs[f"amp{i}"] = amp
        init_kwargs[f"center{i}"] = center
        init_kwargs[f"width{i}"] = max(width, np.finfo(float).eps)
    model = Curve(fn, x, y, dy, **init_kwargs)
    _configure_model(model, guesses, background, x)
    problem = FitProblem(model)
    result = bumps_fit(problem, method="lm", verbose=False)
    peaks: List[Peak] = []
    for i in range(len(guesses)):
        peaks.append(
            Peak(
                amplitude=float(getattr(model, f"amp{i}").value),
                center=float(getattr(model, f"center{i}").value),
                width=float(abs(getattr(model, f"width{i}").value)),
            )
        )
    bic = len(problem.getp()) * np.log(len(x)) + problem.chisq(norm=False)
    return PeakFitResult(background=float(model.background.value), peaks=peaks, bic=bic, problem=problem, result=result)


def auto_peak_fit(
    x: Sequence[float],
    y: Sequence[float],
    dy: Optional[Sequence[float]] = None,
    max_peaks: int = 4,
    window: int = 11,
    poly: int = 3,
    prominence: Optional[float] = None,
) -> PeakFitResult:
    """Automatically fit peaks with BIC model selection using bumps."""

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    dy_arr = np.asarray(dy, dtype=float) if dy is not None else np.sqrt(np.maximum(y, 1.0))
    smoothed = _smooth(y, window, poly)
    prom = prominence if prominence is not None else 0.05 * (np.max(smoothed) - np.min(smoothed))
    candidate_idx, props = find_peaks(smoothed, prominence=prom)
    if candidate_idx.size == 0:
        raise ValueError("No peaks detected in the data")
    widths = peak_widths(smoothed, candidate_idx, rel_height=0.5)[0]
    order = np.argsort(smoothed[candidate_idx])[::-1]
    candidate_idx = candidate_idx[order]
    widths = widths[order]
    best_result: Optional[PeakFitResult] = None
    candidate_sets: List[np.ndarray] = []
    scipy_idx = _scipy_candidates(smoothed, prominence=prom)
    if scipy_idx.size:
        candidate_sets.append(scipy_idx)
    legacy_idx = _legacy_candidates(smoothed, window, poly)
    if legacy_idx.size:
        candidate_sets.append(legacy_idx)
    if not candidate_sets:
        raise ValueError("No peaks detected in the data")
    background = float(np.median(smoothed))
    for idx in candidate_sets:
        try:
            result = _fit_with_candidates(idx, x, y, dy_arr, smoothed, background, max_peaks)
        except RuntimeError:
            continue
        if result is None:
            continue
        if best_result is None or result.bic < best_result.bic:
            best_result = result
    if best_result is None:
        raise RuntimeError("Unable to fit the requested peaks")
    best_result.peaks.sort(key=lambda peak: peak.center)
    return best_result


def _fit_with_candidates(
    candidate_idx: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    dy: np.ndarray,
    smoothed: np.ndarray,
    background: float,
    max_peaks: int,
) -> Optional[PeakFitResult]:
    if candidate_idx.size == 0:
        return None
    try:
        widths = peak_widths(smoothed, candidate_idx, rel_height=0.5)[0] * (x[1] - x[0])
    except Exception:
        return None
    heights = smoothed[candidate_idx]
    order = np.argsort(heights)[::-1]
    idx_sorted = candidate_idx[order]
    widths_sorted = widths[order]
    best: Optional[PeakFitResult] = None
    limit = min(max_peaks, len(idx_sorted))
    for n in range(1, limit + 1):
        selected_idx = idx_sorted[:n]
        selected_widths = widths_sorted[:n]
        guesses = _initial_guesses(x, smoothed, selected_idx, selected_widths, background)
        try:
            result = _fit_model(x, y, dy, guesses, background)
        except Exception:
            continue
        if best is None or result.bic < best.bic:
            best = result
    return best


__all__ = ["Peak", "PeakFitResult", "auto_peak_fit"]
