"""Array-based measurement helpers for error propagation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass
class Measurement:
    values: np.ndarray
    variance: np.ndarray

    @classmethod
    def from_counts_errors(cls, counts: Sequence[float], errors: Sequence[float]):
        values = np.asarray(counts, dtype=float)
        errors_arr = np.asarray(errors, dtype=float)
        variance = np.square(errors_arr)
        return cls(values=values.copy(), variance=variance.copy())

    def copy(self) -> "Measurement":
        return Measurement(self.values.copy(), self.variance.copy())

    def scale_inplace(self, factor):
        factor_arr = np.asarray(factor, dtype=float)
        self.values = self.values * factor_arr
        self.variance = self.variance * np.square(factor_arr)

    def scaled(self, factor) -> "Measurement":
        result = self.copy()
        result.scale_inplace(factor)
        return result

    def add(self, other: "Measurement") -> "Measurement":
        return Measurement(self.values + other.values, self.variance + other.variance)

    def subtract(self, other: "Measurement") -> "Measurement":
        return Measurement(self.values - other.values, self.variance + other.variance)

    @property
    def errors(self) -> np.ndarray:
        return np.sqrt(np.clip(self.variance, 0.0, None))

    @classmethod
    def mean(cls, measurements: Iterable["Measurement"]) -> "Measurement":
        measurements = list(measurements)
        if not measurements:
            raise ValueError("No measurements provided")
        total = measurements[0].copy()
        for measurement in measurements[1:]:
            total = total.add(measurement)
        total.scale_inplace(1.0 / len(measurements))
        return total


__all__ = ["Measurement"]
