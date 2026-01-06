from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EPS = 1e-8


def _as_array(values):
    if values is None:
        return None
    if isinstance(values, np.ndarray):
        return values
    return np.asarray(values)


@dataclass
class Measurement:
    values: Optional[np.ndarray] = None
    errors: Optional[np.ndarray] = None

    def copy(self) -> "Measurement":
        return Measurement(
            None if self.values is None else self.values.copy(),
            None if self.errors is None else self.errors.copy(),
        )


@dataclass
class Motor:
    name: str
    measurement: Measurement = field(default_factory=Measurement)
    units: str = "degrees"
    is_distinct: bool = True
    is_interpolatable: bool = True
    window: float = EPS

    def set_values(self, values, errors=None):
        self.measurement.values = _as_array(values)
        self.measurement.errors = _as_array(errors)


@dataclass
class SampleEnvironmentChannel(Motor):
    pass


@dataclass
class DetectorChannel:
    name: str
    counts: Optional[np.ndarray] = None
    errors: Optional[np.ndarray] = None
    dimension: Optional[Tuple[int, ...]] = None

    def set_counts(self, counts, errors=None):
        self.counts = _as_array(counts)
        self.errors = _as_array(errors)
        if self.counts is not None and self.dimension is None:
            if self.counts.ndim == 1:
                self.dimension = (self.counts.shape[0],)
            else:
                self.dimension = self.counts.shape[1:]


@dataclass
class Monochromator:
    focus_cu: Optional[float] = None
    focus_pg: Optional[float] = None
    horizontal_focus: Optional[str] = None
    vertical_focus: Optional[str] = None
    translation: Optional[float] = None
    elevation: Optional[float] = None
    dspacing: Optional[float] = None
    blades: List[Optional[float]] = field(default_factory=list)


@dataclass
class Analyzer:
    focus_mode: Optional[str] = None
    detector_mode: Optional[str] = None
    dspacing: Optional[float] = None
    blades: List[Optional[float]] = field(default_factory=list)


@dataclass
class Filters:
    rotation: Optional[float] = None
    translation: Optional[float] = None
    tilt: Optional[float] = None


@dataclass
class Collimators:
    premonochromator: Optional[str] = None
    postmonochromator: Optional[str] = None
    preanalyzer: Optional[str] = None
    postanalyzer: Optional[str] = None
    radial: Optional[float] = None
    soller: Optional[float] = None


@dataclass
class PolarizedBeam:
    ei_flip: Optional[float] = None
    ef_flip: Optional[float] = None
    ei_guide: Optional[float] = None
    ef_guide: Optional[float] = None
    ei_cancel: Optional[float] = None
    ef_cancel: Optional[float] = None
    sample_guide_rotation: Optional[float] = None
    flipper_state: Optional[str] = None
    hsample: Optional[float] = None
    vsample: Optional[float] = None


@dataclass
class TripleAxisInstrument:
    monochromator: Monochromator = field(default_factory=Monochromator)
    analyzer: Analyzer = field(default_factory=Analyzer)
    collimators: Collimators = field(default_factory=Collimators)
    filters: Filters = field(default_factory=Filters)
    polarized_beam: PolarizedBeam = field(default_factory=PolarizedBeam)
    primary_motors: Dict[str, Motor] = field(default_factory=dict)
    physical_motors: Dict[str, Motor] = field(default_factory=dict)
    sample_environment: Dict[str, SampleEnvironmentChannel] = field(default_factory=dict)
    detectors: Dict[str, DetectorChannel] = field(default_factory=dict)
    metadata: Dict[str, Optional[object]] = field(default_factory=dict)

    def get_or_create_motor(
        self,
        table: Dict[str, Motor],
        name: str,
        **kwargs,
    ) -> Motor:
        if name not in table:
            table[name] = Motor(name=name, **kwargs)
        return table[name]

    def ensure_detector(self, name: str) -> DetectorChannel:
        if name not in self.detectors:
            self.detectors[name] = DetectorChannel(name=name)
        return self.detectors[name]

    def clone(self) -> "TripleAxisInstrument":
        clone = TripleAxisInstrument()
        clone.monochromator = Monochromator(**self.monochromator.__dict__)
        clone.analyzer = Analyzer(**self.analyzer.__dict__)
        clone.collimators = Collimators(**self.collimators.__dict__)
        clone.filters = Filters(**self.filters.__dict__)
        clone.polarized_beam = PolarizedBeam(**self.polarized_beam.__dict__)
        clone.primary_motors = {
            name: Motor(name=motor.name, measurement=motor.measurement.copy(), units=motor.units,
                        is_distinct=motor.is_distinct, is_interpolatable=motor.is_interpolatable,
                        window=motor.window)
            for name, motor in self.primary_motors.items()
        }
        clone.physical_motors = {
            name: Motor(name=motor.name, measurement=motor.measurement.copy(), units=motor.units,
                        is_distinct=motor.is_distinct, is_interpolatable=motor.is_interpolatable,
                        window=motor.window)
            for name, motor in self.physical_motors.items()
        }
        clone.sample_environment = {
            name: SampleEnvironmentChannel(name=env.name, measurement=env.measurement.copy(), units=env.units,
                                           is_distinct=env.is_distinct, is_interpolatable=env.is_interpolatable,
                                           window=env.window)
            for name, env in self.sample_environment.items()
        }
        clone.detectors = {
            name: DetectorChannel(name=det.name,
                                  counts=None if det.counts is None else det.counts.copy(),
                                  errors=None if det.errors is None else det.errors.copy(),
                                  dimension=det.dimension)
            for name, det in self.detectors.items()
        }
        clone.metadata = dict(self.metadata)
        return clone


__all__ = [
    "Measurement",
    "Motor",
    "SampleEnvironmentChannel",
    "DetectorChannel",
    "Monochromator",
    "Analyzer",
    "Filters",
    "Collimators",
    "PolarizedBeam",
    "TripleAxisInstrument",
]
