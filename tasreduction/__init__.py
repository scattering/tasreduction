"""tasreduction - self-contained triple-axis reduction toolkit."""

from .instrument import (
    TripleAxisInstrument,
    Motor,
    SampleEnvironmentChannel,
    DetectorChannel,
)
from .dataset import TripleAxisScan
from .translator import translate_ice_dataset, translate_ice_file
from .nexus import translate_nexus_file
from .metadata import TripleAxisMetadata
from .resolution import compute_resolution, build_resolution_setup, resolution_available
from .polarization import PolarizationConfig, polarization_correct
from .pipeline import ReducePipeline

try:  # pragma: no cover - optional peak-fitting dependency guard
    from .peaks import auto_peak_fit
except Exception as _peak_import_error:  # pragma: no cover
    def auto_peak_fit(*args, **kwargs):
        raise ImportError("scipy and bumps are required for auto_peak_fit") from _peak_import_error

__all__ = [
    "TripleAxisInstrument",
    "Motor",
    "SampleEnvironmentChannel",
    "DetectorChannel",
    "TripleAxisScan",
    "translate_ice_dataset",
    "translate_ice_file",
    "translate_nexus_file",
    "TripleAxisMetadata",
    "compute_resolution",
    "build_resolution_setup",
    "resolution_available",
    "PolarizationConfig",
    "polarization_correct",
    "auto_peak_fit",
    "ReducePipeline",
]
