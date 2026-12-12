from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .dataset import TripleAxisScan
from .instrument import (
    DetectorChannel,
    Motor,
    SampleEnvironmentChannel,
    TripleAxisInstrument,
)
from .metadata import TripleAxisMetadata

try:
    from readice import datareader  # type: ignore
except Exception:  # pragma: no cover
    datareader = None


def _get_attr(source: Any, name: str):
    if hasattr(source, name):
        return getattr(source, name)
    if isinstance(source, dict) and name in source:
        return source[name]
    return None


def _first(*values):
    """The first value that is not None (``or`` cannot be used: readice gives NumPy arrays)."""
    for value in values:
        if value is not None:
            return value
    return None


def _pull(dataset: Any, name: str):
    for container in (dataset, getattr(dataset, "data", None), getattr(dataset, "metadata", None)):
        if container is None:
            continue
        value = _get_attr(container, name)
        if value is not None:
            return value
    return None


def translate_ice_dataset(dataset: Any, signal_channel: Optional[str] = None) -> TripleAxisScan:
    instrument = TripleAxisInstrument()
    instrument.metadata = {
        key: getattr(dataset.metadata, key)
        for key in dir(dataset.metadata)
        if not key.startswith("_") and not callable(getattr(dataset.metadata, key))
    }
    metadata = TripleAxisMetadata.from_mapping(instrument.metadata)

    def _set_motor(table, name, field):
        value = _pull(dataset, field)
        if value is None:
            return
        motor = instrument.get_or_create_motor(table, name)
        motor.set_values(np.asarray(value))

    for field in ["a1", "a2", "a3", "a4", "a5", "a6", "dfm"]:
        _set_motor(instrument.primary_motors, field, field)
    for field in ["smplutrn", "smplltrn", "smplutilt", "smplltilt", "smplelev"]:
        _set_motor(instrument.primary_motors, field, field)
    for field in ["h", "k", "l", "qx", "qy", "qz", "e"]:
        _set_motor(instrument.physical_motors, field, field)

    instrument.monochromator.focus_cu = _pull(dataset, "focuscu")
    instrument.monochromator.focus_pg = _pull(dataset, "focuspg")
    instrument.monochromator.horizontal_focus = _pull(dataset, "monohorizfocus")
    instrument.monochromator.vertical_focus = _pull(dataset, "monovertifocus")
    instrument.monochromator.translation = _pull(dataset, "monotrans")
    instrument.monochromator.elevation = _pull(dataset, "monoelev")
    instrument.monochromator.dspacing = _pull(dataset, "monochromator_dspacing")

    analyzer_blades = []
    for field in ANALYZER_CHANNELS:
        analyzer_blades.append(_pull(dataset, field))
    instrument.analyzer.blades = analyzer_blades
    instrument.analyzer.focus_mode = _pull(dataset, "analyzerfocusmode")
    instrument.analyzer.dspacing = _pull(dataset, "analyzer_dspacing")
    instrument.analyzer.detector_mode = _pull(dataset, "analyzerdetectormode")

    mono_blades = []
    for field in MONO_BLADE_CHANNELS:
        mono_blades.append(_pull(dataset, field))
    instrument.monochromator.blades = mono_blades
    instrument.monochromator.focus_cu = _pull(dataset, "focuscu")
    instrument.monochromator.focus_pg = _pull(dataset, "focuspg")

    instrument.collimators.premonochromator = _pull(dataset, "premonocoll")
    instrument.collimators.postmonochromator = _pull(dataset, "postmonocoll")
    instrument.collimators.preanalyzer = _pull(dataset, "preanacoll")
    instrument.collimators.postanalyzer = _pull(dataset, "postanacoll")
    instrument.collimators.radial = _pull(dataset, "rc")
    instrument.collimators.soller = _pull(dataset, "sc")

    instrument.filters.rotation = _pull(dataset, "filrot")
    instrument.filters.translation = _pull(dataset, "filtran")
    instrument.filters.tilt = _pull(dataset, "filtilt")

    instrument.polarized_beam.ei_flip = _pull(dataset, "eiflip")
    instrument.polarized_beam.ef_flip = _pull(dataset, "efflip")
    instrument.polarized_beam.ei_guide = _pull(dataset, "eiguide")
    instrument.polarized_beam.ef_guide = _pull(dataset, "efguide")
    instrument.polarized_beam.ei_cancel = _pull(dataset, "eicancel")
    instrument.polarized_beam.ef_cancel = _pull(dataset, "efcancel")
    instrument.polarized_beam.sample_guide_rotation = _pull(dataset, "smplgfrot")
    instrument.polarized_beam.flipper_state = _pull(dataset, "flip")

    temperature = SampleEnvironmentChannel(name="temp")
    temperature.set_values(_pull(dataset, "temp"))
    instrument.sample_environment["temperature"] = temperature

    for channel in PSD_CHANNELS + SINGLE_CHANNELS + DIFF_CHANNELS + DOOR_CHANNELS:
        values = _pull(dataset, channel)
        if values is None:
            continue
        detector = instrument.ensure_detector(channel)
        detector.set_counts(np.asarray(values))

    varying = list(_pull(dataset, "varying") or [])
    scanned = _pull(dataset, varying[0]) if varying else None
    axis = _first(_pull(dataset, "axis"), scanned, _pull(dataset, "a3"), _pull(dataset, "a4"))
    if axis is None:
        raise ValueError("Unable to determine scan axis")
    axis = np.asarray(axis)
    monitor = np.asarray(_pull(dataset, "monitor"))
    counts = np.asarray(_pull(dataset, signal_channel or "detector"))
    errors = np.sqrt(np.maximum(counts, 1.0))

    metadata_mapping: Dict[str, Any] = {
        "ScanVariable": _first(_pull(dataset, "scan_variable"), varying[0] if varying else None, "axis"),
        "Signal": signal_channel or "detector",
        "CountType": _first(_pull(dataset, "count_type"), _pull(dataset, "counttype")),
        "FixedE": _first(_pull(dataset, "fixed_energy"), _pull(dataset, "fixed"), _pull(dataset, "fixed_eief")),
        "AnalyzerDetectorMode": instrument.analyzer.detector_mode,
        "AnalyzerFocusMode": instrument.analyzer.focus_mode,
        "MonoSpacing": instrument.monochromator.dspacing,
        "AnaSpacing": instrument.analyzer.dspacing,
    }
    metadata.update(metadata_mapping)

    scan = TripleAxisScan(
        instrument=instrument,
        axis=axis,
        counts=counts,
        errors=errors,
        monitor=monitor,
        metadata=metadata,
    )
    for field, name in SPECTATOR_FIELDS.items():
        values = _pull(dataset, field)
        if values is not None:
            scan.add_spectator_channel(name, np.asarray(values))
    scan.record_treatment("Translated from ICE dataset")
    return scan


def translate_ice_file(filename: str, signal_channel: Optional[str] = None) -> TripleAxisScan:
    if datareader is None:
        raise ImportError("readice is required to translate ICE files")
    reader = datareader()
    dataset = reader.readbuffer(filename)
    return translate_ice_dataset(dataset, signal_channel=signal_channel)


__all__ = ["translate_ice_dataset", "translate_ice_file"]
PSD_CHANNELS = [f"psdc{i:02d}" for i in range(48)] + ["psdet"]
SINGLE_CHANNELS = ["sdc0", "sdc1", "sdc2", "singledet"]
DIFF_CHANNELS = ["ddc0", "ddc1", "ddc2", "diffdet"]
DOOR_CHANNELS = [f"tdc{i:02d}" for i in range(11)] + ["tdc10"]
MONO_BLADE_CHANNELS = [f"monoblade{i:02d}" for i in range(1, 11)]
ANALYZER_CHANNELS = [f"analyzerblade{i:02d}" for i in range(1, 14)]
SPECTATOR_FIELDS = {
    "temp": "temperature",
    "temperaturecontrolreading": "temperature_control",
    "temperaturesetpoint": "temperature_setpoint",
    "timestamp": "timestamp",
    "time": "time",
}
