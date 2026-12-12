from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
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
    """One ICE file as a :class:`TripleAxisScan`, read by :func:`read_ice_dataset`; the treatments say which reader read it."""
    dataset, reader = read_ice_dataset(filename)
    scan = translate_ice_dataset(dataset, signal_channel=signal_channel)
    scan.record_treatment(f"ICE file '{Path(filename).name}' read by {reader}")
    return scan


def read_ice_dataset(filename: str) -> tuple[Any, str]:
    """An ICE file as readice's ``datareader().readbuffer`` gives it (``.data``, ``.metadata``), and the reader's name.

    The general TAS reader, tas-data-readers (``tas_data_readers.ice_scan``), reads it where it is installed; readice
    only where it is not. The dataset follows readice's conventions, which :func:`translate_ice_dataset` was written
    against:

    - header words and column names in lower case, data cells as written;
    - ``#Reference``, ``#Signal`` and ``#AnalyzerDetectorMode`` by their second word (``count_type``, ``signal``,
      ``analyzerdetectormode``); ``#FixedE`` as ``efixed`` and ``ef``; ``#Lattice`` and ``#Orient`` as objects;
      ``#ScanDescr`` as ``scan_description``, ``ranges`` and ``varying`` (the ranges that have a step);
    - every other header line as its words, under its name (``columns``: the names of the ``#Columns`` line);
    - ``#Date`` is not read, nor ``#BT7:END`` (written after the rows, where readice stops reading).

    Where it differs from readice:

    - a column with ``N/A`` in it is a float array with NaN (readice: an array of text);
    - a key written with a trailing colon (``#ScanRanges:``) is named without it;
    - a header value written over several lines (``#ExptDetails``) keeps all its words (readice made a key of the
      first word of each further line), a line with a space after ``#`` (``# DESCRIPTION: ...``) is named by its
      first word (readice: by an empty name), and a blank line makes no key;
    - a file with no complete data row raises ValueError (readice: a scan with no points).
    """
    try:
        from tas_data_readers.ice_scan import read_ice_columns, scan_ranges
    except ImportError:
        if datareader is None:
            raise ImportError("translating ICE files needs tas-data-readers (tas_data_readers.ice_scan), or readice") from None
        return datareader().readbuffer(filename), "readice"
    record = read_ice_columns(filename)
    if record is None:
        raise ValueError(f"{filename}: no #Columns line or no complete data row")
    data = SimpleNamespace()
    for name, values in record["columns"].items():
        setattr(data, name.lower(), np.asarray(values, dtype=float))
    for name, cells in record["text_columns"].items():
        setattr(data, name.lower(), np.asarray(cells))
    metadata = SimpleNamespace(columns=[name.lower() for name in record["names"]])
    for key, value in record["header"].items():
        name = key.lower()
        if name not in ("date", "bt7:end"):
            _ice_metadata(metadata, name, value, scan_ranges)
    if not hasattr(metadata, "filename"):
        _ice_file_name(metadata, Path(str(filename)).name)
    return SimpleNamespace(data=data, metadata=metadata, header=[]), "tas_data_readers.ice_scan"


class IceOrientation:
    """``#Orient h1 k1 l1 h2 k2 l2``, as readice keeps it."""

    def __init__(self, orient1=None, orient2=None):
        self.orient1 = orient1
        self.orient2 = orient2


class IceLattice:
    """``#Lattice a b c alpha beta gamma``, as readice keeps it."""

    def __init__(self, a, b, c, alpha, beta, gamma):
        self.a, self.b, self.c, self.alpha, self.beta, self.gamma = a, b, c, alpha, beta, gamma


_WORD_LISTS = ("fixed", "analyzerdetectordevicesofinterest", "analyzerddgroup", "analyzerdoordetectorgroup",
               "analyzersdgroup", "analyzerpsdgroup")
_FIRST_WORD = {"instrname": "instrument", "exptid": "experiment_id", "temperatureunits": "temperature_units",
               "analyzerfocusmode": "analyzerfocusmode", "monovertifocus": "monovertifocus", "monohorizfocus": "monohorizfocus"}
_SECOND_WORD = {"analyzerdetectormode": "analyzerdetectormode", "reference": "count_type", "signal": "signal"}
_NUMBER = {"epoch": "epoch", "monospacing": "monochromator_dspacing", "anaspacing": "analyzer_dspacing"}


def _ice_metadata(metadata: SimpleNamespace, name: str, value: str, scan_ranges) -> None:
    """One header line into readice's metadata; a line without the words readice indexes sets nothing."""
    words = value.lower().split()
    try:
        if name in _NUMBER:
            setattr(metadata, _NUMBER[name], float(words[0]))
        elif name in _FIRST_WORD:
            setattr(metadata, _FIRST_WORD[name], words[0])
        elif name in _SECOND_WORD:
            setattr(metadata, _SECOND_WORD[name], words[1])
        elif name in _WORD_LISTS:
            setattr(metadata, "fixed_devices" if name == "fixed" else name, words)
        elif name == "filename":
            _ice_file_name(metadata, words[0])
        elif name == "comment":
            metadata.comment = "".join(" " + word for word in words)
        elif name == "orient":
            numbers = [float(word) for word in words[:6]]
            metadata.orientation = IceOrientation(numbers[:3], numbers[3:6])
        elif name == "lattice":
            metadata.lattice = IceLattice(*[float(word) for word in words[:6]])
        elif name == "fixede":
            metadata.efixed = words[0]
            if len(words) > 1:
                metadata.ef = float(words[1])
        elif name == "scandescr":
            metadata.scan_description = "".join(word + " " for word in words)
            metadata.ranges = scan_ranges({"ScanDescr": value})
            metadata.varying = [axis for axis, span in metadata.ranges.items() if abs(span["step"]) > 1e-6]
        else:
            setattr(metadata, name, words)
    except (IndexError, ValueError, TypeError):
        pass


def _ice_file_name(metadata: SimpleNamespace, filename: str) -> None:
    metadata.filename = filename
    match = re.match(r"^(?P<base>[^.]*?)(?P<seq>[0-9]*)(?P<ext>[.].*)?$", filename + ("" if filename.endswith(".bt7") else ".bt7"))
    metadata.filebase = match.group("base") if match else filename
    metadata.fileseq_number = match.group("seq") if match else ""


__all__ = ["translate_ice_dataset", "translate_ice_file", "read_ice_dataset"]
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
