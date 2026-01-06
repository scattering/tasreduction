from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from .dataset import TripleAxisScan
from .instrument import SampleEnvironmentChannel, TripleAxisInstrument
from .metadata import TripleAxisMetadata

try:  # pragma: no cover - optional dependency guard
    import h5py  # type: ignore
except Exception:  # pragma: no cover
    h5py = None

PSD_CHANNELS = ["detector", "diffDetector", "doorDetector", "singleDetector", "psDetector"]
SECONDARY_DETECTORS = ["monitor", "monitor2", "monoBlade01", "time"]
SPECTATOR_KEYS = [
    "counter.liveTime",
    "counter.startTime",
    "counter.stopTime",
    "doorDetector.liveROI",
]

def _require_h5py():
    if h5py is None:
        raise ImportError("h5py is required to translate NeXus files")


def _open_entry(handle: "h5py.File") -> "h5py.Group":
    if "entry" in handle:
        return handle["entry"]
    # fall back to the first group (older NICE data uses 'unpolarized', etc.)
    for name, obj in handle.items():
        if isinstance(obj, h5py.Group):
            return obj
    raise ValueError("Unable to locate NeXus entry group")


def _decode_scalar(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", "ignore").strip()
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return value.item()
        if value.size == 1:
            return _decode_scalar(value.reshape(-1)[0])
        return value
    return value


def _read_dataset(group: "h5py.Group", path: Sequence[str]):
    node: Any = group
    root_name = group.name.rsplit("/", 1)[-1]
    for part in path:
        if part in ("", "."):
            continue
        if part == root_name:
            # absolute paths that repeat the entry label
            continue
        if not isinstance(node, h5py.Group) or part not in node:
            return None
        node = node[part]
    if isinstance(node, h5py.Dataset):
        data = node[()]
        if isinstance(data, bytes):
            return np.asarray([data.decode("utf-8", "ignore")])
        return np.asarray(data)
    return None


def _split_spec(spec: Optional[str]) -> List[str]:
    if not spec:
        return []
    if "/" in spec:
        tokens = spec.split("/")
    else:
        tokens = spec.split(".")
    return [token for token in tokens if token]


def _candidate_paths(spec: Optional[str]) -> List[List[str]]:
    tokens = _split_spec(spec)
    if not tokens:
        return []
    candidates: List[List[str]] = []
    candidates.append(["DAS_logs", *tokens])
    candidates.append(["data", *tokens])
    if tokens[0] not in ("data", "DAS_logs"):
        candidates.append(tokens)
        candidates.append(["DAS_logs", tokens[0], "softPosition"])
        candidates.append(["DAS_logs", tokens[0], "value"])
        candidates.append(["DAS_logs", tokens[0], "counts"])
    return candidates


def _read_series(entry: "h5py.Group", spec: Optional[str], extra_paths: Optional[Iterable[Sequence[str]]] = None):
    # Explicit slash-delimited specs take precedence.
    if spec and "/" in spec:
        data = _read_dataset(entry, _split_spec(spec))
        if data is not None:
            return data
    for path in _candidate_paths(spec):
        data = _read_dataset(entry, path)
        if data is not None:
            return data
    if extra_paths:
        for path in extra_paths:
            data = _read_dataset(entry, path)
            if data is not None:
                return data
    return None


def _ensure_length(data: np.ndarray, length: int, fill: float = 1.0) -> np.ndarray:
    if data is None or data.size == 0:
        return np.full(length, fill, dtype=float)
    flat = np.asarray(data, dtype=float).reshape(-1)
    if flat.size == 1:
        return np.full(length, float(flat[0]), dtype=float)
    if flat.size != length:
        raise ValueError(f"Expected {length} points but received {flat.size}")
    return flat


def _parse_loop(program: Dict[str, Any]):
    loops = program.get("loops") or []
    for loop in loops:
        vary = loop.get("vary") or []
        if not vary:
            continue
        spec, config = vary[0][0], vary[0][1]
        values = None
        if "list" in config:
            values = np.asarray(config["list"].get("value", []), dtype=float)
        elif "range" in config:
            rng = config["range"]
            start = rng.get("start")
            span = rng.get("range")
            stop = rng.get("stop")
            step = rng.get("step")
            if start is None and stop is not None and span is not None:
                start = stop - span
            if stop is None and start is not None and span is not None:
                stop = start + span
            if None not in (start, stop, step):
                count = int(round(((stop - start) / step))) + 1
                values = np.linspace(start, start + (count - 1) * step, count)
        if values is not None and values.size:
            return spec, values
    return None, None


def _load_program(entry: "h5py.Group") -> Dict[str, Any]:
    program = entry.get("program_data")
    if program is None or "data" not in program:
        return {}
    raw = program["data"][()]
    if isinstance(raw, bytes):
        payload = raw.decode("utf-8", "ignore")
    elif isinstance(raw, np.ndarray):
        payload = raw.tobytes().decode("utf-8", "ignore")
    else:
        payload = str(raw)
    try:
        return json.loads(payload)
    except Exception:
        return {}


def _build_instrument(entry: "h5py.Group") -> TripleAxisInstrument:
    instrument = TripleAxisInstrument()
    metadata: Dict[str, Any] = {}
    for field in ("title", "experiment_description", "start_time", "end_time", "program_name"):
        if field in entry:
            metadata[field] = _decode_scalar(entry[field][()])
    facility = entry.get("facility")
    if facility is not None and "name" in facility:
        metadata["facility"] = _decode_scalar(facility["name"][()])
    inst_group = entry.get("instrument")
    if inst_group is not None:
        if "name" in inst_group:
            metadata["instrument_name"] = _decode_scalar(inst_group["name"][()])
        analyzer = inst_group.get("analyzer")
        monochromator = inst_group.get("monochromator")
        if analyzer is not None:
            if "dspacing" in analyzer:
                instrument.analyzer.dspacing = _decode_scalar(analyzer["dspacing"][()])
            if "rotation_angle" in analyzer:
                instrument.analyzer.detector_mode = _decode_scalar(analyzer["rotation_angle"][()])
        if monochromator is not None and "dspacing" in monochromator:
            instrument.monochromator.dspacing = _decode_scalar(monochromator["dspacing"][()])
    sample_group = entry.get("sample")
    if sample_group is not None:
        for field in ("name", "description", "mass", "thickness"):
            if field in sample_group:
                metadata[f"sample_{field}"] = _decode_scalar(sample_group[field][()])
        lattice = {}
        for key in ("unit_cell_a", "unit_cell_b", "unit_cell_c", "unit_cell_alpha", "unit_cell_beta", "unit_cell_gamma"):
            if key in sample_group:
                value = _decode_scalar(sample_group[key][()])
                if value is None:
                    continue
                arr = np.asarray(value).reshape(-1)
                finite = arr[~np.isnan(arr)]
                if finite.size == 0:
                    continue
                lattice[key] = float(finite[0])
        if lattice:
            metadata["Lattice"] = lattice
    instrument.metadata = {k: v for k, v in metadata.items() if v not in (None, "")}
    return instrument


def _counter_mode(entry: "h5py.Group") -> Optional[str]:
    data_group = entry.get("data")
    if data_group is None or "counter_presets" not in data_group:
        return None
    presets = data_group["counter_presets"][()]
    if presets.size == 0:
        return None
    try:
        raw = presets[0][0]
        if isinstance(raw, bytes):
            return raw.decode("utf-8", "ignore").strip()
        return str(raw).strip()
    except Exception:  # pragma: no cover - defensive
        return None


def translate_nexus_file(
    filename: str,
    signal_channel: Optional[str] = None,
    axis_channel: Optional[str] = None,
    monitor_channel: Optional[str] = None,
) -> TripleAxisScan:
    """Translate a NICE/ICE NeXus file into a :class:`TripleAxisScan`."""

    _require_h5py()
    path = Path(filename)
    with h5py.File(path, "r") as handle:
        entry = _open_entry(handle)
        program = _load_program(entry)
        loop_spec, loop_values = _parse_loop(program)
        axis_spec = axis_channel or program.get("xAxis") or loop_spec
        if not axis_spec:
            raise ValueError("Unable to determine scan axis for NeXus file")
        axis_values = _read_series(entry, axis_spec)
        if axis_values is None:
            axis_values = loop_values
        if axis_values is None:
            raise ValueError(f"Unable to read axis channel '{axis_spec}'")
        axis = np.asarray(axis_values, dtype=float).reshape(-1)

        signal_spec = signal_channel or program.get("yAxis") or "counter.liveROI"
        counts_values = _read_series(entry, signal_spec)
        if counts_values is None and signal_spec != "counter.liveROI":
            counts_values = _read_series(entry, "counter.liveROI")
        if counts_values is None:
            counts_values = _read_series(entry, "data/detector")
        if counts_values is None:
            raise ValueError(f"Unable to read signal channel '{signal_spec}'")
        counts = np.asarray(counts_values, dtype=float).reshape(-1)
        if counts.size != axis.size:
            raise ValueError(
                f"Signal length ({counts.size}) does not match axis length ({axis.size})"
            )

        monitor_spec = monitor_channel or ("counter.liveMonitor" if signal_spec != "counter.liveMonitor" else "data/monitor")
        monitor_values = _read_series(entry, monitor_spec)
        if monitor_values is None:
            monitor_values = _read_series(entry, "data/monitor")
        monitor = _ensure_length(monitor_values, counts.size, fill=1.0)

        time_values = _read_series(entry, "counter.liveTime")
        if time_values is None:
            time_values = _read_series(entry, "data/time")
        time = _ensure_length(time_values, counts.size, fill=np.nan) if time_values is not None else None

        instrument = _build_instrument(entry)
        metadata_values: Dict[str, Any] = {}
        if instrument.metadata:
            metadata_values.update(instrument.metadata)
        metadata_values.update(
            {
                "ScanVariable": axis_spec,
                "Signal": signal_spec,
                "CountType": _counter_mode(entry),
                "MonoSpacing": instrument.monochromator.dspacing,
                "AnaSpacing": instrument.analyzer.dspacing,
            }
        )
        metadata = TripleAxisMetadata.from_mapping(metadata_values)
        metadata.set("ProgramDescription", program.get("description"))
        metadata.set("ProgramNormalize", program.get("normalize"))
        metadata.set("DesiredDetector", program.get("primaryDetector"))

        scan = TripleAxisScan(
            instrument=instrument,
            axis=axis,
            counts=counts,
            errors=np.sqrt(np.clip(counts, 0.0, None)),
            monitor=monitor,
            time=time,
            metadata=metadata,
        )
        data_group = entry.get("data")
        if data_group is not None:
            for channel in PSD_CHANNELS + SECONDARY_DETECTORS:
                if channel not in data_group:
                    continue
                detector = instrument.ensure_detector(channel)
                detector.set_counts(np.asarray(data_group[channel][()]))
            if "time" in data_group:
                try:
                    scan.add_spectator_channel("time", np.asarray(data_group["time"][()]))
                except ValueError:
                    pass
        for key in SPECTATOR_KEYS:
            values = _read_series(entry, key)
            if values is None:
                continue
            try:
                scan.add_spectator_channel(key.split(".")[-1], np.asarray(values))
            except ValueError:
                continue
        scan.record_treatment(f"Translated from NeXus file '{path.name}'")
        return scan


__all__ = ["translate_nexus_file"]
