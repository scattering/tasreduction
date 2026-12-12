"""TAS co-pilot plugin entry points for tasreduction."""

from __future__ import annotations

from typing import Any

import numpy as np

from .combination import add_scans, subtract_scans
from .dataset import TripleAxisScan
from .instrument import TripleAxisInstrument
from .metadata import TripleAxisMetadata
from .translator import translate_ice_file


def get_tool_specs():
    from tas_copilot_contracts import Availability, ImplementationType, PermissionLevel, SideEffectLevel, ToolSpec

    common = {
        "version": "0.1.0",
        "availability": Availability.available,
        "implementation_type": ImplementationType.python_entrypoint,
        "required_dependencies": ["tasreduction"],
        "provenance_policy": "Record scan payload ids, parameters, tasreduction version, and derived-data lineage hints.",
        "enabled_by_default": True,
        "owner_repo": "git@github.com:scattering/tasreduction.git",
        "documentation_url": "https://github.com/scattering/tasreduction",
        "maintainer": "William Ratcliff",
    }
    return [
        ToolSpec(
            name="translate_ice_file",
            namespace="tas.reduction",
            description="Translate a BT-7 ICE/NICE file into a reduction scan summary when optional readers are available.",
            input_schema={"type": "object", "required": ["path"], "properties": {"path": {"type": "string"}, "signal_channel": {"type": "string"}}},
            output_schema={"type": "object"},
            side_effect_level=SideEffectLevel.local_files,
            preconditions=["Input file is readable.", "Optional reader dependencies are installed."],
            postconditions=["No file contents are modified."],
            permissions_required=[PermissionLevel.writes_local_files],
            **common,
        ),
        ToolSpec(
            name="add_scans",
            namespace="tas.file_arithmetic",
            description="Add compatible scan payloads with monitor normalization and uncertainty propagation.",
            input_schema={"type": "object", "required": ["scans"], "properties": {"scans": {"type": "array"}, "axis_eps": {"type": "number"}}},
            output_schema={"type": "object"},
            side_effect_level=SideEffectLevel.local_files,
            preconditions=["At least one scan payload is supplied."],
            postconditions=["Derived scan payload includes treatment and lineage hints."],
            permissions_required=[PermissionLevel.writes_local_files],
            **common,
        ),
        ToolSpec(
            name="subtract_background",
            namespace="tas.file_arithmetic",
            description="Subtract a background scan from a signal scan with interpolation and uncertainty propagation.",
            input_schema={"type": "object", "required": ["signal", "background"], "properties": {"signal": {"type": "object"}, "background": {"type": "object"}}},
            output_schema={"type": "object"},
            side_effect_level=SideEffectLevel.local_files,
            preconditions=["Signal and background scan payloads are compatible."],
            postconditions=["Derived scan payload includes treatment and lineage hints."],
            permissions_required=[PermissionLevel.writes_local_files],
            **common,
        ),
        ToolSpec(
            name="normalize_to_monitor",
            namespace="tas.corrections",
            description="Normalize one scan payload to monitor counts.",
            input_schema={"type": "object", "required": ["scan"], "properties": {"scan": {"type": "object"}, "target_monitor": {"type": "number"}}},
            output_schema={"type": "object"},
            side_effect_level=SideEffectLevel.local_files,
            preconditions=["Scan payload includes monitor counts."],
            postconditions=["Derived scan payload includes treatment and lineage hints."],
            permissions_required=[PermissionLevel.writes_local_files],
            **common,
        ),
        ToolSpec(
            name="apply_detailed_balance",
            namespace="tas.corrections",
            description="Apply detailed-balance correction to a scan payload with E and Temp metadata.",
            input_schema={"type": "object", "required": ["scan"], "properties": {"scan": {"type": "object"}}},
            output_schema={"type": "object"},
            side_effect_level=SideEffectLevel.local_files,
            preconditions=["Scan metadata includes E and Temp arrays."],
            postconditions=["Derived scan payload includes treatment and lineage hints."],
            permissions_required=[PermissionLevel.writes_local_files],
            **common,
        ),
    ]


def run_tool(call):
    from tas_copilot_contracts import ProvenanceRecord, ToolError, ToolResult, ToolResultStatus

    dispatch = {
        ("tas.reduction", "translate_ice_file"): _translate_ice_file,
        ("tas.file_arithmetic", "add_scans"): _add_scans,
        ("tas.file_arithmetic", "subtract_background"): _subtract_background,
        ("tas.corrections", "normalize_to_monitor"): _normalize_to_monitor,
        ("tas.corrections", "apply_detailed_balance"): _apply_detailed_balance,
    }
    handler = dispatch.get((call.tool_namespace, call.tool_name))
    if handler is None:
        return _result(call, ToolResult, ToolResultStatus.validation_failed, errors=[ToolError(code="unknown_tool", message=f"Unknown tasreduction tool {call.tool_namespace}.{call.tool_name}")])
    try:
        return handler(call, ToolResult, ToolResultStatus, ToolError, ProvenanceRecord)
    except Exception as exc:
        return _result(call, ToolResult, ToolResultStatus.error, errors=[ToolError(code=exc.__class__.__name__, message=str(exc))])


def _translate_ice_file(call, ToolResult, ToolResultStatus, ToolError, ProvenanceRecord):
    path = call.arguments.get("path")
    if not path:
        return _result(call, ToolResult, ToolResultStatus.validation_failed, errors=[ToolError(code="missing_path", message="path is required")])
    try:
        scan = translate_ice_file(path, signal_channel=call.arguments.get("signal_channel"))
    except ImportError as exc:
        return _result(call, ToolResult, ToolResultStatus.unavailable, errors=[ToolError(code="optional_dependency_missing", message=str(exc))])
    return _result(call, ToolResult, ToolResultStatus.success, output={"scan": _scan_to_payload(scan), "lineage": {"input_paths": [path]}}, provenance=[ProvenanceRecord(source_type="data_file", source_id=path, method="tasreduction.translate_ice_file")])


def _add_scans(call, ToolResult, ToolResultStatus, ToolError, ProvenanceRecord):
    payloads = call.arguments.get("scans") or []
    if not payloads:
        return _result(call, ToolResult, ToolResultStatus.validation_failed, errors=[ToolError(code="missing_scans", message="scans is required")])
    scans = [_payload_to_scan(payload) for payload in payloads]
    combined = add_scans(scans, axis_eps=float(call.arguments.get("axis_eps", 1e-4)))
    return _result(call, ToolResult, ToolResultStatus.success, output={"scan": _scan_to_payload(combined), "lineage": _lineage(payloads, "add_scans")})


def _subtract_background(call, ToolResult, ToolResultStatus, ToolError, ProvenanceRecord):
    signal_payload = call.arguments.get("signal")
    background_payload = call.arguments.get("background")
    if not signal_payload or not background_payload:
        return _result(call, ToolResult, ToolResultStatus.validation_failed, errors=[ToolError(code="missing_scan", message="signal and background are required")])
    result = subtract_scans(_payload_to_scan(signal_payload), _payload_to_scan(background_payload))
    return _result(call, ToolResult, ToolResultStatus.success, output={"scan": _scan_to_payload(result), "lineage": _lineage([signal_payload, background_payload], "subtract_background")})


def _normalize_to_monitor(call, ToolResult, ToolResultStatus, ToolError, ProvenanceRecord):
    payload = call.arguments.get("scan")
    if not payload:
        return _result(call, ToolResult, ToolResultStatus.validation_failed, errors=[ToolError(code="missing_scan", message="scan is required")])
    scan = _payload_to_scan(payload)
    scan.normalize_to_monitor(target_monitor=call.arguments.get("target_monitor"))
    return _result(call, ToolResult, ToolResultStatus.success, output={"scan": _scan_to_payload(scan), "lineage": _lineage([payload], "normalize_to_monitor")})


def _apply_detailed_balance(call, ToolResult, ToolResultStatus, ToolError, ProvenanceRecord):
    payload = call.arguments.get("scan")
    if not payload:
        return _result(call, ToolResult, ToolResultStatus.validation_failed, errors=[ToolError(code="missing_scan", message="scan is required")])
    scan = _payload_to_scan(payload)
    scan.detailed_balance()
    return _result(call, ToolResult, ToolResultStatus.success, output={"scan": _scan_to_payload(scan), "lineage": _lineage([payload], "apply_detailed_balance")})


def _payload_to_scan(payload: dict[str, Any]) -> TripleAxisScan:
    metadata = TripleAxisMetadata.from_mapping(payload.get("metadata", {}))
    errors = payload.get("errors")
    monitor = payload.get("monitor")
    return TripleAxisScan(
        instrument=TripleAxisInstrument(),
        axis=np.asarray(payload["axis"], dtype=float),
        counts=np.asarray(payload["counts"], dtype=float),
        errors=np.asarray(errors if errors is not None else np.sqrt(np.maximum(payload["counts"], 1.0)), dtype=float),
        monitor=np.asarray(monitor if monitor is not None else np.ones(len(payload["axis"])), dtype=float),
        time=None if payload.get("time") is None else np.asarray(payload["time"], dtype=float),
        metadata=metadata,
        spectator_channels={key: np.asarray(value, dtype=float) for key, value in payload.get("spectator_channels", {}).items()},
        treatments=list(payload.get("treatments", [])),
    )


def _scan_to_payload(scan: TripleAxisScan) -> dict[str, Any]:
    return {
        "axis": scan.axis.tolist(),
        "counts": scan.counts.tolist(),
        "errors": scan.errors.tolist(),
        "monitor": scan.monitor.tolist(),
        "time": None if scan.time is None else scan.time.tolist(),
        "metadata": scan.metadata.as_dict(),
        "spectator_channels": {key: value.tolist() for key, value in scan.spectator_channels.items()},
        "treatments": list(scan.treatments),
    }


def _lineage(payloads: list[dict[str, Any]], operation: str) -> dict[str, Any]:
    return {
        "operation": operation,
        "input_ids": [payload.get("scan_id") or payload.get("datafile_id") for payload in payloads if payload.get("scan_id") or payload.get("datafile_id")],
    }


def _result(call, ToolResult, status, output=None, errors=None, provenance=None):
    return ToolResult(
        status=status,
        output=output,
        errors=errors or [],
        tool_name=call.tool_name,
        tool_namespace=call.tool_namespace,
        tool_version="0.1.0",
        provenance=provenance or [],
    )
