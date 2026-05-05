from tas_copilot_contracts import ToolCall, ToolResultStatus

from tasreduction.copilot_plugin import get_tool_specs, run_tool


def _payload(scan_id, counts, monitor=None):
    axis = [0.0, 1.0]
    return {
        "scan_id": scan_id,
        "axis": axis,
        "counts": counts,
        "errors": [1.0, 1.0],
        "monitor": monitor or [1.0, 1.0],
        "metadata": {"ScanVariable": "a3"},
    }


def _call(namespace, name, arguments):
    return ToolCall(
        tool_namespace=namespace,
        tool_name=name,
        arguments=arguments,
        caller_workflow="test",
    )


def test_get_tool_specs_exposes_reduction_tools():
    tools = {(spec.namespace, spec.name) for spec in get_tool_specs()}

    assert ("tas.reduction", "translate_ice_file") in tools
    assert ("tas.file_arithmetic", "add_scans") in tools
    assert ("tas.file_arithmetic", "subtract_background") in tools
    assert ("tas.corrections", "normalize_to_monitor") in tools
    assert ("tas.corrections", "apply_detailed_balance") in tools


def test_add_scans_returns_derived_lineage():
    result = run_tool(
        _call(
            "tas.file_arithmetic",
            "add_scans",
            {"scans": [_payload("scan-a", [100.0, 120.0]), _payload("scan-b", [200.0, 220.0], [2.0, 2.0])]},
        )
    )

    assert result.status == ToolResultStatus.success
    assert result.output["lineage"]["operation"] == "add_scans"
    assert result.output["lineage"]["input_ids"] == ["scan-a", "scan-b"]
    assert "Combined 2 scans" in result.output["scan"]["treatments"][-1]


def test_subtract_background_returns_derived_lineage():
    result = run_tool(
        _call(
            "tas.file_arithmetic",
            "subtract_background",
            {"signal": _payload("signal", [100.0, 120.0]), "background": _payload("background", [10.0, 20.0])},
        )
    )

    assert result.status == ToolResultStatus.success
    assert result.output["lineage"]["operation"] == "subtract_background"
    assert result.output["lineage"]["input_ids"] == ["signal", "background"]
    assert "Background subtracted" in result.output["scan"]["treatments"][-1]


def test_normalize_to_monitor_returns_payload():
    result = run_tool(
        _call(
            "tas.corrections",
            "normalize_to_monitor",
            {"scan": _payload("scan-a", [10.0, 20.0], [1.0, 2.0]), "target_monitor": 1.0},
        )
    )

    assert result.status == ToolResultStatus.success
    assert result.output["scan"]["monitor"] == [1.0, 1.0]
    assert result.output["lineage"]["operation"] == "normalize_to_monitor"


def test_apply_detailed_balance_requires_energy_and_temperature():
    payload = _payload("scan-a", [10.0, 20.0])
    result = run_tool(_call("tas.corrections", "apply_detailed_balance", {"scan": payload}))

    assert result.status == ToolResultStatus.error
    assert result.errors[0].code == "ValueError"


def test_translate_ice_file_validates_path():
    result = run_tool(_call("tas.reduction", "translate_ice_file", {}))

    assert result.status == ToolResultStatus.validation_failed
    assert result.errors[0].code == "missing_path"
