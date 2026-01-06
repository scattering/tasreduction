import json
from pathlib import Path

import h5py
import numpy as np

from tasreduction.nexus import translate_nexus_file


def _write_grouped_file(path: Path, root_name: str, axis_data, counts_data, *,
                        axis_spec: str, signal_spec: str, monitor: np.ndarray,
                        include_axis_dataset: bool = True):
    with h5py.File(path, "w") as handle:
        entry = handle.create_group(root_name)
        entry.create_dataset("title", data="demo".encode("utf-8"))
        instrument = entry.create_group("instrument")
        instrument.create_dataset("name", data="BT-7".encode("utf-8"))
        program = entry.create_group("program_data")
        cfg = {
            "description": "synthetic scan",
            "xAxis": axis_spec,
            "yAxis": signal_spec,
            "loops": [
                {
                    "vary": [
                        [
                            axis_spec,
                            {
                                "list": {
                                    "value": axis_data.tolist(),
                                }
                            },
                        ]
                    ]
                }
            ],
        }
        program.create_dataset("data", data=json.dumps(cfg).encode("utf-8"))
        logs = entry.create_group("DAS_logs")
        motor = logs.create_group(axis_spec.split(".")[0])
        if include_axis_dataset:
            motor.create_dataset("softPosition", data=axis_data)
        counter = logs.create_group("counter")
        counter.create_dataset("liveROI", data=counts_data)
        counter.create_dataset("liveMonitor", data=monitor)
        counter.create_dataset("liveTime", data=np.full_like(counts_data, 1.0))


def test_translate_modern_entry_root(tmp_path):
    axis = np.linspace(-1.0, 1.0, 5)
    counts = np.linspace(10.0, 50.0, 5)
    monitor = np.linspace(100.0, 500.0, 5)
    path = tmp_path / "modern.nxs.bt7"
    _write_grouped_file(
        path,
        "entry",
        axis,
        counts,
        axis_spec="monoBlade01.softPosition",
        signal_spec="counter.liveROI",
        monitor=monitor,
    )

    scan = translate_nexus_file(str(path))
    assert np.allclose(scan.axis, axis)
    assert np.allclose(scan.counts, counts)
    assert np.allclose(scan.monitor, monitor)
    assert scan.metadata.get("ScanVariable") == "monoBlade01.softPosition"
    assert scan.instrument.metadata["instrument_name"] == "BT-7"


def test_translate_unpolarized_root_with_loop_fallback(tmp_path):
    axis = np.linspace(30.0, 31.0, 4)
    counts = np.array([5.0, 6.0, 7.0, 8.0])
    monitor = np.array([200.0])  # single value should broadcast
    path = tmp_path / "legacy.nxs.bt7"
    _write_grouped_file(
        path,
        "unpolarized",
        axis,
        counts,
        axis_spec="sampleTwoTheta",
        signal_spec="counter.liveROI",
        monitor=monitor,
        include_axis_dataset=False,
    )

    scan = translate_nexus_file(str(path))
    assert np.allclose(scan.axis, axis)
    assert np.allclose(scan.counts, counts)
    assert np.allclose(scan.monitor, np.full_like(counts, monitor[0]))
    assert scan.metadata.get("ScanVariable") == "sampleTwoTheta"
