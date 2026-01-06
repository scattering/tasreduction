import numpy as np

from tasreduction.combination import add_scans
from tasreduction.dataset import TripleAxisScan
from tasreduction.instrument import TripleAxisInstrument
from tasreduction.metadata import TripleAxisMetadata


def _scan(axis, counts, monitor, *, scan_variable="a3"):
    inst = TripleAxisInstrument()
    metadata = TripleAxisMetadata()
    metadata.set("ScanVariable", scan_variable)
    return TripleAxisScan(
        instrument=inst,
        axis=np.asarray(axis, dtype=float),
        counts=np.asarray(counts, dtype=float),
        errors=np.sqrt(np.maximum(counts, 1.0)),
        monitor=np.asarray(monitor, dtype=float),
        metadata=metadata,
    )


def test_add_scans_monitor_normalization():
    scan1 = _scan([0.0, 1.0], [100.0, 120.0], [1.0, 1.0])
    scan2 = _scan([0.0, 1.0], [200.0, 220.0], [2.0, 2.0])

    merged = add_scans([scan1, scan2])

    # monitor normalization preserves per-point intensities
    assert np.allclose(merged.counts, [100.0, 115.0])
    assert np.allclose(merged.monitor, np.full(2, merged.monitor[0]))
    # metadata is retained
    assert merged.metadata.get("ScanVariable") == "a3"
