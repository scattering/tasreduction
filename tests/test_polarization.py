import numpy as np

from tasreduction.dataset import TripleAxisScan
from tasreduction.instrument import TripleAxisInstrument
from tasreduction.metadata import TripleAxisMetadata
from tasreduction.polarization import PolarizationConfig, polarization_correct


def _make_scan(counts, monitor):
    inst = TripleAxisInstrument()
    metadata = TripleAxisMetadata()
    metadata.set("ScanVariable", "axis")
    return TripleAxisScan(
        instrument=inst,
        axis=np.linspace(-1, 1, len(counts)),
        counts=np.asarray(counts, dtype=float),
        errors=np.sqrt(np.maximum(counts, 1.0)),
        monitor=np.asarray(monitor, dtype=float),
        metadata=metadata,
    )


def test_polarization_correction_recovers_cross_sections():
    true_sections = {
        "++": np.array([100.0, 80.0]),
        "+-": np.array([20.0, 25.0]),
        "-+": np.array([15.0, 18.0]),
        "--": np.array([60.0, 55.0]),
    }
    pi = 0.9
    pf = 0.85
    monitor = np.full(2, 1000.0)
    matrix = np.array(
        [
            [0.25 * (1 + pi) * (1 + pf), 0.25 * (1 + pi) * (1 - pf), 0.25 * (1 - pi) * (1 + pf), 0.25 * (1 - pi) * (1 - pf)],
            [0.25 * (1 + pi) * (1 - pf), 0.25 * (1 + pi) * (1 + pf), 0.25 * (1 - pi) * (1 - pf), 0.25 * (1 - pi) * (1 + pf)],
            [0.25 * (1 - pi) * (1 + pf), 0.25 * (1 - pi) * (1 - pf), 0.25 * (1 + pi) * (1 + pf), 0.25 * (1 + pi) * (1 - pf)],
            [0.25 * (1 - pi) * (1 - pf), 0.25 * (1 - pi) * (1 + pf), 0.25 * (1 + pi) * (1 - pf), 0.25 * (1 + pi) * (1 + pf)],
        ]
    )
    sections_vec = np.vstack([true_sections[state] for state in ("++", "+-", "-+", "--")])
    measured = matrix @ sections_vec
    scans = {}
    for idx, state in enumerate(("++", "+-", "-+", "--")):
        scans[state] = _make_scan(measured[idx], monitor)
    corrected = polarization_correct(scans, PolarizationConfig(incident_polarization=pi, analyzer_polarization=pf))
    for state in ("++", "+-", "-+", "--"):
        assert np.allclose(corrected[state].counts, true_sections[state], rtol=1e-6)
