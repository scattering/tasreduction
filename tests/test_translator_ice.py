"""translate_ice_file through readice (skipped where readice is not installed)."""
import numpy as np
import pytest

pytest.importorskip("readice")

from tasreduction.translator import translate_ice_file

ICE_TEXT = """#ICE           0.4.0
#Filename    fpx811931
#Date        2015-02-04 17:26:27 EST
#InstrName   BT7
#Epoch       1423088787.88
#ExptID      20210
#Signal      8 Detector
#Reference   6 Time
#FixedE      Ei 1
#Lattice     5.96 5.96 17.2 90 90 120
#Orient      1 1 0 0 0 1
#MonoSpacing 3.35416
#AnaSpacing  3.35416
#AnalyzerDetectorMode 6 Undefined
#AnalyzerFocusMode ENERGY
#ScanDescr   Scan:Type=6:Fixed=0:FixedE=1:CountType=Time:Counts=10.0:Range=A4=85.27 0.25:Npts=3:DetectorType=Detector:Filename=fpx:Title=FindPeak
#Columns A3 A4 Time Monitor Detector A5 AnalyzerBlade01 PSDC00
101.872 85.02 10.0 7300 40 N/A 95.0 3
101.872 85.27 10.0 7310 50 N/A 95.0 5
101.872 85.52 10.0 7305 45 N/A 95.0 4
"""


def test_translate_ice_file_uses_the_scanned_motor(tmp_path):
    path = tmp_path / "fpx811931.bt7"
    path.write_text(ICE_TEXT)
    scan = translate_ice_file(str(path))
    assert np.allclose(scan.axis, [85.02, 85.27, 85.52])
    assert np.allclose(scan.counts, [40, 50, 45])
    assert np.allclose(scan.monitor, [7300, 7310, 7305])
    assert scan.metadata.as_dict().get("ScanVariable") == "a4"
    assert np.allclose(np.asarray(scan.instrument.analyzer.blades[0], dtype=float), 95.0)
