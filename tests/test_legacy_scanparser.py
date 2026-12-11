"""The legacy ICE scan-description parser on the range forms BT-7 files use.

The start~stop form below is copied from the ScanDescr line of a BT-7 ICE file of
January 2008 (exp. 9175).  It failed with "data type 'Float64' not understood"
on NumPy 2 before the dtype names in scanparser.py were lower-cased.
"""

from tasreduction.legacy.scanparser import scanparser

START_STOP = (
    "Scan:SubID=9175:JType=VECTOR:Fixed=1:FixedE=14.7:Npts=31:Counts=200.0:Prefac=1.0:"
    "DetectorType=Detector:CountType=Monitor:Filename=fieldscansplusminus:HoldScan=0.0:"
    "Range=Q=0.505~0.48~0.0 0.485~0.515~0.0 s:Range=E=0.0 0.0 s:Comment=E=2.9 neg:Title=diagscanplusminus"
)


def test_start_stop_range_parses_with_current_numpy():
    parser = scanparser(START_STOP)
    assert parser.get_varying() == ["qx", "qy"]
    qx = parser.ranges["qx"]
    assert qx["start"] == 0.505 and qx["stop"] == 0.485
    assert abs(qx["step"] - (0.485 - 0.505) / 30) < 1e-12
