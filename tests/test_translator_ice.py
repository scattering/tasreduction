"""translate_ice_file: the file read by tas-data-readers where it is installed, else by readice."""
import importlib.util
import sys

import numpy as np
import pytest

from tasreduction.translator import read_ice_dataset, translate_ice_file


def _installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


GENERAL = _installed("tas_data_readers") and _installed("tas_data_readers.ice_scan")
READICE = _installed("readice")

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


@pytest.mark.skipif(not (GENERAL or READICE), reason="neither tas-data-readers nor readice is installed")
def test_translate_ice_file_uses_the_scanned_motor(tmp_path):
    path = tmp_path / "fpx811931.bt7"
    path.write_text(ICE_TEXT)
    scan = translate_ice_file(str(path))
    assert np.allclose(scan.axis, [85.02, 85.27, 85.52])
    assert np.allclose(scan.counts, [40, 50, 45])
    assert np.allclose(scan.monitor, [7300, 7310, 7305])
    assert scan.metadata.as_dict().get("ScanVariable") == "a4"
    assert np.allclose(np.asarray(scan.instrument.analyzer.blades[0], dtype=float), 95.0)
    assert scan.treatments[-1] == "ICE file 'fpx811931.bt7' read by " + ("tas_data_readers.ice_scan" if GENERAL else "readice")


@pytest.mark.skipif(not GENERAL, reason="tas-data-readers with its ICE reader is not installed")
def test_the_general_reader_follows_readices_conventions(tmp_path):
    path = tmp_path / "fpx811931.bt7"
    path.write_text(ICE_TEXT + "#BT7:END\n")
    dataset, reader = read_ice_dataset(str(path))
    meta, data = dataset.metadata, dataset.data
    assert reader == "tas_data_readers.ice_scan"
    assert (meta.count_type, meta.signal, meta.analyzerdetectormode, meta.analyzerfocusmode) == ("time", "detector", "undefined", "energy")
    assert meta.varying == ["a4"] and meta.ranges["a4"]["step"] == pytest.approx(0.25)
    assert (meta.efixed, meta.ef, meta.monochromator_dspacing, meta.epoch) == ("ei", 1.0, 3.35416, 1423088787.88)
    assert (meta.lattice.c, meta.lattice.gamma, meta.orientation.orient2) == (17.2, 120.0, [0.0, 0.0, 1.0])
    assert (meta.filename, meta.filebase, meta.fileseq_number, meta.experiment_id, meta.instrument) == ("fpx811931", "fpx", "811931", "20210", "bt7")
    assert not hasattr(meta, "date") and not hasattr(meta, "bt7:end")
    assert np.allclose(data.a4, [85.02, 85.27, 85.52]) and np.isnan(data.a5).all()      # N/A: NaN (readice: text)


@pytest.mark.skipif(not (GENERAL and READICE), reason="needs both tas-data-readers and readice")
def test_both_readers_give_the_same_scan(tmp_path, monkeypatch):
    path = tmp_path / "fpx811931.bt7"
    path.write_text(ICE_TEXT)
    general = translate_ice_file(str(path))
    monkeypatch.setitem(sys.modules, "tas_data_readers.ice_scan", None)
    legacy = translate_ice_file(str(path))
    for name in ("axis", "counts", "monitor", "errors"):
        assert np.array_equal(getattr(general, name), getattr(legacy, name))
    a, b = general.metadata.as_dict(), legacy.metadata.as_dict()
    assert set(a) == set(b)
    for key in a:
        if key in ("lattice", "orientation"):
            assert vars(a[key]) == vars(b[key])
        elif key != "a5":
            assert a[key] == b[key], key
    blades = [np.asarray(x, dtype=float) for x in general.instrument.analyzer.blades if x is not None]
    assert blades and all(np.array_equal(x, np.asarray(y, dtype=float)) for x, y in zip(blades, [y for y in legacy.instrument.analyzer.blades if y is not None]))
