"""Compile-log parser (format captured from a real 11_00_06_00 compile of our CNN, 16 Dec 2026)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from derle import log_incele  # noqa: E402

TABLO = """\x1b[35;1m====\x1b[0m
------------------------- Subgraph Information Summary -------------------------
-------------------------------------------------------------------------------
|          Core           |      No. of Nodes       |   Number of Subgraphs   |
-------------------------------------------------------------------------------
| C7x                     |                      {c7x} |                       {alt} |
| CPU                     |                       {cpu} |                       x |
-------------------------------------------------------------------------------
\x1b[32;1m======================== Subgraph Compiled Successfully ========================
"""


def test_tablo_gecer():
    r = log_incele(TABLO.format(c7x=23, alt=1, cpu=0), onnx_dugum=23)
    assert r["kapi_gecti"] and r["log_bicimi"] == "summary_table" and r["toplam_dugum"] == 23


def test_cpu_dugumu_kalir():
    assert not log_incele(TABLO.format(c7x=22, alt=1, cpu=1), onnx_dugum=23)["kapi_gecti"]


def test_iki_alt_grafik():
    assert not log_incele(TABLO.format(c7x=23, alt=2, cpu=0), onnx_dugum=23)["kapi_gecti"]


def test_onnx_dugum_sayisi_uyusmaz():
    assert not log_incele(TABLO.format(c7x=20, alt=1, cpu=0), onnx_dugum=23)["kapi_gecti"]


def test_eski_bicim_ve_bos_log():
    eski = "Final number of subgraphs created are : 1\nOffloaded Nodes - 23, Total Nodes - 23\nSubgraph Compiled Successfully"
    assert log_incele(eski)["kapi_gecti"]
    assert not log_incele("garbage")["kapi_gecti"]
