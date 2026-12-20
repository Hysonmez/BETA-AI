"""Loudspeaker re-recording alignment and own-data split rules (hall B test-only, re-recordings training-only)."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

KOK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(KOK / "src"))
sys.path.insert(0, str(KOK / "training"))
import ozellik as o  # noqa: E402
import kendi_veri_hazirla as kv  # noqa: E402


def _manifest(tmp: Path) -> Path:
    rng = np.random.default_rng(0)
    rows = []
    for i in range(6):
        for etiket in ("drone", "arka_plan"):
            t = np.arange(16000 * 5) / 16000
            x = (0.3 * np.sin(2 * np.pi * (180 + 40 * i) * t) if etiket == "drone" else 0.05 * rng.standard_normal(t.size))
            dosya = f"a/{etiket}_{i}.wav"
            (tmp / "a").mkdir(parents=True, exist_ok=True)
            o.wav_yaz(tmp / dosya, x, 16000)
            rows.append({"file": dosya, "label": etiket, "split": "train" if i < 4 else "test", "group": f"g{i}",
                         "source": "itu_aris"})
    with open(tmp / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return tmp / "manifest.csv"


def test_yeniden_kayit_hizalama(tmp_path):
    m = _manifest(tmp_path)
    liste = tmp_path / "liste"
    subprocess.run([sys.executable, str(KOK / "training" / "yeniden_kayit.py"), "hazirla", "--manifest", str(m),
                    "--cikis", str(liste), "--dakika", "0.6", "--min-s", "2", "--max-s", "4"], check=True)
    oynatilan = {r["file"] for r in csv.DictReader(open(liste / "liste.csv"))}
    assert oynatilan and all(f.endswith(("_0.wav", "_1.wav", "_2.wav", "_3.wav")) for f in oynatilan), "test clips played"
    x, sr = o.wav_oku(liste / "liste.wav")
    gecikme, ppm = 2.3, 200e-6
    t = np.arange(int((gecikme + len(x) / sr + 3) * 48000)) / 48000
    y = np.interp((t - gecikme) / (1 + ppm) * sr, np.arange(len(x)), x, left=0, right=0) * 0.4
    y += 0.005 * np.random.default_rng(1).standard_normal(len(y))
    o.wav_yaz(tmp_path / "k.wav", y, 48000)
    import yeniden_kayit as yk
    h = yk.hizala(tmp_path / "k.wav", liste, tmp_path / "k")
    assert h["guvenilir"] and abs(h["kayma_ppm"] - 200) < 20
    a = list(csv.DictReader(open(liste / "liste.csv")))
    b = list(csv.DictReader(open(tmp_path / "k.etiketler.csv")))
    hata = max(abs(float(rb["start_s"]) - (gecikme + float(ra["start_s"]) * (1 + ppm))) for ra, rb in zip(a, b))
    assert hata < 0.01


@pytest.mark.parametrize("satir,beklenen", [
    ({"type": "rerecord", "venue": "room-r", "split_plan": "test"}, ("own_rerecord", "train")),
    ({"type": "hover", "venue": "hall-a", "split_plan": ""}, ("hall_a", "train")),
    ({"type": "hover", "venue": "hall-a", "split_plan": "val"}, ("hall_a", "val")),
    ({"type": "continuous", "venue": "hall-b", "split_plan": "train"}, ("hall_b", "test")),
    ({"type": "street", "venue": "kadikoy", "split_plan": "val"}, ("own_bg", "val")),
])
def test_split_kurallari(satir, beklenen):
    assert kv.kaynak_ve_split(satir) == beklenen


def test_kendi_veri_uctan_uca(tmp_path):
    k = tmp_path / "kayit"
    k.mkdir()
    rng = np.random.default_rng(3)
    x = 0.02 * rng.standard_normal(48000 * 30)
    o.wav_yaz(k / "a01_hover_5m.wav", x, 48000)
    (k / "a01_hover_5m.olaylar.csv").write_text("zaman_s,olay\n10.0,drone_on\n18.0,drone_off\n")
    o.wav_yaz(k / "b01_continuous.wav", x, 48000)
    (k / "b01_continuous.olaylar.csv").write_text("zaman_s,olay\n12.0,drone_on\n")
    kol = "id,date,venue,type,distance,file,device,sample_rate,gain,start_time,duration_s,peak_dbfs,clip_ratio,events_file,split_plan,notes\n"
    (k / "sessions.csv").write_text(kol
        + "a01_hover_5m,2026-12-17,hall-a,hover,5m,a01_hover_5m.wav,hw,48000,60%,t,30,-20,0,a01_hover_5m.olaylar.csv,train,\n"
        + "b01_continuous,2026-12-18,hall-b,continuous,,b01_continuous.wav,hw,48000,60%,t,30,-20,0,b01_continuous.olaylar.csv,train,\n")
    subprocess.run([sys.executable, str(KOK / "training" / "kendi_veri_hazirla.py"), "--kayit", str(k),
                    "--cikis", str(tmp_path / "own")], check=True)
    rows = list(csv.DictReader(open(tmp_path / "own" / "manifest.csv")))
    hall_b = [r for r in rows if r["source"] == "hall_b"]
    assert hall_b and all(r["split"] == "test" for r in hall_b)
    d = [r for r in rows if r["source"] == "hall_a" and r["label"] == "drone"]
    assert len(d) == 1 and abs(float(d[0]["duration_s"]) - 7.0) < 0.05          # 10..18 s minus 0.5 s edges
    bg = [r for r in rows if r["source"] == "hall_a" and r["label"] == "arka_plan"]
    assert all(float(r["start_s"]) + float(r["duration_s"]) <= 8.0 + 1e-6 or float(r["start_s"]) >= 20.0 - 1e-6 for r in bg)


def test_sessions_device_comma(tmp_path):
    """ALSA device names contain a comma (hw:1,0). Old writers left it unquoted (columns shifted -> events_file
    lost -> flights read as background); new writers quote it. Both must parse to the same row."""
    kol = ("id,date,venue,type,distance,file,device,sample_rate,gain,start_time,duration_s,peak_dbfs,clip_ratio,"
           "events_file,split_plan,notes\n")
    eski = "a01_hover_5m,2026-12-17,hall-a,hover,5m,a01_hover_5m.wav,hw:1,0,48000,60%,t,30,-20,0,a01_hover_5m.olaylar.csv,,\n"
    yeni = 'a01_hover_5m,2026-12-17,hall-a,hover,5m,a01_hover_5m.wav,"hw:1,0",48000,60%,t,30,-20,0,a01_hover_5m.olaylar.csv,,\n'
    for i, satir in enumerate((eski, yeni)):
        (tmp_path / f"s{i}.csv").write_text(kol + satir)
        r = kv.sessions_oku(tmp_path / f"s{i}.csv")[0]
        assert r["device"] == "hw:1,0" and r["sample_rate"] == "48000"
        assert r["events_file"] == "a01_hover_5m.olaylar.csv" and r["split_plan"] == "" and r["notes"] == ""
    (tmp_path / "bozuk.csv").write_text(kol + "a,b,c\n")
    with pytest.raises(SystemExit):
        kv.sessions_oku(tmp_path / "bozuk.csv")


def test_ayri_disarida(tmp_path):
    """split_plan=ayri (held-out hall-A drone-off recording) never reaches the manifest."""
    k = tmp_path / "kayit"; k.mkdir()
    x = (0.05 * np.random.default_rng(1).standard_normal(48000 * 20)).astype(np.float32)
    for ad in ("a00_hall-bg_na", "a02_hall-bg_na"):
        o.wav_yaz(k / f"{ad}.wav", x, 48000)
        (k / f"{ad}.olaylar.csv").write_text("zaman_s,olay\n")
    kol = ("id,date,venue,type,distance,file,device,sample_rate,gain,start_time,duration_s,peak_dbfs,clip_ratio,"
           "events_file,split_plan,notes\n")
    (k / "sessions.csv").write_text(kol
        + 'a00_hall-bg_na,2026-12-17,hall-a,hall-bg,na,a00_hall-bg_na.wav,"hw:1,0",48000,60%,t,20,-20,0,a00_hall-bg_na.olaylar.csv,,\n'
        + 'a02_hall-bg_na,2026-12-17,hall-a,hall-bg,na,a02_hall-bg_na.wav,"hw:1,0",48000,60%,t,20,-20,0,a02_hall-bg_na.olaylar.csv,ayri,\n')
    subprocess.run([sys.executable, str(KOK / "training" / "kendi_veri_hazirla.py"), "--kayit", str(k),
                    "--cikis", str(tmp_path / "own")], check=True)
    rows = list(csv.DictReader(open(tmp_path / "own" / "manifest.csv")))
    assert rows and all("a02" not in r["group"] for r in rows) and any("a00" in r["group"] for r in rows)
