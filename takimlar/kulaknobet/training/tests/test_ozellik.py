import time
import wave

import numpy as np
import pytest

import ozellik as o


def _sinyal(tohum=0, n=o.PENCERE):
    rng = np.random.default_rng(tohum)
    return (0.1 * rng.standard_normal(n)).astype(np.float32)


def test_sekil_ve_tur():
    lm = o.log_mel(_sinyal())
    assert lm.shape == (o.N_KARE, o.N_MEL) == (96, 64)
    assert lm.dtype == np.float32
    g = o.ozellik(_sinyal(), (np.zeros(64), np.ones(64)))
    assert g.shape == (1, 1, 96, 64) and g.dtype == np.float32


def test_yanlis_uzunluk_reddedilir():
    with pytest.raises(ValueError):
        o.log_mel(np.zeros(o.PENCERE - 1, dtype=np.float32))


def test_deterministik():
    x = _sinyal(3)
    a, b = o.log_mel(x), o.log_mel(x.copy())
    assert np.array_equal(a, b)


def test_mel_dosyasi_ureteciyle_ayni():
    W = np.load(o.MEL_YOLU, allow_pickle=False)
    assert W.shape == (257, 64) and W.dtype == np.float32
    assert np.array_equal(W, o.mel_filtre_olustur())
    assert (W.sum(axis=0) > 0).all(), "every mel band must cover at least one FFT bin"


def test_referans_uygulama_ile_esit():
    """Independent loop implementation with scipy's periodic Hann (PC only)."""
    sig = pytest.importorskip("scipy.signal")
    x = _sinyal(7).astype(np.float64)
    xp = np.pad(x, (120, 120), mode="reflect")
    win = sig.get_window("hann", 400, fftbins=True)
    W = o.mel_filtre_olustur().astype(np.float64)
    ref = np.empty((96, 64))
    for i in range(96):
        kare = np.zeros(512)
        kare[:400] = xp[160 * i:160 * i + 400] * win
        ref[i] = np.log((np.abs(np.fft.fft(kare)[:257]) ** 2) @ W + 1e-6)
    assert np.allclose(o.log_mel(x.astype(np.float32)), ref, atol=1e-4)


def test_kare_merkezleri():
    """Frame i is centred on original sample 160*i + 80: an impulse there dominates frame i."""
    x = np.zeros(o.PENCERE, dtype=np.float32)
    x[160 * 50 + 80] = 1.0
    enerji = np.exp(o.log_mel(x)).sum(axis=1)
    assert int(np.argmax(enerji)) == 50


def test_sinus_dogru_mel_bandinda():
    t = np.arange(o.PENCERE) / o.SR
    x = (0.5 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)
    bant = int(np.argmax(o.log_mel(x).mean(axis=0)))
    merkez = o._mel_to_hz(np.linspace(o._hz_to_mel(o.F_MIN), o._hz_to_mel(o.F_MAX), o.N_MEL + 2))[bant + 1]
    assert abs(merkez - 1000.0) < 120.0


def test_hiz_pc():
    x = _sinyal()
    o.log_mel(x)
    sureler = []
    for _ in range(50):
        t = time.perf_counter()
        o.log_mel(x)
        sureler.append((time.perf_counter() - t) * 1000)
    ms = sorted(sureler)[len(sureler) // 2]        # median: robust to background load on the dev machine
    assert ms < 5.0, f"{ms:.2f} ms per window (median)"


def test_normalizasyon(tmp_path):
    yol = tmp_path / "n.json"
    yol.write_text('{"ortalama": %s, "std": %s}' % ([1.0] * 64, [2.0] * 64))
    ort, std = o.normalizasyon_yukle(yol)
    lm = o.log_mel(_sinyal())
    assert np.allclose(o.normalize(lm, ort, std), (lm - 1.0) / 2.0, atol=1e-6)


@pytest.mark.parametrize("bit", [16, 24, 32])
def test_wav_gidis_donus(tmp_path, bit):
    x = _sinyal(1, 8000)
    yol = tmp_path / f"a{bit}.wav"
    if bit == 16:
        o.wav_yaz(yol, x)
        y, sr = o.wav_oku(yol)
        assert sr == 16000 and y.shape == x.shape
        assert np.max(np.abs(y - x)) < 1.0 / 32767 + 1e-6
    else:
        olcek = 2 ** (bit - 1)
        q = np.clip(np.round(x.astype(np.float64) * olcek), -olcek, olcek - 1).astype(np.int64)
        b = q.astype("<i4").tobytes() if bit == 32 else b"".join(int(v).to_bytes(3, "little", signed=True) for v in q)
        with wave.open(str(yol), "wb") as w:
            w.setnchannels(1); w.setsampwidth(bit // 8); w.setframerate(48000); w.writeframes(b)
        y, sr = o.wav_oku(yol)
        assert sr == 48000 and np.max(np.abs(y - x)) < 2.0 / olcek + 1e-6


def test_wav_stereo_ortalama(tmp_path):
    yol = tmp_path / "s.wav"
    sol = np.full(100, 1000, dtype="<i2"); sag = np.full(100, -1000, dtype="<i2")
    with wave.open(str(yol), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(np.stack([sol, sag], 1).tobytes())
    y, _ = o.wav_oku(yol)
    assert y.shape == (100,) and np.allclose(y, 0.0)


@pytest.mark.parametrize("sr_in,sr_out,n", [(48000, 16000, 46080), (22050, 16000, 22050),
                                             (44100, 16000, 44100), (48000, 16000, 5)])
def test_yeniden_ornekleme_scipy_ile_ayni(sr_in, sr_out, n):
    sig = pytest.importorskip("scipy.signal")
    from math import gcd
    x = np.random.default_rng(0).standard_normal(n)
    g = gcd(sr_in, sr_out)
    ref = sig.resample_poly(x, sr_out // g, sr_in // g)
    y = o.yeniden_ornekle(x, sr_in, sr_out)
    assert y.shape == ref.shape
    assert np.max(np.abs(y - ref)) < 1e-6


def test_pencereler():
    x = np.arange(o.PENCERE + 3 * 4000, dtype=np.float32)
    w = o.pencereler(x, 4000)
    assert w.shape == (4, o.PENCERE) and w[1, 0] == 4000
    assert o.pencereler(np.zeros(10), 4000).shape == (0, o.PENCERE)


def test_scipy_bagimliligi_yok():
    """Board-side modules must not import scipy/librosa/soundfile/torch."""
    import ast
    from pathlib import Path
    yasak = {"scipy", "librosa", "soundfile", "torch", "torchaudio", "sklearn", "pandas"}
    for yol in (Path(o.__file__).parent).glob("*.py"):
        agac = ast.parse(yol.read_text(encoding="utf-8"))
        for d in ast.walk(agac):
            adlar = [a.name for a in d.names] if isinstance(d, ast.Import) else \
                [d.module or ""] if isinstance(d, ast.ImportFrom) else []
            for ad in adlar:
                assert ad.split(".")[0] not in yasak, f"{yol.name} imports {ad}"
