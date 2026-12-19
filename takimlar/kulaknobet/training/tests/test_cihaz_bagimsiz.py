"""Mic-independence training changes (19 Dec): Freq-MixStyle, device-response augmentation, per-device sources,
test-only guard for the outdoor (acikhava) recordings. All training-only: features / graph unchanged."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import egit  # noqa: E402


def test_freq_mixstyle_off_is_identity_and_shape_kept():
    x = torch.randn(8, 1, 96, 64)
    assert torch.equal(egit.freq_mixstyle(x, 0.0), x)
    y = egit.freq_mixstyle(x, 1.0)
    assert y.shape == x.shape and torch.isfinite(y).all()


def test_freq_mixstyle_mixes_per_mel_bin_statistics():
    torch.manual_seed(0)
    # two "devices": same content, different per-bin colouring
    base = torch.randn(1, 1, 96, 64)
    a = base + torch.linspace(-3, 3, 64)
    b = base - torch.linspace(-3, 3, 64)
    x = torch.cat([a.repeat(16, 1, 1, 1), b.repeat(16, 1, 1, 1)])
    y = egit.freq_mixstyle(x, 1.0, alfa=0.3)
    # per-bin time means move towards each other (mixing), time pattern after per-bin standardisation is kept
    gap_before = (x[:16].mean(2) - x[16:].mean(2)).abs().mean()
    gap_after = (y[:16].mean(2) - y[16:].mean(2)).abs().mean()
    assert gap_after < gap_before
    z = lambda t: (t - t.mean(2, keepdim=True)) / t.std(2, keepdim=True)
    assert torch.allclose(z(y), z(x), atol=1e-3)


def test_cihaz_tepkisi_keeps_length_level_and_finite():
    rng = np.random.default_rng(1)
    x = (np.sin(2 * np.pi * 230 * np.arange(egit.W) / 16000) * 0.1).astype(np.float32)
    for _ in range(50):
        y = egit.cihaz_tepkisi(rng, x)
        assert y.shape == x.shape and y.dtype == np.float32 and np.isfinite(y).all()
        assert 0.4 < egit.rms(y) / egit.rms(x) < 2.5      # level-matched (soft limiter may change it a bit)


def test_source_groups():
    assert egit.kendi_mic("icsalon_iphone") and egit.kendi_mic("icsalon_dji") and egit.kendi_mic("hall_a")
    assert not egit.kendi_mic("dji_flip")
    assert egit.sadece_test("acikhava_iphone") and egit.sadece_test("acikhava_dji") and egit.sadece_test("hall_b")
    assert not egit.sadece_test("icsalon_dji")


def test_kendi_gurultu_genel_arka_plana_karisir():
    """Stage 2b: our-mic windows (both labels) are mixed into PUBLIC backgrounds; public clips are untouched."""
    rng = np.random.default_rng(3)
    sr = egit.ozellik.SR

    def klip(kaynak, etiket, genlik):
        ses = (rng.standard_normal(3 * sr) * genlik * 32767).astype(np.int16)
        return egit.Klip(ses, etiket, "train", kaynak + str(etiket), kaynak, kaynak + ".wav")

    kd, ka = klip("icsalon_dji", 1, 0.05), klip("icsalon_dji", 0, 0.001)
    gd, ga = klip("itu_aris", 1, 0.05), klip("fsd50k", 0, 0.05)
    kume = egit.EgitimKumesi(egit.Havuz([kd, gd]), egit.Havuz([ka, ga]), None, 10, 1, artirma=True,
                             genel_arka=egit.Havuz([ga]), kendi_gurultu=1.0)
    x = egit.kirp(rng, egit.f32(ka))
    g = kume.genel_gurultu(rng, x, ka)
    assert g is not None and g.shape == x.shape and egit.rms(g) > 1.2 * egit.rms(x)   # noise was added
    assert kume.genel_gurultu(rng, egit.kirp(rng, egit.f32(gd)), gd) is None          # public clip: rule not applied
    kume.kendi_gurultu = 0.0
    assert kume.genel_gurultu(rng, x, ka) is None                                     # 0 = old behaviour
