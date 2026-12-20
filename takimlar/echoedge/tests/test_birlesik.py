"""Birleşik Ses V2 + IMU Çift Aşamalı Doğrulama Sistemi test paketi.

1) Saf NumPy <-> SciPy IMU ön uç eşdeğerliği ve 3B rotasyon değişmezliği
2) Saf V2 8-sınıf ön işleme, kalibre edilmiş insan skoru ve WAV I/O doğruluğu
3) Ritim doğrulayıcı, Motion Gate, Sessizlik Kapısı ve Çift Aşamalı Doğrulama motoru
4) Eşzamanlı zaman damgalı tamponlar ve paralel `EszamanliMotor` senaryo testleri
5) Sıfır `scipy` / `scikit-learn` izolasyon testleri (`canli_panel.py`, `degerlendir.py`)
6) SSH TUI çizim testi ve sıfır-bağımlılıklı Web Paneli HTTP API testi
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORIG_IMU_ROOT = PROJECT_ROOT.parent / "gemstone-imu-sar"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import onnxruntime  # noqa: F401

    HAS_ORT = True
except ImportError:
    HAS_ORT = False

from src.canli_panel import panel_metni_olustur
from src.donanim import ImuAkisi, MikrofonAkisi
from src.es_zamanli_motor import EszamanliMotor
from src.imu_onuc import DEFAULT_FS, extract_features, highpass_filter
from src.karar_fuzyon import (
    AudioTemporalTracker,
    CiftAsamaliDogrulayici,
    SessizlikKapisi,
    check_motion_gate,
    fuse_audio_imu,
    verify_rhythm,
)
from src.ses_onuc import (
    SES_V2_SINIFLARI,
    EdgeAudio3Ch,
    hesapla_v2_insan_skoru,
    sliding_windows,
    wav_kaydet,
    wav_oku_16k,
)
from src.web_panel import WebPanelSunucu


def _random_3d_rotation(rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q.astype(np.float32)


def _make_rhythm_signal(fs: int = DEFAULT_FS, duration_s: float = 5.0, hit_hz: float = 2.0) -> np.ndarray:
    n = int(round(fs * duration_s))
    t = np.arange(n, dtype=np.float32) / float(fs)
    sig = np.zeros((n, 3), dtype=np.float32)
    sig[:, 2] = 1.0
    t_hit = 0.25
    while t_hit < duration_s - 0.1:
        dt = t - t_hit
        mask = (dt >= 0.0) & (dt < 0.25)
        sig[mask, 2] += 0.08 * np.exp(-25.0 * dt[mask]) * np.sin(2.0 * np.pi * 45.0 * dt[mask])
        t_hit += 1.0 / hit_hz
    return sig


def _make_single_impact(fs: int = DEFAULT_FS, duration_s: float = 5.0) -> np.ndarray:
    n = int(round(fs * duration_s))
    t = np.arange(n, dtype=np.float32) / float(fs)
    sig = np.zeros((n, 3), dtype=np.float32)
    sig[:, 2] = 1.0
    dt = t - 2.0
    mask = (dt >= 0.0) & (dt < 0.30)
    sig[mask, 0] += 0.09 * np.exp(-22.0 * dt[mask]) * np.sin(2.0 * np.pi * 40.0 * dt[mask])
    return sig


class TestOnucEsdegerlik(unittest.TestCase):
    def test_imu_rotation_invariance(self) -> None:
        rng = np.random.default_rng(42)
        sig = _make_rhythm_signal(duration_s=2.0)
        rot = sig @ _random_3d_rotation(rng).T
        f1 = extract_features(sig, fs=DEFAULT_FS)
        f2 = extract_features(rot, fs=DEFAULT_FS)
        self.assertEqual(f1.shape, (3, 32, 32))
        np.testing.assert_allclose(f1, f2, atol=1e-3)

    def test_imu_pure_numpy_matches_scipy_on_real_clips(self) -> None:
        if not ORIG_IMU_ROOT.is_dir():
            self.skipTest("Referans gemstone-imu-sar klasörü yok")
        npz_list = sorted((PROJECT_ROOT / "test-seti/imu").glob("*.npz"))[:6]
        self.assertGreaterEqual(len(npz_list), 2)
        for p in npz_list:
            with np.load(p) as d:
                acc = np.asarray(d["accel"], dtype=np.float32)
            np_feat = extract_features(acc, fs=DEFAULT_FS, mode="full")
            code = (
                f"import sys, numpy as np; sys.path.insert(0, {str(ORIG_IMU_ROOT)!r}); "
                "from src.imu_frontend import extract_features; "
                f"d = np.load({str(p)!r}); "
                "out = extract_features(d['accel'], fs=225, mode='full'); "
                "sys.stdout.buffer.write(out.tobytes())"
            )
            res = subprocess.run([sys.executable, "-c", code], capture_output=True, check=True)
            scipy_feat = np.frombuffer(res.stdout, dtype=np.float32).reshape(3, 32, 32)
            max_diff = float(np.max(np.abs(np_feat - scipy_feat)))
            self.assertLess(max_diff, 1e-3, msg=f"{p.name} max_diff={max_diff}")

    def test_ses_v2_feature_calibration_and_wav_roundtrip(self) -> None:
        rng = np.random.default_rng(7)
        ses = rng.normal(0.0, 0.1, size=48000).astype(np.float32)
        ex = EdgeAudio3Ch(PROJECT_ROOT / "model/ses/config_v2.json")
        v2_feat = ex(ses)
        self.assertEqual(v2_feat.shape, (1, 3, 64, 301))
        self.assertEqual(v2_feat.dtype, np.float32)
        self.assertGreaterEqual(float(v2_feat.min()), -6.0)
        self.assertLessEqual(float(v2_feat.max()), 6.0)
        self.assertEqual(len(sliding_windows(ses, 48000, 16000)), 1)

        # Kalibrasyon: gürültü baskınken arka plan engellenir, yardım çağrısında geçer
        p_bg = np.array([0.09, 0.08, 0.07, 0.05, 0.05, 0.08, 0.13, 0.45], dtype=np.float32)
        s_bg = hesapla_v2_insan_skoru(p_bg)
        self.assertTrue(s_bg["arkaplan_baskin"])
        self.assertLess(s_bg["insan_skoru"], 0.40)

        p_help = np.array([0.76, 0.06, 0.04, 0.04, 0.02, 0.02, 0.03, 0.03], dtype=np.float32)
        s_help = hesapla_v2_insan_skoru(p_help)
        self.assertFalse(s_help["arkaplan_baskin"])
        self.assertGreater(s_help["insan_skoru"], 0.85)
        self.assertEqual(s_help["en_yuksek_insan_sinif"], "help_speech")

        with tempfile.TemporaryDirectory() as td:
            wav_path = Path(td) / "test.wav"
            wav_kaydet(wav_path, ses)
            okunan = wav_oku_16k(wav_path)
            self.assertEqual(len(okunan), 48000)
            self.assertLess(float(np.max(np.abs(ses - okunan))), 1e-4)


class TestKararVeCiftAsamaliDogrulama(unittest.TestCase):
    def test_rhythm_distinguishes_periodic_vs_single(self) -> None:
        r_yes = verify_rhythm(_make_rhythm_signal(duration_s=5.0, hit_hz=2.0), fs=DEFAULT_FS)
        r_no = verify_rhythm(_make_single_impact(duration_s=5.0), fs=DEFAULT_FS)
        self.assertTrue(r_yes["is_rhythmic"])
        self.assertFalse(r_no["is_rhythmic"])

    def test_audio_tracker_v2_only_and_noise_suppression(self) -> None:
        tracker = AudioTemporalTracker(ema_alpha=0.5, hit_threshold=0.58)
        with self.assertRaises(ValueError):
            tracker.update(np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32))

        p_help = np.array([0.75, 0.05, 0.05, 0.05, 0.02, 0.02, 0.03, 0.03], dtype=np.float32)
        out1 = tracker.update(p_help, ses_aktif=True)
        out2 = tracker.update(p_help, ses_aktif=True)
        self.assertEqual(out2["sinif_adi"], SES_V2_SINIFLARI[0])
        self.assertGreaterEqual(out2["ardisik_isabet"]["insan_sesi"], 2)
        self.assertGreater(out2["dict_olasilik"]["insan_sesi"], 0.80)
        self.assertFalse(out1["arkaplan_baskin"])

        p_env = np.array([0.05, 0.05, 0.04, 0.02, 0.02, 0.04, 0.18, 0.60], dtype=np.float32)
        for _ in range(4):
            out_bg = tracker.update(p_env, ses_aktif=True)
        self.assertTrue(out_bg["arkaplan_baskin"])
        self.assertEqual(out_bg["ardisik_isabet"]["insan_sesi"], 0)

    def test_two_stage_verification_all_paths(self) -> None:
        gyro_quiet = np.zeros((100, 3), dtype=np.float32)
        gyro_move = np.full((100, 3), 25.0, dtype=np.float32)
        self.assertFalse(check_motion_gate(gyro_quiet))
        self.assertTrue(check_motion_gate(gyro_move))

        dog = CiftAsamaliDogrulayici(korelasyon_pencere_sn=6.0)
        rit_ok = {"is_rhythmic": True, "rhythm_score": 0.65, "num_peaks": 5, "estimated_hz": 2.0}
        rit_no = {"is_rhythmic": False, "rhythm_score": 0.0, "num_peaks": 0, "estimated_hz": 0.0}

        # 1) Yalnızca Ses V2 -> Aşama 1A
        s1_ses = dog.degerlendir(
            audio_probs={"insan_sesi": 0.88, "non_help_speech": 0.02, "environmental_noise": 0.02},
            imu_prob=0.10,
            rhythm_info=rit_no,
            audio_hits={"insan_sesi": 2},
            imu_hits=0,
            timestamp_s=10.0,
        )
        self.assertEqual(s1_ses["olay"], "ASAMA_1_SES_ON_TESPIT")
        self.assertEqual(s1_ses["asama"], 1)
        self.assertFalse(s1_ses["asama2_onay"])
        self.assertEqual(s1_ses["oncelik"], "YUKSEK")

        # 2) Korelasyon penceresi içinde (t=12.5) IMU gelince -> Aşama 2 ZAMAN_KORELASYONLU
        s2_corr = dog.degerlendir(
            audio_probs={"insan_sesi": 0.12, "non_help_speech": 0.10, "environmental_noise": 0.70},
            imu_prob=0.84,
            rhythm_info=rit_ok,
            audio_hits={"insan_sesi": 0},
            imu_hits=2,
            timestamp_s=12.5,
        )
        self.assertEqual(s2_corr["olay"], "DOGRULANMIS_KAZAZEDE")
        self.assertEqual(s2_corr["asama"], 2)
        self.assertTrue(s2_corr["asama2_onay"])
        self.assertEqual(s2_corr["korelasyon_modu"], "ZAMAN_KORELASYONLU")
        self.assertGreater(s2_corr["guven"], s1_ses["guven"])

        # 3) Pencere dolduktan sonra (t=20.0) yalnızca IMU -> Aşama 1B
        s1_imu = dog.degerlendir(
            audio_probs={"insan_sesi": 0.05},
            imu_prob=0.85,
            rhythm_info=rit_ok,
            audio_hits={"insan_sesi": 0},
            imu_hits=2,
            timestamp_s=20.0,
        )
        self.assertEqual(s1_imu["olay"], "ASAMA_1_IMU_ON_TESPIT")
        self.assertEqual(s1_imu["asama"], 1)
        self.assertFalse(s1_imu["asama2_onay"])

        # 4) Eşzamanlı Ses V2 + IMU -> KRİTİK, ESZAMANLI
        s2_sync = dog.degerlendir(
            audio_probs={"insan_sesi": 0.90},
            imu_prob=0.88,
            rhythm_info=rit_ok,
            audio_hits={"insan_sesi": 3},
            imu_hits=3,
            timestamp_s=21.0,
            senkron_fark_ms=12.4,
        )
        self.assertEqual(s2_sync["olay"], "DOGRULANMIS_KAZAZEDE")
        self.assertEqual(s2_sync["oncelik"], "KRITIK")
        self.assertEqual(s2_sync["korelasyon_modu"], "ESZAMANLI")
        self.assertEqual(s2_sync["senkron_fark_ms"], 12.4)
        self.assertGreater(s2_sync["guven"], 0.90)

        # 5) Cihaz hareketliyken bloke
        blk = dog.degerlendir(
            audio_probs={"insan_sesi": 0.90},
            imu_prob=0.90,
            rhythm_info=rit_ok,
            device_moving=True,
            timestamp_s=22.0,
        )
        self.assertEqual(blk["olay"], "CIHAZ_HAREKETLI")
        self.assertEqual(blk["oncelik"], "YOK")

        # Durumsuz sarmalayıcı da aynı sonucu üretir
        stateless = fuse_audio_imu(
            audio_probs={"insan_sesi": 0.88},
            imu_prob=0.86,
            rhythm_info=rit_ok,
            audio_hits={"insan_sesi": 2},
            imu_hits=2,
        )
        self.assertEqual(stateless["olay"], "DOGRULANMIS_KAZAZEDE")
        self.assertEqual(stateless["oncelik"], "KRITIK")

    def test_fast_hpf_matches_scipy_and_fast(self) -> None:
        if not ORIG_IMU_ROOT.is_dir():
            self.skipTest("Referans gemstone-imu-sar klasörü yok")
        npz_path = sorted((PROJECT_ROOT / "test-seti/imu").glob("*.npz"))[0]
        with np.load(npz_path) as d:
            acc = np.asarray(d["accel"], dtype=np.float32)[:450]
        fast_hp = highpass_filter(acc, fs=DEFAULT_FS)
        code = (
            f"import sys, numpy as np; sys.path.insert(0, {str(ORIG_IMU_ROOT)!r}); "
            "from src.imu_frontend import highpass_filter; "
            f"d = np.load({str(npz_path)!r}); "
            "out = highpass_filter(d['accel'][:450], fs=225); "
            "sys.stdout.buffer.write(out.tobytes())"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, check=True)
        scipy_hp = np.frombuffer(res.stdout, dtype=np.float32).reshape(acc.shape)
        self.assertLess(float(np.max(np.abs(fast_hp - scipy_hp))), 1e-4)

    def test_sessizlik_kapisi_blocks_floor_and_passes_impulse(self) -> None:
        rng = np.random.default_rng(11)
        kapi = SessizlikKapisi()
        for _ in range(8):
            ses_bos = rng.normal(0.0, 0.0025, size=16000).astype(np.float32)
            imu_bos = rng.normal(0.0, 0.0015, size=(450, 3)).astype(np.float32)
            imu_bos[:, 2] += 1.0
            kapi.kalibrasyon_ornegi_ekle(ses_bos, imu_bos, fs=DEFAULT_FS)
        kapi.kalibrasyonu_tamamla()

        ses_bos = rng.normal(0.0, 0.0025, size=16000).astype(np.float32)
        imu_bos = rng.normal(0.0, 0.0015, size=(450, 3)).astype(np.float32)
        imu_bos[:, 2] += 1.0
        durum_bos = kapi.degerlendir(ses_bos, imu_bos, fs=DEFAULT_FS)
        self.assertFalse(durum_bos["ses_aktif"])
        self.assertFalse(durum_bos["imu_aktif"])

        ses_darbe = ses_bos.copy()
        ses_darbe[4000:4800] += 0.12 * np.sin(2.0 * np.pi * 600.0 * np.arange(800, dtype=np.float32) / 16000.0)
        imu_darbe = _make_rhythm_signal(duration_s=2.0, hit_hz=2.0)
        durum_darbe = kapi.degerlendir(ses_darbe, imu_darbe, fs=DEFAULT_FS)
        self.assertTrue(durum_darbe["ses_aktif"])
        self.assertTrue(durum_darbe["imu_aktif"])

    def test_veri_topla_v2_simulate_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cmd = (
                "import sys; sys.modules['scipy'] = None; sys.modules['sklearn'] = None; "
                "sys.argv = ['veri_topla.py', '--sinif', 'help_speech', '--imu-etiket', 'darbe_vurus', "
                f"'--mekan', 'masa_test', '--klip', '1', '--sure', '1.0', '--geri-sayim', '0', "
                f"'--cikti-dizini', {td!r}, '--audio-backend', 'simulate', '--imu-backend', 'simulate']; "
                f"sys.path.insert(0, {str(PROJECT_ROOT)!r}); "
                "from src.veri_topla import main; main()"
            )
            subprocess.run([sys.executable, "-c", cmd], check=True)
            meta = Path(td) / "metadata.csv"
            self.assertTrue(meta.is_file())
            satirlar = meta.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(satirlar), 2)
            self.assertIn("senkron_fark_ms", satirlar[0])
            wavs = list((Path(td) / "ses/train/help_speech").glob("*.wav"))
            npzs = list((Path(td) / "imu").glob("*.npz"))
            self.assertEqual(len(wavs), 1)
            self.assertEqual(len(npzs), 1)


class TestEszamanliMotorVeArayuz(unittest.TestCase):
    def test_donanim_synced_timestamps_and_scenarios(self) -> None:
        mik = MikrofonAkisi(backend="simulate", senaryo="gurultu")
        imu = ImuAkisi(backend="simulate", senaryo="gurultu")
        mik.baslat()
        imu.baslat()
        try:
            mik.senaryo_ayarla("cift_dogrulama")
            imu.senaryo_ayarla("cift_dogrulama")
            import time

            time.sleep(0.25)
            s_buf, s_rms, s_ts = mik.snapshot_zamanli()
            a_buf, g_buf, i_en, i_ts = imu.snapshot_zamanli()
            self.assertEqual(len(s_buf), 48000)
            self.assertEqual(a_buf.shape[1], 3)
            self.assertEqual(g_buf.shape[1], 3)
            self.assertGreater(s_ts, 0.0)
            self.assertGreater(i_ts, 0.0)
            self.assertGreater(len(s_rms), 0)
            self.assertGreater(len(i_en), 0)
        finally:
            mik.durdur()
            imu.durdur()

    def test_eszamanli_motor_demo_parallel(self) -> None:
        motor = EszamanliMotor(
            audio_backend="simulate",
            imu_backend="simulate",
            kalibrasyon_sn=0.0,
            senaryo="hareketli",
            demo_motor=True,
        )
        motor.baslat()
        try:
            import time

            time.sleep(0.35)
            d_mov = motor.adim_calistir()
            self.assertIn("senkron_fark_ms", d_mov)
            self.assertIn("paralel_dongu_ms", d_mov)
            self.assertEqual(d_mov["fuzyon"]["olay"], "CIHAZ_HAREKETLI")

            motor.senaryo_ayarla("gurultu")
            time.sleep(0.2)
            d_bg = motor.adim_calistir()
            self.assertFalse(d_bg["fuzyon"]["asama2_onay"])
        finally:
            motor.durdur()

    def test_web_panel_endpoints(self) -> None:
        motor = EszamanliMotor(
            audio_backend="simulate",
            imu_backend="simulate",
            kalibrasyon_sn=0.0,
            senaryo="cift_dogrulama",
            demo_motor=True,
        )
        sunucu = WebPanelSunucu(motor=motor, host="127.0.0.1", port=0, adim_sn=0.15)
        host, port = sunucu.baslat()
        try:
            base = f"http://{host}:{port}"
            with urllib.request.urlopen(f"{base}/", timeout=5) as r:
                self.assertEqual(r.status, 200)
                html = r.read().decode("utf-8")
                self.assertIn("Çift Aşamalı Doğrulama", html)

            with urllib.request.urlopen(f"{base}/api/state", timeout=5) as r:
                self.assertEqual(r.status, 200)
                st = json.loads(r.read().decode("utf-8"))
                self.assertIn("fuzyon", st)
                self.assertIn("asama", st["fuzyon"])
                self.assertEqual(len(st["ses_siniflar"]), 8)

            req = urllib.request.Request(
                f"{base}/api/action",
                data=json.dumps({"action": "scenario", "value": "sadece_ses"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                self.assertEqual(r.status, 200)
                resp = json.loads(r.read().decode("utf-8"))
                self.assertTrue(resp["ok"])
                self.assertEqual(resp["state"]["senaryo"], "sadece_ses")
        finally:
            sunucu.durdur()

    @unittest.skipIf(not HAS_ORT, "onnxruntime kurulu değil")
    def test_zero_scipy_sklearn_degerlendir_and_sonuc_schema(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sonuc_p = Path(td) / "sonuc.json"
            cmd = (
                "import sys; sys.modules['scipy'] = None; sys.modules['sklearn'] = None; "
                f"sys.argv = ['degerlendir.py', '--model-dizini', {str(PROJECT_ROOT / 'model')!r}, "
                f"'--test-seti', {str(PROJECT_ROOT / 'test-seti')!r}, '--sonuc', {str(sonuc_p)!r}]; "
                f"sys.path.insert(0, {str(PROJECT_ROOT)!r}); "
                "from src.degerlendir import main; main()"
            )
            subprocess.run([sys.executable, "-c", cmd], check=True)
            data = json.loads(sonuc_p.read_text(encoding="utf-8"))
            self.assertIsInstance(data.get("metrik_adi"), str)
            self.assertTrue(data["metrik_adi"].strip())
            self.assertIsInstance(data.get("metrik_degeri"), (int, float))
            self.assertGreaterEqual(data["metrik_degeri"], 0.90)
            self.assertEqual(data.get("ornek_sayisi"), 160)
            self.assertIn("cift_asamali_f1", data["ek_metrikler"])
            for k in ("fps", "gecikme_ort_ms", "gecikme_p95_ms", "ornek_sayisi"):
                val = data.get(k)
                self.assertIsInstance(val, (int, float))
                self.assertFalse(isinstance(val, bool))
                self.assertTrue(math.isfinite(val))
            for k, v in data["ek_metrikler"].items():
                self.assertIsInstance(k, str)
                self.assertIsInstance(v, (int, float))
                self.assertFalse(isinstance(v, bool))
                self.assertTrue(math.isfinite(v))
            self.assertTrue((Path(td) / "detay_rapor.json").is_file())

    def test_zero_scipy_sklearn_canli_panel_demo_sim(self) -> None:
        cmd = (
            "import sys; sys.modules['scipy'] = None; sys.modules['sklearn'] = None; "
            "sys.argv = ['canli_panel.py', '--audio-backend', 'simulate', '--imu-backend', 'simulate', "
            "'--demo-motor', '--kalibrasyon-sn', '0', '--no-tui', '--sure', '0.6', '--adim-sn', '0.25']; "
            f"sys.path.insert(0, {str(PROJECT_ROOT)!r}); "
            "from src.canli_panel import main; main()"
        )
        res = subprocess.run([sys.executable, "-c", cmd], capture_output=True, text=True, check=True)
        self.assertIn("SES=", res.stdout)
        self.assertIn("ASAMA=", res.stdout)
        self.assertIn("FUZYON=", res.stdout)

    def test_tui_render_sizes(self) -> None:
        durum = {
            "calisma_sn": 12.3,
            "senkron_fark_ms": 4.2,
            "paralel_dongu_ms": 18.7,
            "korelasyon_pencere_sn": 6.0,
            "ses_backend": "gstreamer",
            "ses_provider": "TIDLExecutionProvider",
            "ses_toplam_ms": 17.0,
            "ses_model_ms": 9.4,
            "ses_rms_seri": [0.01 * (i % 8) for i in range(48)],
            "ses_ema_probs": [0.72, 0.08, 0.05, 0.04, 0.03, 0.03, 0.03, 0.02],
            "ses_ham_probs": [0.76, 0.07, 0.04, 0.04, 0.02, 0.03, 0.02, 0.02],
            "ses_insan_skoru": 0.91,
            "ses_arkaplan_baskin": False,
            "ses_ardisik_isabet": {"insan_sesi": 3, "acil_vokal": 3, "zayif_vokal": 0},
            "imu_backend": "spi",
            "imu_provider": "CPUExecutionProvider",
            "imu_toplam_ms": 5.2,
            "imu_gercek_fs": 224.8,
            "imu_enerji_seri": [0.004 * (i % 10) for i in range(48)],
            "imu_ema_prob": 0.91,
            "imu_ham_prob": 0.94,
            "ritim": {"is_rhythmic": True, "rhythm_score": 0.62, "num_peaks": 6, "estimated_hz": 2.0},
            "cihaz_hareketli": False,
            "fuzyon": {
                "olay": "DOGRULANMIS_KAZAZEDE",
                "kanal": "ses_v2+imu_cift_dogrulama",
                "guven": 0.97,
                "oncelik": "KRITIK",
                "asama": 2,
                "asama2_onay": True,
                "korelasyon_modu": "ESZAMANLI",
                "asama1_ses": {"durum": "ONAYLANDI", "tutma_kalan_sn": 6.0, "sinif": "help_speech"},
                "asama1_imu": {"durum": "ONAYLANDI", "tutma_kalan_sn": 6.0, "ritim_ok": True},
                "aciklama": "Ses V2 (Yardım Çağrısı) ve ritmik IMU darbesi eşzamanlı doğrulandı.",
            },
            "kayit_acik": True,
            "son_loglar": ["15:00:01 | A2 [KRITIK] DOGRULANMIS_KAZAZEDE %97"],
        }
        for w, h in ((80, 24), (120, 36)):
            out = panel_metni_olustur(durum, genislik=w, yukseklik=h)
            self.assertIn("T3-GEM-O1 ENKAZ DİNLEME DÜĞÜMÜ", out)
            self.assertIn("ÇİFT AŞAMALI DOĞRULAMA", out)
            self.assertIn("DOGRULANMIS_KAZAZEDE", out)
            self.assertIn("darbe_vurus", out)


if __name__ == "__main__":
    unittest.main()
