"""Arayüzün çevrimdışı HTTP, algılama, kayıt ve sensör sınamaları."""
import csv
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "arayuz"))
import donanim
import sunucu
from motor import Motor, neden_turkce
from tespit import Tespit


class TestDedektoru:
    model_dizini = KOK / "model"
    saglayici = "CPUExecutionProvider"
    siniflar = ["drone", "bird"]

    def tespit_et(self, kare, zamanlar, **ayar):
        zamanlar.update(on_isleme_ms=1, model_ms=2, son_isleme_ms=1, toplam_ms=4)
        return [Tespit(40, 45, 80, 85, .95, 0)]


class ArayuzTesti(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dizin = tempfile.TemporaryDirectory()
        cls.kok = Path(cls.dizin.name)
        cls.motor = Motor(TestDedektoru(), cls.kok / "kayit")
        cls.sensor = donanim.Sensorler(str(cls.kok))
        app = sunucu.Uygulama(cls.motor, cls.sensor, cls.kok / "yukle", str(cls.kok))
        cls.http = sunucu.sunucu_kur(app, "127.0.0.1", 0)
        cls.url = f"http://127.0.0.1:{cls.http.server_port}"
        threading.Thread(target=cls.http.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.motor.durdur()
        cls.http.shutdown()
        cls.http.server_close()
        cls.dizin.cleanup()

    def istek(self, yol, veri=None, ad=None):
        if isinstance(veri, dict):
            veri = json.dumps(veri).encode()
        baslik = {"X-Dosya-Adi": ad} if ad else {}
        with urlopen(Request(self.url + yol, veri, baslik), timeout=8) as yanit:
            govde = yanit.read()
            if yanit.headers.get_content_type() == "application/json":
                return json.loads(govde)
            return govde

    def hata(self, kod, *args):
        with self.assertRaises(HTTPError) as yanit:
            self.istek(*args)
        self.assertEqual(kod, yanit.exception.code)
        yanit.exception.close()

    def test_donanim_yok(self):
        self.assertFalse(self.istek("/api/kaynaklar")["kameralar"])
        self.assertIsNone(self.istek("/api/donanim")["imu"])
        self.hata(404, "/api/baslat", {"tur": "kamera", "kimlik": "/dev/video9"})
        self.hata(404, "/api/baslat", {"tur": "ornek", "kimlik": "/etc/passwd"})

    def test_imu_istemcileri(self):
        self.sensor.imu_kuyruk.append((1, {"accel": [1, 2, 3]}))
        self.assertEqual(len(self.sensor.imu_al(0)), 1)
        self.assertEqual(len(self.sensor.imu_al(0)), 1)
        self.assertEqual(self.sensor.imu_al(1), [])
        self.assertEqual(neden_turkce("kanat 7Hz"), "kanat çırpma 7 Hz")

    def test_ayar(self):
        self.hata(400, "/api/ayar", {"esik": "nan"})
        self.hata(400, "/api/ayar", {"takip": "false"})
        ayar = self.istek("/api/ayar", {"esik": 2, "takip": False})
        self.assertEqual(ayar["esik"], .95)
        self.assertFalse(ayar["takip"])

    def test_yukleme_hatalari(self):
        self.hata(400, "/api/yukle", b"abc", "yanlis.txt")
        self.hata(415, "/api/yukle", b"abc", "bozuk.mp4")
        self.assertFalse(list((self.kok / "yukle").glob("*.parca")))

    def test_iio_birim_donusumu(self):
        aygit = self.kok / "sys/bus/iio/devices/iio:device0"
        aygit.mkdir(parents=True)
        for ad, deger in {"name": "deneme", "in_temp_raw": 12000, "in_temp_offset": -2000,
                          "in_temp_scale": 2, "in_accel_x_raw": 10, "in_accel_scale": .1}.items():
            (aygit / ad).write_text(str(deger))
        bulunan = donanim.iio_aygitlar(str(self.kok))[0]
        self.assertEqual(donanim.iio_cevre_oku(bulunan)["sicaklik_c"], 20)
        self.assertEqual(donanim.iio_imu_oku(bulunan)["accel"], [1.0])

    def test_video(self):
        self.hata(409, "/api/kayit", {"acik": True})
        self.istek("/api/ayar", {"esik": .35, "takip": True, "hizli": False})
        yol = self.kok / "test.avi"
        yaz = cv2.VideoWriter(str(yol), cv2.VideoWriter_fourcc(*"MJPG"), 8, (160, 120))
        self.assertTrue(yaz.isOpened())
        for i in range(20):
            yaz.write(np.full((120, 160, 3), i * 10, np.uint8))
        yaz.release()
        video = self.istek("/api/yukle", yol.read_bytes(), "../test.avi")
        self.assertEqual(video["ad"], "test.avi")
        diger = self.istek("/api/yukle", yol.read_bytes(), "test.avi")
        self.assertNotEqual(video["kimlik"], diger["kimlik"])
        with urlopen(self.url + "/olaylar", timeout=5) as sse:
            self.assertEqual(sse.readline().strip(), b"event: donanim")
        self.istek("/api/baslat", {"tur": "yuklenen", "kimlik": video["kimlik"]})
        son = time.monotonic() + 8
        while self.motor.durum == "aciliyor" and time.monotonic() < son:
            time.sleep(.01)
        self.istek("/api/kayit", {"acik": True})
        with urlopen(self.url + "/video.mjpg", timeout=5) as akim:
            self.assertEqual(akim.readline().strip(), b"--kare")
        self.assertTrue(self.istek("/kare.jpg").startswith(b"\xff\xd8"))
        while self.motor._is.is_alive() and time.monotonic() < son:
            time.sleep(.05)
        durum = self.istek("/api/durum")
        self.assertEqual(durum["durum"], "bitti", durum["hata"])
        self.assertIsNone(durum["kayit"])
        olaylar = self.motor.olaylar_sonra(0)
        self.assertEqual(sum(o["tur"] == "iha" for o in olaylar), 1)
        self.assertTrue(any(o.get("sure_sn", 0) > 0 for o in olaylar))
        dosyalar = [d["ad"] for d in self.istek("/api/kayitlar")]
        ad = next(a for a in dosyalar if a.endswith((".mp4", ".avi")))
        indir = self.kok / ("indir" + Path(ad).suffix)
        indir.write_bytes(self.istek("/indir/" + ad))
        cap = cv2.VideoCapture(str(indir))
        adet = 0
        while cap.read()[0]:
            adet += 1
        cap.release()
        self.assertGreater(adet, 5)
        tablo = next(a for a in dosyalar if a.endswith("_izler.csv"))
        satir = list(csv.reader(self.istek("/indir/" + tablo).decode().splitlines()))
        self.assertEqual(satir[-1][2:4], ["1", "drone"])
        self.assertEqual(satir[-1][0], "19")
        self.istek("/api/durdur", {})
        self.assertIsNone(self.motor.jpeg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
