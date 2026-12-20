"""Video testi: bir video dosyası ekranda akar, model her kareyi canlı tahmin eder.

Paneller: [video karesi] [segmentasyon tahmini] [derinlik tahmini]
Video ffmpeg ile okunur, her kare model girdisi boyutuna (512x320) getirilir (kartta da böyle olacak).

Tuşlar:
  Boşluk  durdur / devam
  Sağ/Sol (dururken) bir kare ileri / geri (son 300 kare içinde)
  J / L   10 saniye geri / ileri sar
  + / -   hızlandır / yavaşlat
  Q / Esc çık

Kullanım: python video_goster.py <video.mp4> [--model kosular/tam_v1/en_iyi.pt] [--fps 20] [--bas 0]
"""
import argparse
import collections
import json
import subprocess
import sys
import time
import tkinter as tk
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from goster import DERINLIK_RENK, PH, PW, RENKLER, Gosterici, yazi_tipi  # noqa: E402

KARE_BAYT = PW * PH * 3


def video_bilgisi(yol):
    c = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=r_frame_rate,duration:format=duration", "-of", "json", str(yol)],
                       capture_output=True, text=True, check=True)
    j = json.loads(c.stdout)
    s = j["streams"][0]
    pay, payda = s["r_frame_rate"].split("/")
    # MKV gibi kaplarda süre akışta değil dosya başlığında (format) durur
    sure = float(s.get("duration") or j.get("format", {}).get("duration") or 0)
    return float(pay) / float(payda), sure


class VideoGosterici(Gosterici):
    def __init__(self, arg):
        # Model, renkler, gösterge ve ısınma Gosterici'den; veri listesi yerine video okunur.
        self.video = Path(arg.video)
        self.video_fps, self.sure = video_bilgisi(self.video)
        arg.liste = "lists/val.txt"
        if arg.fps is None:
            arg.fps = round(self.video_fps)
        super().__init__(arg)
        self.kok_pencere.title(f"Engelsiz Rota — video testi: {self.video.name}")
        self.yazi = yazi_tipi(15)
        self.gecmis = collections.deque(maxlen=300)  # (zaman, rgb) geri adım için
        self.geri = 0  # dururken geçmişte kaç kare geride
        self.zaman = arg.bas
        self.ffmpeg = None
        self._ffmpeg_ac(arg.bas)

    def _ffmpeg_ac(self, saniye):
        if self.ffmpeg:
            self.ffmpeg.kill()
        saniye = max(0.0, min(saniye, max(0.0, self.sure - 1)))
        self.ffmpeg = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-ss", f"{saniye:.2f}", "-i", str(self.video),
             "-vf", f"scale={PW}:{PH}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE, bufsize=KARE_BAYT * 4)
        self.zaman = saniye
        self.gecmis.clear()
        self.geri = 0

    def _sonraki_kare(self):
        veri = self.ffmpeg.stdout.read(KARE_BAYT)
        if len(veri) < KARE_BAYT:  # video bitti, baştan başla
            self._ffmpeg_ac(0)
            veri = self.ffmpeg.stdout.read(KARE_BAYT)
        rgb = np.frombuffer(veri, np.uint8).reshape(PH, PW, 3)
        self.gecmis.append((self.zaman, rgb))
        self.zaman += 1.0 / self.video_fps
        return self.gecmis[-1]

    def _kare_hazirla(self, zaman, rgb):
        sinif, ters_der = self._tahmin(Image.fromarray(rgb))
        seg_panel = (rgb * 0.45 + RENKLER[sinif] * 0.55).astype(np.uint8)
        lo, hi = np.percentile(ters_der, 2), np.percentile(ters_der, 98)
        n = ((ters_der - lo) / max(hi - lo, 1e-6)).clip(0, 1)
        der_panel = DERINLIK_RENK[(n * 255).astype(np.uint8)]

        tuval = Image.new("RGB", (PW * 3, PH + 34 + 30), (0, 0, 0))
        for k, panel in enumerate((rgb, seg_panel, der_panel)):
            tuval.paste(Image.fromarray(panel), (k * PW, 30))
        tuval.paste(self.gosterge, (0, PH + 30))
        c = ImageDraw.Draw(tuval)
        for k, baslik in enumerate(("Video karesi (modele giden tek şey)", "Model: segmentasyon",
                                    "Derinlik tahmini (sarı = yakın, koyu = uzak)")):
            c.text((k * PW + 8, 6), baslik, font=self.yazi, fill=(255, 255, 255))
        dk, sn = divmod(int(zaman), 60)
        tdk, tsn = divmod(int(self.sure), 60)
        durum = (f"{dk:02d}:{sn:02d} / {tdk:02d}:{tsn:02d}  |  model {self.son_ms:.1f} ms  |  "
                 f"{self.fps} kare/sn{'  |  DURAKLATILDI' if self.duraklat else ''}")
        c.text((PW + 8, PH + 6), durum, font=self.yazi_kucuk, fill=(255, 255, 0))
        return tuval

    def _goster_kare(self, zaman, rgb):
        self.foto = ImageTk.PhotoImage(self._kare_hazirla(zaman, rgb))
        self.etiket.configure(image=self.foto)

    def _dongu(self):
        t0 = time.time()
        if not self.duraklat:
            self._goster_kare(*self._sonraki_kare())
        gecen = (time.time() - t0) * 1000  # işlem süresini bekleme süresinden düş, hız videoya uysun
        self.kok_pencere.after(max(1, int(1000 / self.fps - gecen)), self._dongu)

    def _tus(self, olay):
        t = olay.keysym.lower()
        if t in ("q", "escape"):
            self.ffmpeg.kill()
            self.kok_pencere.destroy()
            return
        if t == "space":
            self.duraklat = not self.duraklat
            self.geri = 0
            if not self.duraklat:
                return
        elif t in ("plus", "kp_add", "equal"):
            self.fps = min(60, self.fps + 5)
        elif t in ("minus", "kp_subtract"):
            self.fps = max(1, self.fps - 5)
        elif t in ("j", "l"):
            self._ffmpeg_ac(self.zaman + (10 if t == "l" else -10))
            if self.duraklat:
                self._sonraki_kare()
        elif t == "right" and self.duraklat:
            if self.geri > 0:
                self.geri -= 1
            else:
                self._sonraki_kare()
        elif t == "left" and self.duraklat:
            self.geri = min(self.geri + 1, len(self.gecmis) - 1)
        if self.duraklat and self.gecmis:
            self._goster_kare(*self.gecmis[-1 - self.geri])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--model", default=str(Path(__file__).resolve().parent / "kosular/tam_v1/en_iyi.pt"))
    ap.add_argument("--fps", type=int, default=None, help="gösterim hızı (varsayılan: videonun kendi hızı)")
    ap.add_argument("--bas", type=float, default=0.0, help="başlangıç saniyesi")
    VideoGosterici(ap.parse_args()).calistir()


if __name__ == "__main__":
    main()
