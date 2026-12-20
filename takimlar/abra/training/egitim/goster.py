"""Görsel test: doğrulama görüntüleri video gibi akar, model her kareyi canlı tahmin eder.

Modele yalnızca görüntü verilir (etiket kullanılmaz). Etiket yalnızca istenirse karşılaştırma için gösterilir.

Paneller: [orijinal görüntü] [segmentasyon tahmini] [derinlik tahmini  ya da  E ile insan etiketi]

Tuşlar:
  Boşluk  durdur / devam
  Sağ/Sol (dururken) bir kare ileri / geri
  + / -   hızlandır / yavaşlat
  N       sonraki veri kaynağına geç (SANPO → GOOSE → RTK → DNIT)
  E       3. panelde derinlik yerine insan etiketini göster (karşılaştırma)
  Q / Esc çık

Kullanım: python goster.py [--model kosular/tam_v1/en_iyi.pt] [--fps 8] [--liste lists/val.txt]
"""
import argparse
import sys
import time
import tkinter as tk
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from degerlendir import model_yukle  # noqa: E402
from egit import NORM, SINIFLAR  # noqa: E402

RENKLER = np.array([(190, 190, 190), (80, 60, 120), (60, 180, 75), (0, 130, 200), (255, 225, 25),
                    (230, 25, 75), (245, 130, 48), (135, 206, 235)], np.uint8)
GORUNEN_AD = ["yaya zemini", "araç yolu", "doğal zemin", "su/çamur", "kaldırım kenarı/basamak",
              "çukur", "engel", "gökyüzü/diğer"]
KAYNAK_SIRASI = ["sanpo", "goose", "rtk", "dnit"]
PW, PH = 512, 320  # panel boyutu (model girdisiyle aynı)


def renk_tablosu():
    """Yakın = sıcak (sarı/kırmızı), uzak = soğuk (mor/siyah)."""
    noktalar = np.array([(0, 0, 4), (40, 11, 84), (101, 21, 110), (159, 42, 99), (212, 72, 66),
                         (245, 125, 21), (250, 193, 39), (252, 255, 164)], np.float32)
    x = np.linspace(0, len(noktalar) - 1, 256)
    i = np.floor(x).astype(int).clip(0, len(noktalar) - 2)
    f = (x - i)[:, None]
    return (noktalar[i] * (1 - f) + noktalar[i + 1] * f).astype(np.uint8)


DERINLIK_RENK = renk_tablosu()


def yazi_tipi(boyut):
    for yol in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf"):
        if Path(yol).exists():
            return ImageFont.truetype(yol, boyut)
    return ImageFont.load_default()


class Gosterici:
    def __init__(self, arg):
        self.cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ag, self.a, kayit = model_yukle(arg.model, self.cihaz)
        ort, std = NORM[self.a["normalizasyon"]]
        self.ort = torch.tensor(ort, device=self.cihaz).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=self.cihaz).view(1, 3, 1, 1)
        self.kok = Path(self.a["veri_koku"])

        satirlar = [s.split() for s in open(self.kok / arg.liste) if s.strip()]
        sirali = []
        for k in KAYNAK_SIRASI:
            sirali += [s for s in satirlar if Path(s[0]).name.startswith(k + "_")]
        self.kareler = sirali
        self.i = 0
        self.fps = arg.fps
        self.duraklat = False
        self.etiket_goster = False
        self.son_ms = 0.0

        self.yazi = yazi_tipi(15)
        self.yazi_kucuk = yazi_tipi(13)
        self.gosterge = self._gosterge_ciz()
        for _ in range(10):  # ekran kartını ısıt, ilk kare süresi yanıltıcı olmasın
            self._tahmin(Image.new("RGB", (PW, PH)))

        self.kok_pencere = tk.Tk()
        self.kok_pencere.title(f"Engelsiz Rota — model testi (epoch {kayit['epoch']}, {Path(arg.model).name})")
        self.kok_pencere.configure(bg="black")
        self.etiket = tk.Label(self.kok_pencere, bg="black")
        self.etiket.pack()
        self.kok_pencere.bind("<Key>", self._tus)
        self.kok_pencere.protocol("WM_DELETE_WINDOW", self.kok_pencere.destroy)

    def _gosterge_ciz(self):
        g = Image.new("RGB", (PW * 3, 34), (20, 20, 20))
        c = ImageDraw.Draw(g)
        x = 10
        for renk, ad in zip(RENKLER, GORUNEN_AD):
            c.rectangle([x, 9, x + 16, 25], fill=tuple(int(v) for v in renk))
            c.text((x + 22, 8), ad, font=self.yazi_kucuk, fill=(230, 230, 230))
            x += 30 + int(c.textlength(ad, font=self.yazi_kucuk)) + 12
        return g

    @torch.no_grad()
    def _tahmin(self, goruntu):
        x = torch.from_numpy(np.array(goruntu)).to(self.cihaz).permute(2, 0, 1)[None].float() / 255.0
        x = (x - self.ort) / self.std
        if self.cihaz.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        seg, der = self.ag(x)
        sinif = seg.argmax(1)[0]
        if self.cihaz.type == "cuda":
            torch.cuda.synchronize()
        self.son_ms = (time.time() - t0) * 1000
        return sinif.cpu().numpy().astype(np.uint8), der[0, 0].float().cpu().numpy()

    def _kare_hazirla(self):
        g_yol, m_yol = self.kareler[self.i][:2]
        goruntu = Image.open(self.kok / g_yol).convert("RGB").resize((PW, PH), Image.BILINEAR)
        sinif, ters_der = self._tahmin(goruntu)
        rgb = np.asarray(goruntu)

        seg_panel = (rgb * 0.45 + RENKLER[sinif] * 0.55).astype(np.uint8)

        if self.etiket_goster:
            m = np.asarray(Image.open(self.kok / m_yol).resize((PW, PH), Image.NEAREST))
            ucuncu = np.where(m[..., None] == 255, (rgb * 0.35).astype(np.uint8),
                              (rgb * 0.45 + RENKLER[np.minimum(m, 7)] * 0.55).astype(np.uint8))
            ucuncu_baslik = "İnsan etiketi (karşılaştırma; koyu = etiketsiz)"
        else:
            lo, hi = np.percentile(ters_der, 2), np.percentile(ters_der, 98)
            n = ((ters_der - lo) / max(hi - lo, 1e-6)).clip(0, 1)
            ucuncu = DERINLIK_RENK[(n * 255).astype(np.uint8)]
            ucuncu_baslik = "Derinlik tahmini (sarı = yakın, koyu = uzak)"

        tuval = Image.new("RGB", (PW * 3, PH + 34 + 30), (0, 0, 0))
        for k, panel in enumerate((rgb, seg_panel, ucuncu)):
            tuval.paste(Image.fromarray(panel), (k * PW, 30))
        tuval.paste(self.gosterge, (0, PH + 30))
        c = ImageDraw.Draw(tuval)
        kaynak = Path(g_yol).name.split("_")[0].upper()
        for k, baslik in enumerate(("Kamera görüntüsü (modele giden tek şey)", "Model: segmentasyon",
                                    ucuncu_baslik)):
            c.text((k * PW + 8, 6), baslik, font=self.yazi, fill=(255, 255, 255))
        durum = (f"{kaynak}  kare {self.i + 1}/{len(self.kareler)}  |  model {self.son_ms:.1f} ms  |  "
                 f"{self.fps} kare/sn{'  |  DURAKLATILDI' if self.duraklat else ''}")
        c.text((PW + 8, PH + 6), durum, font=self.yazi_kucuk, fill=(255, 255, 0))
        return tuval

    def _goster(self):
        self.foto = ImageTk.PhotoImage(self._kare_hazirla())
        self.etiket.configure(image=self.foto)

    def _dongu(self):
        if not self.duraklat:
            self._goster()
            self.i = (self.i + 1) % len(self.kareler)
        self.kok_pencere.after(int(1000 / self.fps), self._dongu)

    def _tus(self, olay):
        t = olay.keysym.lower()
        if t in ("q", "escape"):
            self.kok_pencere.destroy()
            return
        if t == "space":
            self.duraklat = not self.duraklat
            if self.duraklat:
                self.i = (self.i - 1) % len(self.kareler)
        elif t in ("plus", "kp_add", "equal"):
            self.fps = min(30, self.fps + 2)
        elif t in ("minus", "kp_subtract"):
            self.fps = max(1, self.fps - 2)
        elif t == "n":
            simdiki = Path(self.kareler[self.i][0]).name.split("_")[0]
            j = self.i
            while Path(self.kareler[j][0]).name.split("_")[0] == simdiki:
                j = (j + 1) % len(self.kareler)
                if j == self.i:
                    break
            self.i = j
        elif t == "e":
            self.etiket_goster = not self.etiket_goster
        elif t == "right" and self.duraklat:
            self.i = (self.i + 1) % len(self.kareler)
        elif t == "left" and self.duraklat:
            self.i = (self.i - 1) % len(self.kareler)
        if self.duraklat:
            self._goster()

    def calistir(self):
        self._dongu()
        self.kok_pencere.mainloop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path(__file__).resolve().parent / "kosular/tam_v1/en_iyi.pt"))
    ap.add_argument("--liste", default="lists/val.txt")
    ap.add_argument("--fps", type=int, default=8)
    Gosterici(ap.parse_args()).calistir()


if __name__ == "__main__":
    main()
