#!/usr/bin/env python3
r"""
Fizik tabanli su alti augmentasyonu.

Goruntu olusum modeli:

    I_c(x) = J_c(x) * exp(-beta_c * d(x))  +  B_c * (1 - exp(-beta_c * d(x)))
             \_______ dogrudan isik _______/   \____ geri sacilan perde isigi ____/

    J_c : berrak sudaki gercek renk (elimizdeki kare)
    beta_c : kanal basina soguruma katsayisi (kirmizi en hizli soguruluyor)
    d(x) : kameradan sahneye uzaklik
    B_c : perde isiginin rengi (genelde mavi-yesil)

SubPipe tek bir dalista, tek bir bulaniklikta cekilmis.  Model o kosulu
ezberlemesin diye her karede beta, d ve B rastgele seciliyor; boylece
647 kareden gercekten FARKLI kosullar uretiliyor.  Projenin ablasyon
tablosu da bu modulun acik/kapali halini karsilastiriyor.

Onizleme:
    python3 augment.py <goruntu.jpg> [cikti_klasoru]
"""
import numpy as np
from PIL import Image, ImageFilter


def _rastgele_derinlik(h, w, rng):
    """Bilinmeyen derinlik haritasi yerine makul bir yaklasiklik."""
    taban = rng.uniform(0.3, 1.6)
    egim = rng.uniform(-0.8, 1.6)
    yon = rng.random()
    if yon < 0.45:                                  # yukaridan asagiya artan
        g = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    elif yon < 0.9:                                 # soldan saga artan
        g = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    else:                                           # neredeyse duz
        g = np.zeros((1, 1), dtype=np.float32)
    d = taban + egim * g
    return np.clip(np.broadcast_to(d, (h, w)), 0.05, 4.0).astype(np.float32)


class SualtiAugment:
    """
    g : float32 HxWx3, [0,1]
    m : int64 HxW, sinif indeksi
    """

    def __init__(self, p_fizik=0.85, p_geo=0.8, p_foto=0.5,
                 p_bulanik=0.4, tohum=None):
        self.p_fizik, self.p_geo = p_fizik, p_geo
        self.p_foto, self.p_bulanik = p_foto, p_bulanik
        self.rng = np.random.default_rng(tohum)

    # ----------------------------------------------------------- geometri
    def _geometri(self, g, m):
        r = self.rng
        if r.random() < 0.5:
            g, m = g[:, ::-1], m[:, ::-1]
        if r.random() < 0.3:                        # asagi bakan kamera
            g, m = g[::-1], m[::-1]
        if r.random() < 0.35:                       # 90 derece katlari
            k = int(r.integers(1, 4))
            g, m = np.rot90(g, k), np.rot90(m, k)
        if r.random() < 0.5:                        # rastgele kirpma
            h, w = m.shape
            olcek = r.uniform(0.70, 1.0)
            ch, cw = int(h * olcek), int(w * olcek)
            y0 = int(r.integers(0, h - ch + 1))
            x0 = int(r.integers(0, w - cw + 1))
            g = g[y0:y0 + ch, x0:x0 + cw]
            m = m[y0:y0 + ch, x0:x0 + cw]
            g = np.asarray(Image.fromarray((np.ascontiguousarray(g) * 255)
                                           .astype(np.uint8))
                           .resize((w, h), Image.BILINEAR),
                           dtype=np.float32) / 255.0
            m = np.asarray(Image.fromarray(np.ascontiguousarray(m).astype(np.uint8))
                           .resize((w, h), Image.NEAREST), dtype=np.int64)
        return np.ascontiguousarray(g), np.ascontiguousarray(m)

    # ------------------------------------------------------------- fizik
    def _fizik(self, g):
        r = self.rng
        h, w, _ = g.shape
        d = _rastgele_derinlik(h, w, r)[..., None]

        # kanal basina soguruma; kirmizi daima en hizli
        b_r = r.uniform(0.45, 1.45)
        b_g = r.uniform(0.10, 0.50)
        b_b = r.uniform(0.12, 0.65)
        beta = np.asarray([b_r, b_g, b_b], dtype=np.float32)[None, None, :]

        # perde isigi: mavi-yesil agirlikli, parlakligi degisken
        parlaklik = r.uniform(0.25, 0.80)
        ton = np.asarray([r.uniform(0.05, 0.30),
                          r.uniform(0.45, 0.95),
                          r.uniform(0.40, 1.00)], dtype=np.float32)
        B = (ton / (ton.max() + 1e-6) * parlaklik)[None, None, :]

        gecirgenlik = np.exp(-beta * d)
        return np.clip(g * gecirgenlik + B * (1.0 - gecirgenlik), 0.0, 1.0)

    # --------------------------------------------------------- fotometrik
    def _foto(self, g):
        r = self.rng
        g = g * r.uniform(0.80, 1.20)                       # parlaklik
        ort = g.mean()
        g = (g - ort) * r.uniform(0.80, 1.25) + ort         # kontrast
        if r.random() < 0.35:                               # sensor gurultusu
            g = g + r.normal(0.0, r.uniform(0.004, 0.022), g.shape).astype(np.float32)
        return np.clip(g, 0.0, 1.0)

    def _bulanik(self, g):
        s = float(self.rng.uniform(0.4, 1.8))               # ileri sacilma
        im = Image.fromarray((g * 255).astype(np.uint8))
        im = im.filter(ImageFilter.GaussianBlur(radius=s))
        return np.asarray(im, dtype=np.float32) / 255.0

    # -------------------------------------------------------------- cagri
    def __call__(self, g, m):
        if self.rng.random() < self.p_geo:
            g, m = self._geometri(g, m)
        if self.rng.random() < self.p_fizik:
            g = self._fizik(g)
        if self.rng.random() < self.p_bulanik:
            g = self._bulanik(g)
        if self.rng.random() < self.p_foto:
            g = self._foto(g)
        return np.ascontiguousarray(g, dtype=np.float32), \
               np.ascontiguousarray(m, dtype=np.int64)


if __name__ == "__main__":
    import os, sys
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    kaynak = sys.argv[1]
    cikti = sys.argv[2] if len(sys.argv) > 2 else "augment_onizleme"
    os.makedirs(cikti, exist_ok=True)

    im = Image.open(kaynak).convert("RGB").resize((512, 512), Image.BILINEAR)
    g0 = np.asarray(im, dtype=np.float32) / 255.0
    m0 = np.zeros(g0.shape[:2], dtype=np.int64)

    Image.fromarray((g0 * 255).astype(np.uint8)).save(
        os.path.join(cikti, "00_orijinal.png"))
    a = SualtiAugment(tohum=0)
    for i in range(1, 13):
        g, _ = a(g0.copy(), m0.copy())
        Image.fromarray((g * 255).astype(np.uint8)).save(
            os.path.join(cikti, f"{i:02d}.png"))
    print(f"{cikti}/ altina 12 ornek yazildi, goz gezdir.")
    print("Gercek bulanik su gibi durmuyorsa parametreleri birlikte ayarlariz.")
