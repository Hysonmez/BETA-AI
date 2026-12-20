"""veri/ham -> veri/hazir: 4K görüntüleri küçültür, maskeleri sınıf numarasına çevirir.

egitim    : train bölümü
dogrulama : val bölümünün bir kısmı (en iyi modeli seçmek için)
test      : val bölümünün kalan uçuşları (eğitimde HİÇ kullanılmaz, jüriye bu gider)
Ayrım uçuş (sekans) bazındadır; aynı uçuşun kareleri iki tarafa dağılmaz.
"""
import argparse, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from ortak import BOS, RENK_SINIF, oku, yaz

EN, BOY = 1280, 720
TEST_SEKANS_SAYISI = 3


def maske_cevir(m):
    if m.ndim == 3 and np.array_equal(m[..., 0], m[..., 1]) and np.array_equal(m[..., 1], m[..., 2]) and m.any():
        m = m[..., 0]
    if m.ndim == 2:
        sys.exit("Maskeler renkli değil, sınıf numaralı. Numara sırasını bilmeden devam etmek yanlış "
                 f"eğitime yol açar. Bu mesajı gönderin. Maskedeki değerler: {np.unique(m).tolist()}")
    rgb = m[..., 2].astype(np.int32) << 16 | m[..., 1].astype(np.int32) << 8 | m[..., 0]
    c = np.full(rgb.shape, BOS, np.uint8)
    for (r, g, b), s in RENK_SINIF.items():
        c[rgb == (r << 16 | g << 8 | b)] = s
    return c


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--ham", default="veri/ham")
    a.add_argument("--hazir", default="veri/hazir")
    a = a.parse_args()
    ham, hazir = Path(a.ham), Path(a.hazir)
    # HuggingFace kopyasında masks/ sınıf numaralı (farklı sıra), renkli maskeler color_masks/ içinde
    maske_kok = ham / "color_masks" if (ham / "color_masks").is_dir() else ham / "masks"

    def ciftler(bolum):
        c = []
        for g in sorted((ham / "images" / bolum).glob("*.png")):
            m = maske_kok / bolum / g.name
            if m.exists():
                c.append((g, m))
        return c

    egitim, val = ciftler("train"), ciftler("val")
    if not egitim or not val:
        sys.exit(f"{ham} içinde images/train, {maske_kok.name}/train, images/val, {maske_kok.name}/val bulunamadı.")
    sek = lambda p: p.name.split("_")[0]
    sekanslar = sorted({sek(g) for g, _ in val})
    test_sek = set(sekanslar[-TEST_SEKANS_SAYISI:])
    ortak = {sek(g) for g, _ in egitim} & set(sekanslar)
    if ortak or len(sekanslar) <= TEST_SEKANS_SAYISI:
        sys.exit(f"Sekans ayrımı bozuk. Ortak: {ortak}, val sekansları: {sekanslar}")
    isler = [("egitim", g, m) for g, m in egitim]
    isler += [("test" if sek(g) in test_sek else "dogrulama", g, m) for g, m in val]

    def isle(i):
        bolum, g, m = i
        ham_maske = oku(m, cv2.IMREAD_UNCHANGED)
        mask = maske_cevir(ham_maske[..., :3] if ham_maske.ndim == 3 else ham_maske)
        mask = cv2.resize(mask, (EN, BOY), interpolation=cv2.INTER_NEAREST)
        yaz(hazir / bolum / "goruntuler" / f"{g.stem}.png", cv2.resize(oku(g), (EN, BOY), interpolation=cv2.INTER_AREA))
        yaz(hazir / bolum / "maskeler" / f"{g.stem}.png", mask)
        return (mask == BOS).mean()

    with ThreadPoolExecutor(4) as h:
        bos = []
        for n, b in enumerate(h.map(isle, isler), 1):
            bos.append(b)
            if n % 20 == 0 or n == len(isler):
                print(f"{n}/{len(isler)}", flush=True)
    if np.mean(bos) > 0.02:
        sys.exit(f"DİKKAT: piksellerin %{100*np.mean(bos):.1f}'i tanınmadı, renk tablosu uymuyor. Eğitime geçmeyin.")
    for b in ("egitim", "dogrulama", "test"):
        print(b, len(list((hazir / b / "goruntuler").glob("*.png"))), "görüntü")
    print("Test uçuşları:", sorted(test_sek))


if __name__ == "__main__":
    main()
