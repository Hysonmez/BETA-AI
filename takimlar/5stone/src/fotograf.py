"""Hazır fotoğrafları sırayla işler: önce fotoğraf, sonra güvenli iniş maskesi ve iniş noktası.
  python src/fotograf.py --klasor test-seti/goruntuler --kisitla --kaydet gosterim.mp4 --sonuclar sonuclar
Her fotoğraf bağımsız değerlendirilir. Tuşlar: boşluk = duraklat/sürdür, n = sonraki, q = çıkış."""
import argparse, csv, time
from pathlib import Path
import cv2
import numpy as np
from canli import BOY, EN, Kayit, yazi
from cikarim import Model
from inis import InisSecici, ciz
from ortak import GUVENLI, oku, on_isle, yaz

PENCERE = "5STONE - Guvenli Inis (bosluk: duraklat, n: sonraki, q: cikis)"
UZANTILAR = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def sigdir(g):
    """Oranı bozmadan 1280x720'ye sığdırır, kalan yer siyah olur.
    Dönüş: (görüntü, fotoğrafın içi mi maskesi)."""
    o = min(EN / g.shape[1], BOY / g.shape[0])
    w, h = round(g.shape[1] * o), round(g.shape[0] * o)
    s = np.zeros((BOY, EN, 3), np.uint8)
    x, y = (EN - w) // 2, (BOY - h) // 2
    s[y:y+h, x:x+w] = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA if o < 1 else cv2.INTER_LINEAR)
    ic = np.zeros((BOY, EN), np.uint8)
    ic[y:y+h, x:x+w] = 1
    return s, ic


def panel(s, baslik, renk, satirlar):
    s[:145, :660] = s[:145, :660] // 4
    yazi(s, baslik, 20, 40, 1, renk)
    for i, m in enumerate(satirlar):
        yazi(s, m, 20, 75 + 27 * i)
    return s


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--klasor", required=True)
    a.add_argument("--sure", type=float, default=85, help="gösterimin toplam süresi (sn), fotoğraflara bölünür")
    a.add_argument("--sn", type=float, default=0, help="fotoğraf başına saniye; verilirse --sure yerine geçer")
    a.add_argument("--kaydet", help="gösterimi mp4 olarak yaz")
    a.add_argument("--sonuclar", help="sonuç resimleri ve sonuclar.csv için klasör")
    a.add_argument("--ekransiz", action="store_true", help="pencere açma")
    a.add_argument("--kisitla", action="store_true", help="bilgisayarda: 4 çekirdek, 4 GB bellek")
    a = a.parse_args()
    dosyalar = sorted(p for p in Path(a.klasor).iterdir() if p.suffix.lower() in UZANTILAR)
    if not dosyalar:
        raise SystemExit(f"{a.klasor} içinde fotoğraf yok ({', '.join(UZANTILAR)})")
    if a.kisitla:
        from kisitla import kisitla
        print("Kısıt açık: çekirdekler", kisitla(), "- bellek 4 GB - ekran kartı yok")
    cv2.setNumThreads(4)
    sn = a.sn or min(8.0, max(1.5, a.sure / len(dosyalar)))
    print(f"{len(dosyalar)} fotoğraf, her biri {sn:.1f} sn, toplam {sn * len(dosyalar):.0f} sn")
    model = Model()
    yer = "TIDL HIZLANDIRICI" if model.hizlandirici else (
        "PC (KART DEGIL): CPU, 4 cekirdek, 4 GB" if a.kisitla else "CPU (hizlandirici yok)")
    for _ in range(3):
        model(np.zeros((BOY, EN, 3), np.uint8))  # ısınma
    kayit = Kayit(a.kaydet) if a.kaydet else None
    if not a.ekransiz:
        cv2.namedWindow(PENCERE, cv2.WINDOW_NORMAL); cv2.resizeWindow(PENCERE, EN, BOY)

    duraklat = False

    def goster(s, bitis):
        """bitis anına kadar ekranda tutar. Dönüş: (yapılacak, duraklamayla kaymış bitiş)."""
        nonlocal duraklat
        if kayit:
            kayit.ver(s)
        while True:
            simdi = time.perf_counter()
            if simdi >= bitis and not duraklat:
                return "", bitis
            if a.ekransiz:
                time.sleep(max(0.0, bitis - simdi)); continue
            cv2.imshow(PENCERE, s)
            t = cv2.waitKey(15) & 0xFF
            if duraklat:
                bitis += time.perf_counter() - simdi
            if t == ord(" "):
                duraklat = not duraklat
            elif t == ord("n"):
                duraklat = False
                return "sonraki", time.perf_counter()
            elif t == ord("q") or cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
                return "cik", bitis

    tablo, bas = [], time.perf_counter()
    an = bas
    try:
        for i, d in enumerate(dosyalar, 1):
            try:
                kare, ic = sigdir(oku(d))
            except RuntimeError as e:
                print("ATLANDI:", e); continue
            ad = d.stem.encode("ascii", "replace").decode()[:40]  # ekran yazısı yalnızca ASCII çizebilir
            kimlik = f"Fotograf {i} / {len(dosyalar)}: {ad}"
            if kayit or not a.ekransiz:
                on = panel(kare.copy(), "FOTOGRAF", (255, 255, 255), [yer, kimlik])
                if kayit:
                    kayit.ver(on)
                if not a.ekransiz:
                    cv2.imshow(PENCERE, on); cv2.waitKey(1)
            t = time.perf_counter()
            x = on_isle(kare)
            t1 = time.perf_counter()
            maske = model.calistir(x)
            t2 = time.perf_counter()
            maske[cv2.resize(ic, maske.shape[::-1], interpolation=cv2.INTER_NEAREST) == 0] = 0  # dolgu güvenli olamaz
            adaylar = InisSecici().adaylar(maske)
            nokta = adaylar[0] if adaylar else None
            toplam_ms, model_ms = (time.perf_counter() - t) * 1e3, (t2 - t1) * 1e3
            alan = 100 * np.isin(maske, GUVENLI).mean()

            s = ciz(kare, maske, adaylar)
            s[BOY - 45:] = s[BOY - 45:] // 4
            panel(s, "GUVENLI INIS NOKTASI" if nokta else "INIS NOKTASI YOK", (0, 255, 0) if nokta else (90, 90, 255),
                  [yer, kimlik, f"Guvenli alan: %{alan:.0f}  |  model {model_ms:.0f} ms  |  toplam {toplam_ms:.0f} ms"])
            yazi(s, "YESIL: guvenli (alcak bitki)", 20, BOY - 20, renk=(0, 255, 0))
            yazi(s, "SARI: yol", 330, BOY - 20, renk=(0, 220, 255))
            yazi(s, "KIRMIZI: bina, agac, arac, insan, diger", 450, BOY - 20, renk=(90, 90, 255))
            # Nokta 1280x720 ekran pikseli olarak yazılır
            ol = EN / maske.shape[1], BOY / maske.shape[0]
            tablo.append([d.name, "evet" if nokta else "hayir", int(nokta[0] * ol[0]) if nokta else "",
                          int(nokta[1] * ol[1]) if nokta else "", f"{alan:.1f}", f"{model_ms:.1f}", f"{toplam_ms:.1f}"])
            print(f"{i:3d}/{len(dosyalar)} {d.name}: {'iniş noktası var' if nokta else 'yeterince geniş güvenli yer yok'}, "
                  f"güvenli alan %{alan:.0f}, {toplam_ms:.0f} ms", flush=True)
            if a.sonuclar:
                yaz(Path(a.sonuclar) / f"{i:03d}_{d.stem}.jpg", s)

            ne, _an = (goster(on, an + sn * 0.35) if kayit or not a.ekransiz else ("", an + sn * 0.35))
            if not ne:
                ne, an = goster(s, _an + sn * 0.65)
            elif ne == "sonraki":  # fotoğraf aşamasında n: doğrudan sonucu göster
                ne, an = goster(s, _an + sn * 0.65)
            if ne == "cik":
                break
    finally:
        if kayit:
            kayit.kapat()
        if not a.ekransiz:
            cv2.destroyAllWindows()
    if a.sonuclar and tablo:
        Path(a.sonuclar).mkdir(parents=True, exist_ok=True)
        with open(Path(a.sonuclar) / "sonuclar.csv", "w", newline="", encoding="utf-8-sig") as f:
            y = csv.writer(f, delimiter=";")
            y.writerow(["dosya", "inis_noktasi", "x", "y", "guvenli_alan_yuzde", "model_ms", "toplam_ms"]); y.writerows(tablo)
    if tablo:
        ms = [float(r[-1]) for r in tablo]
        print(f"Bitti: {len(tablo)} fotoğraf, {sum(r[1] == 'evet' for r in tablo)} tanesinde iniş noktası, "
              f"{time.perf_counter() - bas:.1f} sn, gecikme ort {np.mean(ms):.0f} ms, p95 {np.percentile(ms, 95):.0f} ms")


if __name__ == "__main__":
    main()
