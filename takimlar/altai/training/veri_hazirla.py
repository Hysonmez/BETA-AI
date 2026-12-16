#!/usr/bin/env python3
"""
Çatlak Radarı - veri hazırlama betiği

Özgenel (2019) Concrete Crack Segmentation Dataset'teki (458 fotoğraf + maske) fotoğrafları
FOTOĞRAF BAZINDA eğitim / doğrulama / test olarak böler ve maskelerden etiketli kesitler üretir.
Böylece aynı duvarın parçaları hem eğitime hem teste düşmez (veri sızıntısı olmaz).

Çıktı:
    <cikti>/
    ├── bolme.json            hangi fotoğraf hangi bölmede (tekrar üretilebilirlik için saklayın)
    ├── ozet.json             sayılar, ayarlar, çatlak genişliği analizi
    ├── siniflar.txt          0: arkaplan, 1: catlak
    ├── egitim/               kesitler (örtüşmeli), negatifler seyreltilmiş
    │   ├── goruntuler/*.jpg
    │   ├── maskeler/*.png    tek kanal, 0 = arkaplan, 1 = catlak
    │   └── etiketler.csv     kesit bazında çatlak oranı ve var/yok etiketi (sınıflandırma için)
    ├── dogrulama/            kesitler (örtüşmesiz), seyreltme yok
    └── test_odtu/            TAM fotoğraflar küçültülmüş halde; yarışmanın segmentasyon
                              test seti biçiminde (goruntuler/, maskeler/, siniflar.txt)

Nerede çalışır: kendi bilgisayarınızda (WSL/Linux/Windows). Kartta çalıştırmanız gerekmez.
Gerekenler: python3, numpy, opencv-python(-headless)

Örnek:
    python3 veri_hazirla.py --kaynak ~/veri/concrete_crack_segmentation --cikti ~/veri/catlak_hazir
    python3 veri_hazirla.py --goruntuler ~/veri/x/rgb --maskeler ~/veri/x/BW --cikti ~/veri/catlak_hazir
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

GORUNTU_UZANTILARI = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MASKE_KLASOR_IPUCLARI = ("bw", "mask", "maske", "gt", "label", "etiket", "annot", "alpha")
GORUNTU_KLASOR_IPUCLARI = ("rgb", "image", "img", "goruntu", "foto", "photo")


# ----------------------------------------------------------------------------- yardımcılar
def hata(mesaj: str) -> None:
    print(f"HATA: {mesaj}", file=sys.stderr)
    sys.exit(1)


def guvenli_ad(ad: str) -> str:
    """Yarışmanın dosya adı kuralı: yalnızca küçük harf, rakam, tire, alt çizgi."""
    ad = ad.lower()
    ad = re.sub(r"[^a-z0-9_-]+", "_", ad).strip("_")
    return ad or "foto"


def goruntu_dosyalari(dizin: Path) -> list[Path]:
    return sorted(p for p in dizin.rglob("*") if p.is_file() and p.suffix.lower() in GORUNTU_UZANTILARI)


def klasorleri_bul(kaynak: Path) -> tuple[Path, Path]:
    """Kaynak klasörde görüntü ve maske klasörlerini adlarından tahmin eder."""
    klasorler: dict[Path, int] = {}
    for p in goruntu_dosyalari(kaynak):
        klasorler[p.parent] = klasorler.get(p.parent, 0) + 1
    if not klasorler:
        hata(f"{kaynak} altında görüntü dosyası bulunamadı.")

    def bul(ipuclari):
        adaylar = [k for k in klasorler if any(i in k.name.lower() for i in ipuclari)]
        return max(adaylar, key=lambda k: klasorler[k]) if adaylar else None

    maske = bul(MASKE_KLASOR_IPUCLARI)
    goruntu = bul(GORUNTU_KLASOR_IPUCLARI)
    if goruntu is None and maske is not None:
        digerleri = [k for k in klasorler if k != maske]
        goruntu = max(digerleri, key=lambda k: klasorler[k]) if digerleri else None
    if goruntu is None or maske is None or goruntu == maske:
        liste = "\n".join(f"  {k}  ({n} dosya)" for k, n in sorted(klasorler.items()))
        hata("Görüntü ve maske klasörleri otomatik bulunamadı. Bulunan klasörler:\n"
             f"{liste}\n--goruntuler ve --maskeler ile elle verin.")
    return goruntu, maske


def eslestir(goruntu_dizini: Path, maske_dizini: Path) -> list[tuple[str, Path, Path]]:
    goruntuler = {p.stem.lower(): p for p in goruntu_dosyalari(goruntu_dizini)}
    maskeler = {p.stem.lower(): p for p in goruntu_dosyalari(maske_dizini)}
    ortak = sorted(set(goruntuler) & set(maskeler))
    eksik_maske = sorted(set(goruntuler) - set(maskeler))
    eksik_goruntu = sorted(set(maskeler) - set(goruntuler))
    if eksik_maske:
        print(f"UYARI: {len(eksik_maske)} görüntünün maskesi yok (ör. {eksik_maske[:3]}); atlanıyor.")
    if eksik_goruntu:
        print(f"UYARI: {len(eksik_goruntu)} maskenin görüntüsü yok (ör. {eksik_goruntu[:3]}); atlanıyor.")
    if not ortak:
        hata("Hiçbir görüntü-maske çifti eşleşmedi. Dosya adlarının (uzantı hariç) aynı olduğunu kontrol edin.")
    return [(stem, goruntuler[stem], maskeler[stem]) for stem in ortak]


def maske_oku(yol: Path, ters: bool) -> np.ndarray:
    """Maskeyi 0/1 uint8 olarak okur. Alfa kanallı PNG, gri ya da renkli JPG desteklenir."""
    m = cv2.imread(str(yol), cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
    if m is None:
        raise ValueError(f"maske okunamadı: {yol}")
    if m.dtype != np.uint8:
        m = cv2.normalize(m, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if m.ndim == 3:
        if m.shape[2] == 4 and m[:, :, 3].min() != m[:, :, 3].max():
            m = m[:, :, 3]                      # alfa haritası
        else:
            m = cv2.cvtColor(m[:, :, :3], cv2.COLOR_BGR2GRAY)
    ikili = (m > 127).astype(np.uint8)          # JPG sıkıştırma gürültüsüne karşı eşik
    return 1 - ikili if ters else ikili


def goruntu_oku(yol: Path, maske_sekli: tuple[int, int]) -> tuple[np.ndarray, str]:
    """Görüntüyü maskeyle aynı yönde okur (EXIF döndürmesi maskeyle uyumsuzluk yaratabilir)."""
    ham = cv2.imread(str(yol), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if ham is None:
        raise ValueError(f"görüntü okunamadı: {yol}")
    if ham.shape[:2] == maske_sekli:
        return ham, "ok"
    exifli = cv2.imread(str(yol), cv2.IMREAD_COLOR)
    if exifli is not None and exifli.shape[:2] == maske_sekli:
        return exifli, "exif"
    return cv2.resize(ham, (maske_sekli[1], maske_sekli[0]), interpolation=cv2.INTER_AREA), "boyut_farki"


def olcekle(img: np.ndarray, maske: np.ndarray, olcek: float, maske_esik: float):
    """Görüntüyü INTER_AREA ile küçültür. Maske için piksel kaplama oranına eşik uygular,
    böylece küçültmede ince çatlaklar tamamen kaybolmaz."""
    if abs(olcek - 1.0) < 1e-6:
        return img, maske
    h, w = maske.shape
    yeni = (max(1, round(w * olcek)), max(1, round(h * olcek)))
    img_o = cv2.resize(img, yeni, interpolation=cv2.INTER_AREA)
    kaplama = cv2.resize(maske.astype(np.float32), yeni, interpolation=cv2.INTER_AREA)
    return img_o, (kaplama >= maske_esik).astype(np.uint8)


def konumlar(uzunluk: int, kesit: int, adim: int) -> list[int]:
    if uzunluk < kesit:
        return []
    k = list(range(0, uzunluk - kesit + 1, adim))
    if k[-1] != uzunluk - kesit:
        k.append(uzunluk - kesit)              # kenarlar da kapsansın
    return k


def iskelet(maske: np.ndarray) -> np.ndarray:
    """Yalnızca OpenCV ile morfolojik iskelet (Lantuéjoul). Genişlik analizi için."""
    img = maske.copy() * 255
    sk = np.zeros_like(img)
    el = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while cv2.countNonZero(img):
        asinmis = cv2.erode(img, el)
        acik = cv2.dilate(asinmis, el)
        sk = cv2.bitwise_or(sk, cv2.subtract(img, acik))
        img = asinmis
    return sk > 0


def catlak_genisligi_px(maske: np.ndarray) -> float | None:
    """Ortalama çatlak genişliği ≈ çatlak alanı / iskelet uzunluğu (piksel)."""
    alan = int(maske.sum())
    if alan < 50:
        return None
    uzunluk = int(iskelet(maske).sum())
    return alan / uzunluk if uzunluk else None


# ----------------------------------------------------------------------------- işçi
def fotograf_isle(gorev: dict) -> dict:
    stem, g_yol, m_yol = gorev["stem"], Path(gorev["goruntu"]), Path(gorev["maske"])
    bolme, a = gorev["bolme"], gorev["ayarlar"]
    rng = random.Random(f"{a['tohum']}-{stem}")
    ad = guvenli_ad(stem)
    sonuc = {"stem": stem, "bolme": bolme, "pozitif": 0, "negatif": 0, "atlanan_negatif": 0,
             "okuma": "ok", "catlak_orani": 0.0, "satirlar": [], "uyarilar": []}

    maske = maske_oku(m_yol, a["maske_ters"])
    img, durum = goruntu_oku(g_yol, maske.shape)
    sonuc["okuma"] = durum
    sonuc["catlak_orani"] = float(maske.mean())
    hedef = Path(a["cikti"]) / bolme

    if bolme == "test_odtu":
        # Tam fotoğraf, kameraya yakın bir genişliğe küçültülmüş (yarışma test seti biçimi)
        olcek = a["test_genislik"] / maske.shape[1]
        img_o, m_o = olcekle(img, maske, olcek, a["maske_esik"])
        cv2.imwrite(str(hedef / "goruntuler" / f"{ad}.jpg"), img_o, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(hedef / "maskeler" / f"{ad}.png"), m_o)
        sonuc["pozitif"] = int(m_o.any())
        return sonuc

    k, esik = a["kesit"], a["siniflandirma_esik"]
    adim = k // 2 if bolme == "egitim" else k
    for olcek in a["olcekler"]:
        img_o, m_o = olcekle(img, maske, olcek, a["maske_esik"])
        h, w = m_o.shape
        ys, xs = konumlar(h, k, adim), konumlar(w, k, adim)
        if not ys or not xs:
            sonuc["uyarilar"].append(f"{stem}: ölçek {olcek} için görüntü ({w}x{h}) kesitten küçük, atlandı")
            continue
        pozitifler, negatifler = [], []
        for y in ys:
            for x in xs:
                oran = float(m_o[y:y + k, x:x + k].mean())
                (pozitifler if oran >= esik else negatifler).append((y, x, oran))
        if bolme == "egitim" and a["negatif_carpani"] >= 0:
            sinir = max(a["min_negatif"], int(round(len(pozitifler) * a["negatif_carpani"])))
            if len(negatifler) > sinir:
                sonuc["atlanan_negatif"] += len(negatifler) - sinir
                negatifler = rng.sample(negatifler, sinir)
        for (y, x, oran), etiket in [(p, 1) for p in pozitifler] + [(n, 0) for n in negatifler]:
            dosya = f"{ad}_s{round(olcek * 100):03d}_y{y:04d}_x{x:04d}"
            cv2.imwrite(str(hedef / "goruntuler" / f"{dosya}.jpg"), img_o[y:y + k, x:x + k],
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(hedef / "maskeler" / f"{dosya}.png"), m_o[y:y + k, x:x + k])
            sonuc["satirlar"].append([dosya, ad, olcek, round(oran, 5), etiket])
            sonuc["pozitif" if etiket else "negatif"] += 1
    return sonuc


def genislik_isle(gorev: dict) -> float | None:
    maske = maske_oku(Path(gorev["maske"]), gorev["maske_ters"])
    return catlak_genisligi_px(maske)


# ----------------------------------------------------------------------------- ana akış
def bolme_yap(stemler: list[str], a: argparse.Namespace) -> dict[str, list[str]]:
    if a.bolme_dosyasi:
        onceki = json.loads(Path(a.bolme_dosyasi).read_text(encoding="utf-8"))
        bilinmeyen = set(stemler) - {s for v in onceki.values() for s in v}
        if bilinmeyen:
            hata(f"--bolme-dosyasi'nda olmayan {len(bilinmeyen)} fotoğraf var (ör. {sorted(bilinmeyen)[:3]})")
        return {b: [s for s in onceki.get(b, []) if s in set(stemler)] for b in ("test_odtu", "dogrulama", "egitim")}
    karisik = sorted(stemler)
    random.Random(a.tohum).shuffle(karisik)
    n = len(karisik)
    n_test = max(1, round(n * a.test_orani))
    n_dog = max(1, round(n * a.dogrulama_orani))
    return {"test_odtu": sorted(karisik[:n_test]),
            "dogrulama": sorted(karisik[n_test:n_test + n_dog]),
            "egitim": sorted(karisik[n_test + n_dog:])}


def main() -> None:
    p = argparse.ArgumentParser(description="Çatlak segmentasyon verisini fotoğraf bazında böler ve kesitler.")
    p.add_argument("--kaynak", type=Path, help="Veri setinin açıldığı klasör (görüntü/maske klasörleri otomatik bulunur)")
    p.add_argument("--goruntuler", type=Path, help="Görüntü klasörü (otomatik bulma yerine)")
    p.add_argument("--maskeler", type=Path, help="Maske klasörü (otomatik bulma yerine)")
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--kesit", type=int, default=256, help="Kesit kenarı, piksel (varsayılan 256)")
    p.add_argument("--olcekler", type=float, nargs="+", default=[0.25, 0.35, 0.5, 0.7],
                   help="Orijinal fotoğrafa göre küçültme oranları. Kameranızdaki çatlak genişliğine göre seçin "
                        "(ozet.json'daki genişlik analizine bakın).")
    p.add_argument("--maske-esik", type=float, default=0.25,
                   help="Küçültülmüş maskede bir pikselin 'çatlak' sayılması için gereken kaplama oranı")
    p.add_argument("--siniflandirma-esik", type=float, default=0.003,
                   help="Kesitteki çatlak piksel oranı bunun üstündeyse etiket=1 (var)")
    p.add_argument("--negatif-carpani", type=float, default=1.0,
                   help="Eğitimde her fotoğraf/ölçek için en fazla (pozitif sayısı x bu) negatif kesit tutulur; "
                        "-1 = seyreltme yok")
    p.add_argument("--min-negatif", type=int, default=4, help="Fotoğraf/ölçek başına en az negatif kesit")
    p.add_argument("--test-orani", type=float, default=0.10)
    p.add_argument("--dogrulama-orani", type=float, default=0.10)
    p.add_argument("--test-genislik", type=int, default=1280,
                   help="test_odtu fotoğraflarının küçültüleceği genişlik (kameranızın genişliği)")
    p.add_argument("--bolme-dosyasi", type=Path, help="Önceki çalıştırmanın bolme.json'u; aynı bölmeyi korur")
    p.add_argument("--tohum", type=int, default=42)
    p.add_argument("--maske-ters", action="store_true", help="Maskede çatlak siyah, arkaplan beyazsa")
    p.add_argument("--genislik-ornegi", type=int, default=40,
                   help="Çatlak genişliği analizi için kaç fotoğraf kullanılsın (0 = analiz yok)")
    p.add_argument("--is-parcacigi", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--uzerine-yaz", action="store_true", help="Çıktı klasörü doluysa yine de yaz")
    a = p.parse_args()

    if a.goruntuler and a.maskeler:
        g_dizin, m_dizin = a.goruntuler, a.maskeler
    elif a.kaynak:
        g_dizin, m_dizin = klasorleri_bul(a.kaynak)
    else:
        hata("--kaynak ya da --goruntuler ile --maskeler verilmeli.")
    print(f"Görüntü klasörü: {g_dizin}\nMaske klasörü:   {m_dizin}")

    if a.cikti.exists() and any(a.cikti.iterdir()) and not a.uzerine_yaz:
        hata(f"{a.cikti} boş değil. Eski çıktıyı korumak için yeni bir klasör verin ya da --uzerine-yaz kullanın.")

    ciftler = eslestir(g_dizin, m_dizin)
    stemler = [s for s, _, _ in ciftler]
    if len(set(guvenli_ad(s) for s in stemler)) != len(stemler):
        hata("Bazı dosya adları küçük harfe çevrilince çakışıyor; dosya adlarını kontrol edin.")
    bolmeler = bolme_yap(stemler, a)
    bolme_of = {s: b for b, liste in bolmeler.items() for s in liste}
    print("Fotoğraf bazında bölme: " + ", ".join(f"{b}={len(v)}" for b, v in bolmeler.items()))

    for b in bolmeler:
        for alt in ("goruntuler", "maskeler"):
            (a.cikti / b / alt).mkdir(parents=True, exist_ok=True)

    ayarlar = {"cikti": str(a.cikti), "kesit": a.kesit, "olcekler": a.olcekler, "maske_esik": a.maske_esik,
               "siniflandirma_esik": a.siniflandirma_esik, "negatif_carpani": a.negatif_carpani,
               "min_negatif": a.min_negatif, "test_genislik": a.test_genislik, "tohum": a.tohum,
               "maske_ters": a.maske_ters}
    gorevler = [{"stem": s, "goruntu": str(g), "maske": str(m), "bolme": bolme_of[s], "ayarlar": ayarlar}
                for s, g, m in ciftler]

    sonuclar = []
    with ProcessPoolExecutor(max_workers=a.is_parcacigi) as havuz:
        for i, r in enumerate(havuz.map(fotograf_isle, gorevler, chunksize=2), 1):
            sonuclar.append(r)
            if i % 25 == 0 or i == len(gorevler):
                print(f"  {i}/{len(gorevler)} fotoğraf işlendi")

    # etiketler.csv
    for b in ("egitim", "dogrulama"):
        with open(a.cikti / b / "etiketler.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["dosya_adi", "kaynak_fotograf", "olcek", "catlak_orani", "etiket"])
            for r in sonuclar:
                if r["bolme"] == b:
                    w.writerows(r["satirlar"])

    for yer in (a.cikti, a.cikti / "test_odtu"):
        (yer / "siniflar.txt").write_text("arkaplan\ncatlak\n", encoding="utf-8")
    (a.cikti / "bolme.json").write_text(json.dumps(bolmeler, ensure_ascii=False, indent=2), encoding="utf-8")

    # Kontroller
    okuma = {}
    for r in sonuclar:
        okuma[r["okuma"]] = okuma.get(r["okuma"], 0) + 1
    uyarilar = [u for r in sonuclar for u in r["uyarilar"]]
    oranlar = [r["catlak_orani"] for r in sonuclar]
    if np.median(oranlar) > 0.5:
        print("UYARI: Fotoğrafların çoğunda 'çatlak' pikseli %50'den fazla. Maske ters olabilir; --maske-ters deneyin.")
    if okuma.get("exif") or okuma.get("boyut_farki"):
        print(f"UYARI: Okuma durumları {okuma}. 'exif' = görüntü EXIF'e göre döndürülerek maskeyle eşleşti, "
              "'boyut_farki' = boyut uyuşmadı ve görüntü yeniden boyutlandırıldı. Birkaç örneği gözle kontrol edin.")

    # Çatlak genişliği analizi
    genislik = None
    if a.genislik_ornegi > 0:
        ornek = random.Random(a.tohum).sample(ciftler, min(a.genislik_ornegi, len(ciftler)))
        with ProcessPoolExecutor(max_workers=a.is_parcacigi) as havuz:
            degerler = [v for v in havuz.map(genislik_isle, [{"maske": str(m), "maske_ters": a.maske_ters}
                                                               for _, _, m in ornek]) if v]
        if degerler:
            med = float(np.median(degerler))
            genislik = {"ornek_sayisi": len(degerler), "orijinal_medyan_px": round(med, 2),
                        "olceklere_gore_px": {str(o): round(med * o, 2) for o in a.olcekler}}
            print(f"\nÇatlak genişliği (orijinal çözünürlükte medyan): ~{med:.1f} px")
            for o in a.olcekler:
                print(f"  ölçek {o}: ~{med * o:.1f} px")
            print("  → Kendi kameranızdaki tipik çatlak genişliğini (px) ölçün; ölçekleri o değeri "
                  "kapsayacak şekilde seçin.")

    ozet = {
        "kaynak": {"goruntuler": str(g_dizin), "maskeler": str(m_dizin), "fotograf_sayisi": len(ciftler)},
        "ayarlar": {k: v for k, v in ayarlar.items() if k != "cikti"},
        "bolme_fotograf": {b: len(v) for b, v in bolmeler.items()},
        "kesit_sayilari": {b: {"pozitif": sum(r["pozitif"] for r in sonuclar if r["bolme"] == b),
                               "negatif": sum(r["negatif"] for r in sonuclar if r["bolme"] == b),
                               "atlanan_negatif": sum(r["atlanan_negatif"] for r in sonuclar if r["bolme"] == b)}
                           for b in ("egitim", "dogrulama")},
        "test_odtu_goruntu": len(bolmeler["test_odtu"]),
        "okuma_durumlari": okuma,
        "catlak_genisligi": genislik,
        "uyarilar": uyarilar[:50],
    }
    (a.cikti / "ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nKesit sayıları:")
    for b, s in ozet["kesit_sayilari"].items():
        print(f"  {b}: {s['pozitif']} çatlaklı, {s['negatif']} çatlaksız "
              f"(seyreltilen negatif: {s['atlanan_negatif']})")
    print(f"  test_odtu: {ozet['test_odtu_goruntu']} tam fotoğraf ({a.test_genislik} px genişliğe küçültülmüş)")
    if uyarilar:
        print(f"\n{len(uyarilar)} uyarı var; ilkleri ozet.json'da.")
    print(f"\nBitti: {a.cikti}")


if __name__ == "__main__":
    main()
