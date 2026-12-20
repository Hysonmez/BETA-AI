"""Açılmış bir YOLO veri setini SkyGuard sınıf sırasına (0: drone, 1: bird) çevirir.

Beklenen girdi: içinde train/valid(val)/test klasörleri ve her birinde images/ + labels/
bulunan herhangi bir kök (ör. "YOLO-based Segmented Dataset for Drone vs. Bird Detection",
Mendeley Data, CC BY 4.0). Sınıf numaraları önce data.yaml'den, yoksa dosya adı ön
eklerinden (BT* = kuş, DT* = drone) bulunur.

Çıktı:
  <cikis>/train/{images,labels}, <cikis>/val/{images,labels}, <cikis>/test/{images,labels}
  <cikis>/data.yaml

Kullanım: python3 veri_hazirla.py --kaynak /content/ham --cikis /content/veri
"""

from __future__ import annotations

import argparse
import collections
import os
import re
import shutil
from pathlib import Path

HEDEF = ["drone", "bird"]
ESANLAMLI = {
    "drone": "drone", "drones": "drone", "uav": "drone", "iha": "drone", "dt": "drone",
    "bird": "bird", "birds": "bird", "kus": "bird", "bt": "bird",
}
UZANTI = {".jpg", ".jpeg", ".png", ".bmp"}


def bolumleri_bul(kok: Path) -> dict[str, tuple[Path, Path]]:
    """images/ + labels/ içeren train/val/test bölümlerini bulur. Arşivde veri setinin birden
    fazla kopyası varsa, train bölümü en çok etiket içeren kökü seçer (bölümler karışmasın)."""
    kokler: dict[Path, dict] = {}
    for img_dir in kok.rglob("*"):
        if not img_dir.is_dir() or img_dir.name.lower() != "images":
            continue
        lbl_dir = next((d for d in img_dir.parent.iterdir()
                        if d.is_dir() and d.name.lower() == "labels"), None)
        if lbl_dir is None:
            continue
        ad = img_dir.parent.name.lower()
        ad = {"valid": "val", "validation": "val"}.get(ad, ad)
        if ad in ("train", "val", "test"):
            kokler.setdefault(img_dir.parent.parent, {})[ad] = (img_dir, lbl_dir)
    if not kokler:
        return {}
    def train_sayisi(b):
        return len(list(b["train"][1].glob("*.txt"))) if "train" in b else -1
    secilen = max(kokler, key=lambda k: train_sayisi(kokler[k]))
    if len(kokler) > 1:
        print("Birden fazla veri seti kopyası bulundu; seçilen:", secilen)
    return kokler[secilen]


def satir_kutu(p: list[str]) -> list[float] | None:
    """YOLO kutu satırı (c cx cy w h) ya da segmentasyon çokgeni (c x1 y1 x2 y2 ...) ->
    [cx, cy, w, h]. Çokgen, noktalarını kapsayan en küçük kutuya çevrilir."""
    try:
        v = [float(x) for x in p[1:]]
    except ValueError:
        return None
    if len(v) == 4:
        cx, cy, w, h = v
    elif len(v) >= 6 and len(v) % 2 == 0:
        xs, ys = v[0::2], v[1::2]
        x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
        y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
        cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    else:
        return None
    if w <= 0.001 or h <= 0.001:
        return None
    return [cx, cy, w, h]


def onek_sinifi(ad: str) -> str | None:
    """Bu veri setinde dosya adı sınıfı belirtir: B... (BT, BV, BTR) = kuş, D... = drone."""
    return {"B": "bird", "D": "drone"}.get(ad[:1].upper())


def yaml_isimleri(kok: Path) -> list[str] | None:
    for y in kok.rglob("*.yaml"):
        metin = y.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"names\s*:\s*\[([^\]]*)\]", metin)
        if m:
            return [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]
        m = re.findall(r"^\s*(\d+)\s*:\s*['\"]?([\w\- ]+)['\"]?\s*$", metin, re.M)
        if m:
            return [ad for _, ad in sorted(m, key=lambda t: int(t[0]))]
    return None


def onekten_esle(bolumler) -> dict[int, str]:
    sayac: dict[str, collections.Counter] = {"bird": collections.Counter(), "drone": collections.Counter()}
    for _, lbl_dir in bolumler.values():
        for f in list(lbl_dir.glob("*.txt"))[:4000]:
            on = f.name[:2].upper()
            hedef = {"BT": "bird", "DT": "drone"}.get(on)
            if not hedef:
                continue
            for satir in f.read_text().splitlines():
                p = satir.split()
                if p:
                    sayac[hedef][int(float(p[0]))] += 1
    esle = {}
    for hedef, c in sayac.items():
        if c:
            esle[c.most_common(1)[0][0]] = hedef
    return esle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", required=True)
    ap.add_argument("--cikis", required=True)
    ap.add_argument("--sinif-kaynagi", choices=["otomatik", "onek", "etiket"], default="otomatik")
    a = ap.parse_args()
    kok, cikis = Path(a.kaynak), Path(a.cikis)
    if cikis.exists():
        shutil.rmtree(cikis)
    bolumler = bolumleri_bul(kok)
    print("Bulunan bölümler:", {k: str(v[0]) for k, v in bolumler.items()})
    if "train" not in bolumler:
        raise SystemExit("train/images + train/labels bulunamadı")

    # Sınıf kaynağı: bu veri setinde etiket dosyalarındaki sınıf numarası güvenilir değil
    # (kuş görüntülerinin çoğu da 0 = drone etiketli). Dosya adlarının neredeyse tamamı B/D ile
    # başlıyorsa sınıf dosya adından alınır.
    tum = [f.name for _, l in bolumler.values() for f in l.glob("*.txt")]
    onekli = sum(onek_sinifi(n) is not None for n in tum)
    onekten = a.sinif_kaynagi == "onek" or (a.sinif_kaynagi == "otomatik" and tum and onekli / len(tum) > 0.95)
    yeni: dict[int, int] = {}
    if onekten:
        print(f"Sınıf kaynağı: dosya adı ön eki (B* = bird, D* = drone), {onekli}/{len(tum)} dosya")
    else:
        isimler = yaml_isimleri(kok)
        if isimler:
            esle = {i: ESANLAMLI.get(n.lower().strip()) for i, n in enumerate(isimler)}
            kaynak = f"data.yaml ({isimler})"
        else:
            esle = onekten_esle(bolumler)
            kaynak = "dosya adı ön eklerinden çoğunluk"
        esle = {k: v for k, v in esle.items() if v}
        print(f"Sınıf eşlemesi [{kaynak}]:", esle)
        if set(esle.values()) != set(HEDEF):
            raise SystemExit(f"drone ve bird sınıfları bulunamadı: {esle}")
        yeni = {k: HEDEF.index(v) for k, v in esle.items()}

    if "val" not in bolumler:
        print("val bölümü yok; train'in %10'u val olarak ayrılacak")
    for ad, (img_dir, lbl_dir) in bolumler.items():
        for alt in ("images", "labels"):
            (cikis / ad / alt).mkdir(parents=True, exist_ok=True)
        n, atlanan, sayac, cokgen = 0, collections.Counter(), collections.Counter(), 0
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in UZANTI:
                continue
            lbl = lbl_dir / (img.stem + ".txt")
            satirlar = []
            if lbl.exists():
                for s in lbl.read_text().splitlines():
                    p = s.split()
                    if len(p) < 5:
                        continue
                    kutu = satir_kutu(p)
                    if kutu is None:
                        atlanan["bozuk"] += 1
                        continue
                    cokgen += len(p) != 5
                    if onekten:
                        c_ad = onek_sinifi(img.name)
                        if c_ad is None:
                            atlanan["oneksiz"] += 1
                            continue
                        c_yeni = HEDEF.index(c_ad)
                    else:
                        c = int(float(p[0]))
                        if c not in yeni:
                            atlanan[c] += 1
                            continue
                        c_yeni = yeni[c]
                    sayac[HEDEF[c_yeni]] += 1
                    satirlar.append(f"{c_yeni} " + " ".join(f"{x:.6f}" for x in kutu))
            hedef_ad = ad
            if ad == "train" and "val" not in bolumler and n % 10 == 0:
                hedef_ad = "val"
                for alt in ("images", "labels"):
                    (cikis / "val" / alt).mkdir(parents=True, exist_ok=True)
            dst = cikis / hedef_ad / "images" / img.name
            if not dst.exists():
                try:
                    os.link(img, dst)
                except OSError:
                    shutil.copy2(img, dst)
            (cikis / hedef_ad / "labels" / (img.stem + ".txt")).write_text("\n".join(satirlar) + ("\n" if satirlar else ""))
            n += 1
        print(f"  {ad}: {n} görüntü, kutular {dict(sayac)}, çokgenden çevrilen {cokgen}"
              + (f", atlanan {dict(atlanan)}" if atlanan else ""))

    (cikis / "data.yaml").write_text(
        f"path: {cikis.resolve()}\ntrain: train/images\nval: val/images\n"
        + ("test: test/images\n" if (cikis / "test").exists() else "")
        + "names:\n  0: drone\n  1: bird\n", encoding="utf-8")
    print("Yazıldı:", cikis / "data.yaml")


if __name__ == "__main__":
    main()
