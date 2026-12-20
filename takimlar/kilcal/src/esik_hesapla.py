"""Canlı mod için kategori başına karar eşiği (model/esikler.json). Jüri değerlendirmesini etkilemez
(sonuc.json eşiksiz AUROC'tur); yalnız canli.py'nin NORMAL/KUSURLU kararı ve ısı haritası ölçeği içindir.

    python3 src/esik_hesapla.py --tur cpu_q8                         # test-seti (maskeli): Youden eşiği
    python3 src/esik_hesapla.py --tur cpu_q8 --kategori pcb1 --normal-klasor kalib/   # yalnız normal kareler

Yöntem 'etiketli': maskeden etiket, eşik = duyarlılık + özgüllük en büyük (Youden J), iki komşu skorun ortası.
Yöntem 'normal' (teslim eşikleri; kamera kurulumu da aynı): yalnız kusursuz kareler, eşik = ort + 3 std.
  Teslim: VisA eğitim bölümünün EfficientAD doğrulama ayrımı (her PCB 90 kare, ağ bunlarla eğitilmedi; seçim ve
  kesişim kanıtı training/degerlendir/dogrulama_sec.py). Test seti eşik seçiminde KULLANILMAZ:
    python3 src/esik_hesapla.py --tur tidl16 --normal-klasor /tmp/dogrulama --kaynak-aciklama "..." --test-bilgi
  --test-bilgi: seçilen eşiğin test-setindeki doğruluğu yalnız rapor için 'test_dogrulugu_bilgi' alanına yazılır.
alt/ust: ısı haritası renk ölçeği (normal skor ortancası / kusurlu skor ortancası ya da eşik * 1,2).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from canli import Modeller, harita_hesapla  # noqa: E402
from cikarim import UZANTILAR, kategori  # noqa: E402


def youden(normal, kusurlu):
    s = np.sort(np.concatenate([normal, kusurlu]))
    adaylar = np.concatenate([[s[0] - 1e-6], (s[1:] + s[:-1]) / 2, [s[-1] + 1e-6]])
    j = [(np.mean(kusurlu >= t) + np.mean(normal < t), t) for t in adaylar]
    return float(max(j)[1])


def test_dogrulugu(m, test_seti: Path, kat: str, esik: float) -> dict:
    """Yalnız rapor: verilen eşiğin test-setindeki doğruluğu (eşik seçimine girmez)."""
    normal, kusurlu = [], []
    for q in sorted((test_seti / "goruntuler").iterdir()):
        if q.suffix.lower() in UZANTILAR and kategori(q.stem) == kat:
            skor = float(harita_hesapla(m, np.asarray(Image.open(q).convert("RGB"))).max())
            mask = np.asarray(Image.open(test_seti / "maskeler" / f"{q.stem}.png"))
            (kusurlu if (mask == 1).any() else normal).append(skor)
    normal, kusurlu = np.array(normal), np.array(kusurlu)
    dogru_n, dogru_k = int((normal < esik).sum()), int((kusurlu >= esik).sum())
    return {"dogruluk": round((dogru_n + dogru_k) / (len(normal) + len(kusurlu)), 4),
            "normal_dogru": f"{dogru_n}/{len(normal)}", "kusurlu_dogru": f"{dogru_k}/{len(kusurlu)}",
            "not": "yalnız rapor; eşik seçiminde kullanılmadı"}


def main():
    takim = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser()
    p.add_argument("--model-dizini", type=Path, default=takim / "model")
    p.add_argument("--tur", required=True)
    p.add_argument("--test-seti", type=Path, default=takim / "test-seti")
    p.add_argument("--normal-klasor", type=Path, help="yalnız kusursuz kareler (yöntem 'normal')")
    p.add_argument("--kategori", default="oto")
    p.add_argument("--kaynak-aciklama", help="esikler.json 'kaynak' alanı (yöntem 'normal')")
    p.add_argument("--test-bilgi", action="store_true",
                   help="yöntem 'normal': eşiğin test-seti doğruluğunu yalnız bilgi olarak yaz (eşiği etkilemez)")
    o = p.parse_args()

    yol = o.model_dizini / "esikler.json"
    tum = json.loads(yol.read_text()) if yol.is_file() else {}
    modeller = Modeller(o.model_dizini, o.tur, 0, {})
    klasor = o.normal_klasor or (o.test_seti / "goruntuler")
    gruplar: dict[str, list[Path]] = {}
    for q in sorted(klasor.iterdir()):
        if q.suffix.lower() in UZANTILAR:
            gruplar.setdefault(o.kategori if o.kategori != "oto" else kategori(q.stem), []).append(q)
    for kat, dosyalar in sorted(gruplar.items()):
        m = None  # önceki kategorinin oturumuna referans kalmasın (TIDL: C7x belleği)
        m = modeller.al(kat)
        normal, kusurlu = [], []
        for q in dosyalar:
            skor = float(harita_hesapla(m, np.asarray(Image.open(q).convert("RGB"))).max())
            if o.normal_klasor:
                normal.append(skor)
            else:
                mask = np.asarray(Image.open(o.test_seti / "maskeler" / f"{q.stem}.png"))
                (kusurlu if (mask == 1).any() else normal).append(skor)
        normal, kusurlu = np.array(normal), np.array(kusurlu)
        if len(kusurlu):
            esik = youden(normal, kusurlu)
            kayit = {"esik": round(esik, 4), "alt": round(float(np.median(normal)), 4),
                     "ust": round(float(np.median(kusurlu)), 4), "yontem": "etiketli (Youden)",
                     "kaynak": str(klasor.relative_to(takim)) if klasor.is_relative_to(takim) else str(klasor),
                     "dogruluk": round(float((np.mean(kusurlu >= esik) * len(kusurlu) + np.mean(normal < esik)
                                               * len(normal)) / (len(normal) + len(kusurlu))), 4)}
        else:
            esik = float(normal.mean() + 3 * normal.std())
            kayit = {"esik": round(esik, 4), "alt": round(float(np.median(normal)), 4),
                     "ust": round(esik * 1.2 if esik > 0 else esik + 0.5, 4), "yontem": "normal (ort+3std)",
                     "kaynak": o.kaynak_aciklama or str(klasor),
                     "normal_ort": round(float(normal.mean()), 4), "normal_std": round(float(normal.std()), 4),
                     "normal_p99": round(float(np.percentile(normal, 99)), 4),
                     "normal_max": round(float(normal.max()), 4)}
            if o.test_bilgi:
                kayit["test_dogrulugu_bilgi"] = test_dogrulugu(m, o.test_seti, kat, esik)
        kayit["n"] = int(len(normal) + len(kusurlu))
        modeller.kapat()
        tum.setdefault(o.tur, {})[kat] = kayit
        print(f"[{kat}] {kayit}", flush=True)
    yol.write_text(json.dumps(tum, indent=1, ensure_ascii=False))
    print(f"yazıldı: {yol}")


if __name__ == "__main__":
    main()
