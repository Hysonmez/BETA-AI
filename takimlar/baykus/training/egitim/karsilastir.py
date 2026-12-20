"""egitim/cikti/ altındaki her modeli aynı üç test setinde ölçer ve tablo yazar.

Test setleri: FRED val, DUT test (hiçbir eğitimde kullanılmadı: tek tarafsız sınav), Halmstad val.
Not: FRED val ve Halmstad val, ilgili setle eğitilen modellerin en iyi tur seçiminde kullanıldı; o modeller
için bu iki sütun biraz iyimser. Sıralamada ana ölçüt DUT test dahil üç setin ortalaması.

Ek sütun "Anti-UAV test" (22.11.2026): hiçbir modelin görmediği bir kamera/ortam; ortalamaya katılmaz,
"yeni kameraya geçince ne kalıyor" sorusunun ölçüsü. Bir modeli Anti-UAV ile eğitince bu sütun o model
için artık görülmemiş sayılmaz.

Kullanım: .venv/bin/python egitim/karsilastir.py [model_adı ...]   (önceki sonuçlar önbellekten okunur)
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from olc import olc  # noqa: E402

KOK = Path(__file__).resolve().parents[1]
CIKTI = KOK / "egitim" / "cikti"
ONBELLEK = CIKTI / "capraz" / "sonuclar.json"
SETLER = {
    "FRED val": ("veri/fred_coco/val", "val.json", "images"),
    "DUT test": ("veri/dut/det_test/test", "test.json", "img"),
    "Halmstad val": ("veri/halmstad_coco/val", "val.json", "images"),
}
EK_SETLER = {
    "Anti-UAV test": ("veri/antiuav300_coco/test", "test.json", "images"),
}


def main():
    onb = json.loads(ONBELLEK.read_text()) if ONBELLEK.exists() else {}
    secilen = sys.argv[1:] or sorted(p.parent.name for p in CIKTI.glob("*/en_iyi.pth"))
    for ad in secilen:
        agirlik = CIKTI / ad / "en_iyi.pth"
        damga = str(agirlik.stat().st_mtime)
        sonuc = onb.get(ad, {}) if onb.get(ad, {}).get("damga") == damga else {"damga": damga}
        eksik = {k: v for k, v in {**SETLER, **EK_SETLER}.items()
                 if k not in sonuc and (KOK / v[0] / "annotations" / v[1]).exists()}
        if not eksik:
            continue
        for set_adi, (kok, js, kl) in eksik.items():
            with contextlib.redirect_stdout(io.StringIO()):
                sonuc[set_adi] = olc(agirlik, KOK / kok, js, kl)
            print(f"{ad:22s} {set_adi:13s} mAP50 {sonuc[set_adi]['mAP50']:.3f}", flush=True)
        onb[ad] = sonuc
        ONBELLEK.parent.mkdir(parents=True, exist_ok=True)
        ONBELLEK.write_text(json.dumps(onb, ensure_ascii=False, indent=2))
    satirlar = []
    for ad, s in onb.items():
        d = [s[k]["mAP50"] for k in SETLER]
        satirlar.append((sum(d) / len(d), ad, d, [s[k]["mAP50_kucuk"] for k in SETLER]))
    satirlar.sort(reverse=True)
    tablo = ["| Model | " + " | ".join(SETLER) + " | Ortalama | Küçük nesne ort. | " + " | ".join(EK_SETLER) + " |",
             "|---|" + "---|" * (len(SETLER) + 2 + len(EK_SETLER))]
    for ort, ad, d, k in satirlar:
        ek = " | ".join(f"{onb[ad][e]['mAP50']:.3f}" if e in onb[ad] else "–" for e in EK_SETLER)
        tablo.append(f"| {ad} | " + " | ".join(f"{x:.3f}" for x in d) + f" | **{ort:.3f}** | {sum(k) / len(k):.3f} | {ek} |")
    metin = "mAP@0.5 (1 = kusursuz)\n\n" + "\n".join(tablo) + "\n"
    (CIKTI / "capraz" / "tablo.md").write_text(metin)
    print(metin)


if __name__ == "__main__":
    main()
