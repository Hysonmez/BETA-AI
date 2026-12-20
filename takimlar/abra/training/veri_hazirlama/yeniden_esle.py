"""Var olan bir veri seti klasöründe GOOSE ve RTK maskelerini masks_kaynak/'tan güncel eşlemeyle
(siniflar.py) yeniden üretir. Yeniden etiketleme yapılmaz, yalnızca orijinal etiketin hedef sınıfı değişir.

Kullanım: python yeniden_esle.py <veri_seti_klasoru>

Güvenlik: Eski maske ile yeni maske arasında yalnızca kaynak etiketi GOOSE "cobble" ya da
RTK "roadPaved" olan pikseller farklı olabilir. Başka bir piksel değişirse betik durur ve o kareyi yazmaz.
Kayıtların (kayitlar_goose.jsonl, kayitlar_rtk.jsonl) histogramları güncellenir.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from siniflar import RTK_ADLAR, RTK_LUT, goose_lut, histogram  # noqa: E402

KOK = Path(sys.argv[1])
CSV = (KOK / "meta/goose_label_mapping.csv").read_text().splitlines()[1:]
GOOSE_LUT, GOOSE_ID = goose_lut(CSV)
DEGISEN_ID = {"GOOSE": GOOSE_ID["cobble"], "RTK": RTK_ADLAR.index("roadPaved")}
LUT = {"GOOSE": GOOSE_LUT, "RTK": RTK_LUT}


def isle(is_):
    kaynak, k = is_
    kaynak_m = np.array(Image.open(KOK / "masks_kaynak" / k["bolum"] / f"{k['ad']}.png"))
    eski_yol = KOK / "masks" / k["bolum"] / f"{k['ad']}.png"
    eski = np.array(Image.open(eski_yol))
    yeni = LUT[kaynak][kaynak_m]
    fark = eski != yeni
    if (fark & (kaynak_m != DEGISEN_ID[kaynak])).any():
        return k["ad"], None, -1  # beklenmeyen değişiklik: yazma
    if fark.any():
        Image.fromarray(yeni, mode="L").save(eski_yol)
    return k["ad"], histogram(yeni), int(fark.sum())


def main():
    rapor = {}
    for kaynak, dosya in (("GOOSE", "kayitlar_goose.jsonl"), ("RTK", "kayitlar_rtk.jsonl")):
        yol = KOK / "meta" / dosya
        kayitlar = [json.loads(s) for s in yol.read_text().splitlines() if s.strip()]
        with Pool(16) as p:
            sonuc = p.map(isle, [(kaynak, k) for k in kayitlar])
        hatali = [ad for ad, h, n in sonuc if n < 0]
        if hatali:
            raise SystemExit(f"DUR: {kaynak} içinde beklenmeyen piksel değişikliği: {hatali[:5]} … ({len(hatali)} kare)")
        hist = {ad: h for ad, h, _ in sonuc}
        degisen_kare = degisen_px = 0
        for k, (_, _, n) in zip(kayitlar, sonuc):
            k["hist"] = hist[k["ad"]]
            degisen_kare += n > 0
            degisen_px += n
        gecici = yol.with_suffix(".jsonl.gecici")
        gecici.write_text("".join(json.dumps(k, ensure_ascii=False) + "\n" for k in kayitlar))
        gecici.replace(yol)
        rapor[kaynak] = {"kare": len(kayitlar), "degisen_kare": degisen_kare, "degisen_piksel": degisen_px}
        print(f"{kaynak}: {len(kayitlar)} kare, {degisen_kare} karede {degisen_px:,} piksel araç yolu → yaya yolu")
    json.dump(rapor, open(KOK / "meta/v2_yeniden_esleme_raporu.json", "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
