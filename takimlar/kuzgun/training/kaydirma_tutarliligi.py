#!/usr/bin/env python3
"""Hizalama tutarlılığı: girdi 0-7 örnek kaydırılınca gürültü penceresinde P olasılığı ne kadar değişiyor?

Kaydırmaya dayanıklı model deneyinin 2. kabul ölçütü (training/README.md, "Planlanan deney"). Yalnız geliştirme
gürültüsüyle çalışır: oturum A'nın son %20'si (egit.py'nin --dev-gurultu-bolum varsayılanı).

    PYTHONPATH=src python3 training/kaydirma_tutarliligi.py --model model/sismonet.onnx aday.onnx \
        --kayit docs/kayitlar/imu_A_20261217_224914.npz --cikti tutarlilik.json

Pencereler ham zaman ekseninden kesilir (kaydırma ancak ham akışta tanımlıdır): bölümün başından itibaren
2 s aralıkla 30 s'lik pencereler, kayıt boşluğu içerenler atlanır. Her pencere için k = 0..7 örnek
(k × 0.01 s) kaydırılmış başlangıçla 100 Hz'e örneklenir ve model CPU'da çalıştırılır. Raporlanan:
- pencere başına en büyük P olasılığının kaydırmalar arasındaki farkı (en büyük - en küçük): medyan, %90, en büyük;
- en az bir kaydırmada P eşiğini (0.5) aşan pencere sayısı ve tüm kaydırmalarda aşan pencere sayısı.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kuzgun_sismo import ayarlar, onislem  # noqa: E402

BOSLUK_SN = 0.1


def pencereler(t: np.ndarray, bolum: tuple[float, float], aralik: float) -> list[float]:
    bas_t, son_t = t[0] + bolum[0] * (t[-1] - t[0]), t[0] + bolum[1] * (t[-1] - t[0])
    bosluklar = t[1:][np.diff(t) > BOSLUK_SN]
    sonuc, s = [], bas_t
    while s + ayarlar.PENCERE_SN + 0.2 <= son_t:
        if not np.any((bosluklar > s - 0.5) & (bosluklar <= s + ayarlar.PENCERE_SN + 0.2)):
            sonuc.append(float(s))
        s += aralik
    return sonuc


def olc(model: str, t: np.ndarray, x: np.ndarray, baslar: list[float], kaydirma: int, esik: float) -> dict:
    oturum = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    ad = oturum.get_inputs()[0].name
    pmax = np.zeros((len(baslar), kaydirma), np.float32)
    for i, s in enumerate(baslar):
        for k in range(kaydirma):
            w = onislem.yeniden_ornekle(t, x, baslangic_sn=s + k / ayarlar.ORNEKLEME_HZ,
                                        ornek_sayisi=ayarlar.PENCERE_ORNEK)
            logit = oturum.run(None, {ad: onislem.model_girdisi(w)})[0]
            pmax[i, k] = onislem.softmax_siniflar(logit)[1].max()
    fark = pmax.max(1) - pmax.min(1)
    return {
        "model": Path(model).name,
        "pencere": len(baslar),
        "fark_medyan": round(float(np.median(fark)), 5),
        "fark_p90": round(float(np.percentile(fark, 90)), 5),
        "fark_maks": round(float(fark.max()), 5),
        "esigi_bir_kaydirmada_asan": int((pmax.max(1) > esik).sum()),
        "esigi_tum_kaydirmalarda_asan": int((pmax.min(1) > esik).sum()),
        "p_maks_medyan": round(float(np.median(pmax)), 5),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", required=True, help="ONNX model(ler)i; ilki karşılaştırma tabanı")
    ap.add_argument("--kayit", required=True, help="oturum A kaydı (.npz)")
    ap.add_argument("--bolum", default="0.8:1", help="kaydın kullanılacak kesri (geliştirme: 0.8:1)")
    ap.add_argument("--aralik", type=float, default=2.0, help="pencere başlangıçları arası (s)")
    ap.add_argument("--kaydirma", type=int, default=8, help="kaydırma sayısı (0..n-1 örnek)")
    ap.add_argument("--esik", type=float, default=ayarlar.P_ESIK)
    ap.add_argument("--cikti", help="sonuç JSON")
    args = ap.parse_args()

    d = np.load(args.kayit, allow_pickle=True)
    t, x = d["zaman_sn"].astype(np.float64), d["ivme_mg"].astype(np.float64)
    bolum = tuple(float(v) for v in args.bolum.split(":"))
    baslar = pencereler(t, bolum, args.aralik)
    sonuc = {"kayit": Path(args.kayit).name, "bolum": args.bolum, "aralik_s": args.aralik,
             "kaydirma_ornek": list(range(args.kaydirma)), "esik": args.esik, "modeller": []}
    for m in args.model:
        r = olc(m, t, x, baslar, args.kaydirma, args.esik)
        sonuc["modeller"].append(r)
        print(json.dumps(r, ensure_ascii=False))
    if len(sonuc["modeller"]) > 1:
        taban = sonuc["modeller"][0]
        for r in sonuc["modeller"][1:]:
            r["fark_medyan_azalma"] = round(1 - r["fark_medyan"] / taban["fark_medyan"], 4) if taban["fark_medyan"] else None
    if args.cikti:
        Path(args.cikti).write_text(json.dumps(sonuc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
