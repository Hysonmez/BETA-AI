#!/usr/bin/env python3
"""Kesintisiz kart kaydında canlı demonun karar mantığıyla saatlik yanlış alarm ölçümü.

Canlı demo (src/kuzgun_sismo/canli.py) her 0.5 s'de son 30 s'yi modelden geçirir ve canli.Serit ile olay açar.
Bu araç aynı şeyi kaydedilmiş bir akış üzerinde, beklemeden yapar. Kayıtta deprem olmadığı için açılan her olay
yanlış alarmdır. Test setindeki pencere bazlı ölçümü (yanlis_alarm_saat) tamamlar: kayan pencerede aynı gürültü
pek çok kez modelden geçer.

Adım zamanlaması sonucu etkiler. Model 2 adımlı evrişimler kullandığı için pencere bir örnek kayınca çıktı biraz
değişir; eşiğe yakın gürültü bölgeleri bazı zamanlamalarda eşiği aşar.
--kaydirma: sabit 0.5 s adımla, ilk adımı geciktirerek birkaç zamanlama dener. Canlı demo da sabit ızgarada çalıştığı
ve ızgaranın başlangıcı rastgele olduğu için, kaydırmaların ortalaması canlı demonun beklenen oranını verir.
--canli-tohum: canlı demonun 18.12.2026 öğlene kadarki zamanlamasını taklit eder (0.5 s + bir IMU bloğu, pencere
son örneğe hizalı); yalnız eski davranışı ölçmek için.

    PYTHONPATH=src python3 training/surekli_alarm.py --kayit kayit/imu_B_*.npz --model model/sismonet.onnx \
        --saglayici cpu --cikti sonuc/surekli_alarm.json
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
from kuzgun_sismo import ayarlar  # noqa: E402
from kuzgun_sismo.calistirici import Calistirici  # noqa: E402
from kuzgun_sismo.surekli import kayit_tara  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kayit", nargs="+", required=True, help="imu_kaydet.py .npz; glob olabilir")
    ap.add_argument("--model", default=ayarlar.MODEL_YOLU)
    ap.add_argument("--artifacts", default=ayarlar.ARTIFACT_DIZINI)
    ap.add_argument("--saglayici", choices=("otomatik", "tidl", "cpu"), default="otomatik")
    ap.add_argument("--adim", type=float, default=0.5, help="canlı demodaki çıkarım aralığı (s)")
    ap.add_argument("--p-esik", type=float, default=ayarlar.P_ESIK)
    ap.add_argument("--s-esik", type=float, default=ayarlar.S_ESIK)
    ap.add_argument("--kaydirma", type=float, nargs="+", default=[0.0],
                    help="ilk adımın gecikmesi (s), ör. 0 0.05 0.1 ... 0.45; resmî tarama 0")
    ap.add_argument("--canli-tohum", type=int, nargs="+", default=[None],
                    help="canlı demo zamanlaması için rastgele tohumlar, ör. 0 1 2 3 4")
    ap.add_argument("--cikti", help="sonuç JSON")
    args = ap.parse_args()

    dosyalar = sorted({f for desen in args.kayit for f in glob.glob(desen)})
    if not dosyalar:
        raise SystemExit("kayıt bulunamadı")
    calistirici = Calistirici(args.model, args.artifacts, saglayici=args.saglayici)
    sonuclar = []
    for yol in dosyalar:
        for kaydirma, tohum in [(k, t) for k in args.kaydirma for t in args.canli_tohum]:
            r = kayit_tara(yol, calistirici, args.adim, args.p_esik, args.s_esik, kaydirma, tohum)
            print(f"{r['kayit']} (kaydırma {kaydirma:.2f} s, canlı tohum {tohum}): {r['taranan_dk']} dk, {r['olay']} olay "
                  f"{r['olay_anlari_dk']} -> saatte {r['yanlis_alarm_saat']} yanlış alarm "
                  f"(P maks olasılık medyan {r['p_olasilik_maks_p50']}, %99 {r['p_olasilik_maks_p99']}; {r['sure_s']} s)",
                  flush=True)
            sonuclar.append(r)
    toplam_dk = sum(r["taranan_dk"] for r in sonuclar)
    toplam_olay = sum(r["olay"] for r in sonuclar)
    ozet = {"saglayici": calistirici.saglayici, "p_esik": args.p_esik, "s_esik": args.s_esik, "adim_s": args.adim,
            "toplam_dk": round(toplam_dk, 1), "toplam_olay": toplam_olay,
            "kaydirmalar_s": args.kaydirma, "canli_tohumlar": args.canli_tohum,
            "yanlis_alarm_saat": round(toplam_olay / (toplam_dk / 60), 2) if toplam_dk else 0.0, "kayitlar": sonuclar}
    print(f"TOPLAM: {ozet['toplam_dk']} dk, {toplam_olay} olay, saatte {ozet['yanlis_alarm_saat']} yanlış alarm")
    if args.cikti:
        Path(args.cikti).parent.mkdir(parents=True, exist_ok=True)
        Path(args.cikti).write_text(json.dumps(ozet, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
