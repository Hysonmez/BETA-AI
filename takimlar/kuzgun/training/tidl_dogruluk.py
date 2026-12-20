#!/usr/bin/env python3
"""TIDL nicemlemesinin karar doğruluğuna etkisi: aynı pencerelerde CPU (float) ve TIDL öykünmesi (x86) P/S F1.

İki adım, iki ayrı Python ortamında:

    # 1) Sistem Python'u (torch): geliştirme kümesinden sabit pencereler üret
    python3 training/tidl_dogruluk.py uret --veri /workspace/veri --gurultu /workspace/kayitlar2/imu_A_tam.npz \
        --adet 600 --cikti /workspace/dogruluk

    # 2) TIDL ortamı (source /workspace/tidl_ortam.sh): her derleme için CPU ve TIDL kararlarını karşılaştır
    python3 training/tidl_dogruluk.py olc --pencereler /workspace/dogruluk --model E/sismonet.onnx \
        --artifacts E/artifacts E/artifacts16 --rapor E/tidl_dogruluk.json

Karar ve metrik kodu kartta kullanılanla aynıdır (src/kuzgun_sismo/karar.py, metrik.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
sys.path.insert(0, str(KOK / "training"))
from kuzgun_sismo import ayarlar, karar, metrik  # noqa: E402


def uret(args) -> int:
    import egit
    import karisim

    dev = karisim.DepremHavuzu(str(Path(args.veri) / f"stead_{args.bolum}.npz"))
    a, b = (float(v) for v in args.gurultu_bolum.split(":"))
    gurultu = karisim.GurultuHavuzu(args.gurultu, (a, b))
    ayar = argparse.Namespace(deprem_orani=0.6, darbe_orani=0.2, pga_alt=args.pga_alt, pga_ust=400.0, faz_orani=0.0,
                              gurultu_kazanc_ust=2.5)
    girdiler, bilgiler, _ = egit.sabit_kume(egit.PencereUretici(dev, gurultu, ayar), args.adet, args.tohum)
    cikti = Path(args.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    np.save(cikti / "girdi.npy", girdiler.astype(np.float32))
    temiz = [{k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool)
                  else v) for k, v in b.items() if k in ("p_sn", "s_sn", "deprem", "pga")} for b in bilgiler]
    (cikti / "bilgi.json").write_text(json.dumps(temiz))
    print(f"{len(girdiler)} pencere -> {cikti} ({sum(b['deprem'] for b in temiz)} deprem)")
    return 0


def metrikler(olasilik: np.ndarray, bilgiler: list[dict], esik: float) -> dict:
    p, s = metrik.FazSayaci(), metrik.FazSayaci()
    alarm = gurultu = 0
    for o, b in zip(olasilik, bilgiler):
        ps, ss = karar.pencere_kararlari(o, esik, esik)
        p.ekle(b["p_sn"], ps.zaman_sn if ps else None)
        s.ekle(b["s_sn"], ss.zaman_sn if ss else None)
        if not b["deprem"]:
            gurultu += 1
            alarm += ps is not None
    return {"p_f1": round(p.f1, 4), "p_kesinlik": round(p.kesinlik, 4), "p_duyarlilik": round(p.duyarlilik, 4),
            "p_hata_s": round(p.ortalama_hata_sn, 4), "s_f1": round(s.f1, 4),
            "gurultu_alarm": alarm, "gurultu_pencere": gurultu}


def olc(args) -> int:
    import onnxruntime as ort

    d = Path(args.pencereler)
    girdiler = np.load(d / "girdi.npy")
    bilgiler = json.loads((d / "bilgi.json").read_text())

    def calistir(oturum) -> np.ndarray:
        """(N, 3, 375) sınıf olasılıkları; model çıktısı (1, 3, 1, 375) logit."""
        ad = oturum.get_inputs()[0].name
        z = np.stack([oturum.run(None, {ad: x[None]})[0][0, :, 0, :] for x in girdiler]).astype(np.float64)
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    cpu = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    sonuclar = {"pencere": len(girdiler), "esik": args.esik}
    taban = calistir(cpu)
    sonuclar["cpu_float"] = metrikler(taban, bilgiler, args.esik)
    print("cpu_float", sonuclar["cpu_float"])
    for a in args.artifacts:
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        tidl = ort.InferenceSession(args.model, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                    provider_options=[{"artifacts_folder": str(Path(a).resolve()), "debug_level": 0}, {}],
                                    sess_options=so)
        o = calistir(tidl)
        m = metrikler(o, bilgiler, args.esik)
        m["olasilik_farki_ort"] = round(float(np.abs(o - taban).mean()), 5)
        m["olasilik_farki_p99"] = round(float(np.percentile(np.abs(o - taban).max(axis=(1, 2)), 99)), 4)
        m["olasilik_farki_maks"] = round(float(np.abs(o - taban).max()), 4)
        sonuclar[Path(a).name] = m
        print(Path(a).name, m)
    if args.rapor:
        Path(args.rapor).write_text(json.dumps(sonuclar, indent=2, ensure_ascii=False) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    alt = ap.add_subparsers(dest="komut", required=True)
    u = alt.add_parser("uret")
    u.add_argument("--veri", required=True)
    u.add_argument("--gurultu", nargs="*", default=[])
    u.add_argument("--adet", type=int, default=600)
    u.add_argument("--gurultu-bolum", default="0:1", help="her gürültü kaydının kullanılacak kesri (ör. 0.8:1)")
    u.add_argument("--bolum", choices=("dev", "train"), default="dev",
                   help="STEAD bölümü: ölçüm için dev; TIDL kalibrasyon havuzu için train (ölçümle olay paylaşmasın)")
    u.add_argument("--pga-alt", type=float, default=5.0, help="test setiyle aynı alt sınır")
    u.add_argument("--tohum", type=int, default=99)
    u.add_argument("--cikti", required=True)
    o = alt.add_parser("olc")
    o.add_argument("--pencereler", required=True)
    o.add_argument("--model", required=True)
    o.add_argument("--artifacts", nargs="+", required=True)
    o.add_argument("--esik", type=float, default=ayarlar.P_ESIK)
    o.add_argument("--rapor")
    args = ap.parse_args()
    return uret(args) if args.komut == "uret" else olc(args)


if __name__ == "__main__":
    sys.exit(main())
