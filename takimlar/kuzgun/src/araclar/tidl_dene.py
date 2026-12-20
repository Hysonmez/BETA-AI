#!/usr/bin/env python3
"""Kartta derlenmiş modelin C7x/MMA üzerinde çalıştığını sınar ve CPU ile karşılaştırır.

    sudo su
    source /opt/t3-edgeai-env
    python3 src/araclar/tidl_dene.py --model model/sismonet.onnx --artifacts model/artifacts

Ölçülen: etkin sağlayıcılar, alt graf sayısı, TIDL ve CPU gecikmesi (ort/p95), TI'ın C7x işlem süresi,
TIDL ile CPU çıktıları arasındaki fark. Sürüm uyuşmazlığında ("Network version ... Expected ...")
modeli farklı bir edgeai-tidl-tools etiketiyle derlemek gerekir (bkz. training/README.md).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from kuzgun_sismo import ayarlar, onislem  # noqa: E402
from kuzgun_sismo.calistirici import Calistirici, altgraf_sayisi, tidl_var_mi  # noqa: E402


def olc(calistirici: Calistirici, girdiler: list[np.ndarray], tekrar: int):
    for _ in range(5):
        calistirici.calistir(girdiler[0])
    sureler, ciktilar, ti = [], [], []
    for i in range(tekrar):
        cikti, ms = calistirici.zamanla(girdiler[i % len(girdiler)])
        sureler.append(ms)
        if i < len(girdiler):
            ciktilar.append(cikti)
        olcum = calistirici.ti_olcumu()
        if olcum:
            ti.append(olcum)
    ozet = {"ort_ms": round(float(np.mean(sureler)), 3), "p95_ms": round(float(np.percentile(sureler, 95)), 3),
            "en_az_ms": round(float(np.min(sureler)), 3)}
    if ti:
        ozet["c7x_islem_ort_ms"] = round(float(np.mean([t["c7x_islem_ms"] for t in ti])), 3)
        ozet["ti_altgraf"] = int(ti[0]["altgraf"])
    return ozet, ciktilar


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=ayarlar.MODEL_YOLU)
    ap.add_argument("--artifacts", default=ayarlar.ARTIFACT_DIZINI)
    ap.add_argument("--tekrar", type=int, default=200)
    ap.add_argument("--rapor", default=f"/tmp/kuzgun_tidl_dene_rapor_{os.getuid()}.json",
                    help="JSON rapor; takım klasörünün dışında, ölçümde commit dışı değişiklik görünmesin")
    args = ap.parse_args()

    import onnxruntime as ort

    rapor = {"ort_surum": ort.__version__, "saglayicilar": ort.get_available_providers(),
             "artifact_dosyalari": sorted(p.name for p in Path(args.artifacts).glob("*")) if Path(args.artifacts).is_dir() else [],
             "altgraf_sayisi": altgraf_sayisi(args.artifacts)}
    print("ORT:", rapor["ort_surum"], " sağlayıcılar:", rapor["saglayicilar"])
    print("Artifact dosyaları:", rapor["artifact_dosyalari"])

    rng = np.random.default_rng(0)
    # Gerçekçi genlik: ~1 mg gürültü + 50 mg'lık 3 Hz dalga katarı
    t = np.arange(ayarlar.PENCERE_ORNEK) / ayarlar.ORNEKLEME_HZ
    girdiler = []
    for _ in range(10):
        x = rng.normal(0, 1.0, (ayarlar.PENCERE_ORNEK, 3))
        x[1500:2000] += 50 * np.sin(2 * np.pi * 3 * t[1500:2000])[:, None] * rng.uniform(0.3, 1, 3)
        girdiler.append(onislem.model_girdisi(x))

    cpu = Calistirici(args.model, saglayici="cpu")
    rapor["cpu"], cpu_cikti = olc(cpu, girdiler, args.tekrar)
    print("CPU :", rapor["cpu"])

    if not tidl_var_mi():
        print("HATA: TIDLExecutionProvider yok. `sudo su` ve `source /opt/t3-edgeai-env` sonrası çalıştırın.",
              file=sys.stderr)
        Path(args.rapor).write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")
        return 1

    tidl = Calistirici(args.model, args.artifacts, saglayici="tidl")
    rapor["tidl_etkin"] = tidl.etkin_saglayicilar
    rapor["tidl"], tidl_cikti = olc(tidl, girdiler, args.tekrar)
    print("TIDL:", rapor["tidl"])
    farklar = [float(np.abs(onislem.softmax_siniflar(a) - onislem.softmax_siniflar(b)).max())
               for a, b in zip(tidl_cikti, cpu_cikti)]
    rapor["olasilik_farki_maks"] = round(max(farklar), 5)
    rapor["logit_farki_maks"] = round(max(float(np.abs(a - b).max()) for a, b in zip(tidl_cikti, cpu_cikti)), 5)
    rapor["hizlanma_kat"] = round(rapor["cpu"]["ort_ms"] / rapor["tidl"]["ort_ms"], 2)
    print(f"Hızlanma: {rapor['hizlanma_kat']}x  olasılık farkı (maks): {rapor['olasilik_farki_maks']}")

    Path(args.rapor).write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Rapor:", args.rapor)
    return 0


if __name__ == "__main__":
    sys.exit(main())
