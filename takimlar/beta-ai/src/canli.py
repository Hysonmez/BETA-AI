#!/usr/bin/env python3
"""OxiGuard canlı çıkarım servisi (T3-GEM-O1 üzerinde çalışır).

Sensör satırlarını (10 Hz, `ozellik.SUTUNLAR` sırasıyla) UDP üzerinden JSON dizi olarak alır,
son 64 satırlık pencereyle her satırda modeli çalıştırır ve kararı gönderene geri yollar:

    {"sira": n, "olasilik": [p_temiz, p_sicrama, p_suruklenme, p_gecikme], "karar": "...",
     "gecikme_ms": 1.2, "saglayici": "TIDLExecutionProvider|CPUExecutionProvider", "kart": "t3-gem-o1"}

Veri kaynağı: oxipilot uçuş kontrolcüsü (R5F üzerinde embassy-k3, kart üstü ICM-20948 IMU ve
LPS22DF barometre, UART'taki GNSS alıcısı) → k3-bridge, ya da demo için PC'deki oxipilot
simülatörü. Kaynak ne olursa olsun çıkarım burada, kart üzerinde yapılır.

    python3 src/canli.py --model model/oxiguard.onnx --port 15000
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cikarim import oturum_ac  # noqa: E402
from ozellik import PENCERE, SUTUNLAR, model_girdisi  # noqa: E402

SINIFLAR = ["temiz", "sicrama", "suruklenme", "gecikme"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path(__file__).resolve().parents[1] / "model" / "oxiguard.onnx")
    p.add_argument("--port", type=int, default=15000)
    a = p.parse_args()

    ot, saglayici = oturum_ac(a.model)
    giris = ot.get_inputs()[0].name
    kart = socket.gethostname()
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("0.0.0.0", a.port))
    print(f"OxiGuard dinliyor: udp/{a.port}, sağlayıcı {saglayici}, kart {kart}", flush=True)

    tampon: collections.deque = collections.deque(maxlen=PENCERE)
    sira = 0
    while True:
        veri, adres = s.recvfrom(65536)
        mesaj = json.loads(veri)
        if mesaj.get("sifirla"):
            tampon.clear()
            continue
        tampon.append(np.asarray(mesaj["satir"], dtype=np.float32))
        sira += 1
        cevap = {"sira": sira, "kart": kart, "saglayici": saglayici, "t": mesaj.get("t")}
        if len(tampon) == PENCERE:
            x = model_girdisi([np.stack(tampon)])
            t0 = time.perf_counter()
            logit = ot.run(None, {giris: x})[0][0]
            cevap["gecikme_ms"] = (time.perf_counter() - t0) * 1000.0
            e = np.exp(logit - logit.max())
            olas = e / e.sum()
            cevap["olasilik"] = [round(float(v), 4) for v in olas]
            cevap["karar"] = SINIFLAR[int(olas.argmax())]
            if sira % 10 == 0:
                print(f"t={mesaj.get('t', 0):6.1f}s  karar={cevap['karar']:<11} "
                      f"P(spoof)={1 - olas[0]:.2f}  çıkarım={cevap['gecikme_ms']:.2f} ms  [{saglayici}]",
                      flush=True)
        s.sendto(json.dumps(cevap).encode(), adres)


if __name__ == "__main__":
    assert len(SUTUNLAR) == 21
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    main()
