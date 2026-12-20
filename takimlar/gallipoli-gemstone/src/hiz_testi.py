"""Modelin saf çıkarım hızını ölçer (rastgele girdi, 100 çıkarım).

Kartta:  sudo python3 -m src.hiz_testi          # TIDL
         sudo python3 -m src.hiz_testi --cpu    # yalnız CPU karşılaştırması
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from .derinlik import DerinlikTahmini


def main() -> None:
    a = argparse.ArgumentParser(description="Saf çıkarım hızı")
    a.add_argument("--cpu", action="store_true")
    model = DerinlikTahmini(cpu_zorla=a.parse_args().cpu)
    x = np.random.default_rng(0).random((1, 3, *model.boyut), dtype=np.float32)
    for _ in range(5):
        model.ham_cikarim(x)
    t = time.perf_counter()
    for _ in range(100):
        model.ham_cikarim(x)
    ms = (time.perf_counter() - t) * 10
    print(f"{model.saglayici}: {ms:.1f} ms, {1000 / ms:.1f} FPS")


if __name__ == "__main__":
    main()
