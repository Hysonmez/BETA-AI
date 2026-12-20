"""Sadece sensör dosyalarını alır. Her birini aynı sabitle() yoluyla işler."""

import csv
from pathlib import Path
import re
import sys
from time import perf_counter_ns

from src.izleme import paket_oku, sabitle
from src.kaynak import Dosya
from src.tahmin import basitler


def girdi_oku(yol):
    with yol.open(encoding="utf-8", newline="") as f:
        okuyucu = Dosya(f)
        gecmis = [okuyucu.oku() for _ in range(60)]
        if gecmis[0].saniye != 0 or next(okuyucu.satir, None) is not None:
            raise ValueError(f"{yol.name}: tam olarak 0..59 saniye gerekli.")
        return gecmis


def calistir(girdi, cikti):
    dosyalar = sorted(girdi.iterdir())
    if not 1 <= len(dosyalar) <= 500:
        raise ValueError("1–500 girdi gerekli.")
    paket = paket_oku()
    satirlar = []
    for yol in dosyalar:
        if not yol.is_file() or yol.is_symlink() or not re.fullmatch(r"[a-z0-9_-]+\.csv", yol.name):
            raise ValueError("Beklenmeyen girdi dosyası.")
        gecmis = girdi_oku(yol)
        basla = perf_counter_ns()
        s = sabitle(gecmis, paket)
        ms = (perf_counter_ns() - basla) / 1e6
        b = basitler([(o.temp, o.rh) for o in gecmis])
        satirlar.append([yol.name, b["son"], b["ortalama10"], b["trend30"], ms,
                         *s.araliklar[-1], " / ".join(s.uyarilar), *s.egri])
    with cikti.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dosya_adi", "son", "ortalama10", "trend30", "ms", "alt30", "ust30",
                    "uyari", *(f"rh_{h:02}" for h in range(1, 31))])
        w.writerows(satirlar)


if __name__ == "__main__":
    calistir(Path(sys.argv[1]), Path(sys.argv[2]))
