"""Aynı görüntüde TIDL oturumunu ve yalnız CPU'yu ayrı ayrı ölç."""
import json
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np

from boru import akis
from ortak import ESIK, ASAMALAR, Komut, Uygulama, baslat, goruntuler, oku


def olc(a, cpu, kanal, sinir):
    try:
        kare = oku(a.goruntu or goruntuler(a.model.parent / "test-seti/goruntuler")[0])
        uygulama = Uygulama(a.model, cpu, cift=not cpu)
        for _ in range(1 if cpu else 3):
            uygulama.calistir(kare, a.esik)
        yarim = min(a.saniye, sinir - monotonic() - 1) / 2
        son = monotonic() + yarim
        sureler = []
        while monotonic() < son:
            sureler.append(uygulama.calistir(kare, a.esik)[-1])
        if not sureler:
            raise RuntimeError("Isınma süresi sınırı aştı.")
        sonuc = {"kare": len(sureler), "oturum": uygulama.etiket}
        for ad, sure in zip(ASAMALAR, np.transpose(sureler)):
            sonuc[ad] = {"ort_ms": float(np.mean(sure)), "p95_ms": float(np.percentile(sure, 95))}
        sonuc["esik"] = a.esik
        sonuc["nms_oncesi_aday"] = uygulama.aday_sayisi
        sonuc["fps_ardisik"] = 1000 / float(np.sum(sureler, axis=1).mean())

        if cpu:  # Kare başına yaklaşık 5 sn, boru hattı süre sınırına sığmaz
            kanal.send(sonuc)
            return

        def kaynak():
            while monotonic() < bas + yarim:
                yield kare, 0

        with uygulama.boru_olcumu():
            bas = monotonic()
            adet = sum(1 for _ in akis(uygulama, kaynak(), a.esik))
            if not adet:
                raise RuntimeError("Boru hattında kare tamamlanamadı.")
            sonuc["fps_boru_hatti"] = adet / (monotonic() - bas)
        sonuc["kare_boru_hatti"] = adet
        kanal.send(sonuc)
    except Exception as hata:
        kanal.send({"hata": str(hata)})


def main():
    p = Komut(__doc__)
    p.add_argument("--goruntu", type=Path, help="Varsayılan olarak test setinin ilk görüntüsü")
    p.add_argument("--saniye", type=int, default=30, help="İki ölçüme eşit bölünen toplam süre (1-60 saniye)")
    p.add_argument("--esik", type=float, default=ESIK, help="Güven eşiği (canlı gösterim için 0.4)")
    p.add_argument("--sonuc", type=Path, default=Path("olcum.json"))
    a = p.parse_args()
    if not 1 <= a.saniye <= 60:
        raise ValueError("Süre 1 ile 60 saniye arasında olmalı.")
    if not 0 <= a.esik <= 1:
        raise ValueError("Eşik 0 ile 1 arasında olmalı.")
    rapor = {}
    for cpu in ([True] if a.cpu else [False, True]):
        ad = "cpu" if cpu else "tidl"
        al, ver = mp.Pipe(False)
        son = monotonic() + 60
        isci = mp.Process(target=olc, args=(a, cpu, ver, son))
        isci.start()
        # Başlatma ve ısınma dahil süreyi sınırla.
        isci.join(max(0, son - monotonic()))
        if isci.is_alive():
            isci.kill()
            isci.join()
        rapor[ad] = al.recv() if al.poll() else {"hata": "Ölçüm tamamlanamadı."}
        al.close()
        ver.close()
    metin = json.dumps(rapor, indent=2, ensure_ascii=False, allow_nan=False)
    print(metin)
    a.sonuc.write_text(metin + "\n", encoding="utf-8")
    if any("hata" in v for v in rapor.values()):
        raise RuntimeError("Ölçüm eksik. Ayrıntılar sonuç dosyasında.")


if __name__ == "__main__":
    baslat(main)
