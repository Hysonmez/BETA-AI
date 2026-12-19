"""TTPLA (Apache-2.0) veri setinden tel (cable) maskelerini, 4,2 GB'lık zip'i diske indirmeden üretir.

Zip HTTP byte aralıklarıyla (Range) okunur: önce merkez dizin, sonra her görüntü ve etiketi tek tek.
Görüntüler küçültülüp JPEG, tel maskeleri (labelme çokgenleri) PNG olarak yazılır; diskte yalnız sonuç kalır.

  python3 ttpla_akis.py --cikis /root/hattat/ttpla --genislik 1280 [--liste]
"""
import argparse
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

URL = ("https://drive.usercontent.google.com/download?id=1Yz59yXCiPKS0_X4K3x9mW22NLnxjvrr0"
       "&export=download&confirm=t")


class HttpDosyasi(io.RawIOBase):
    """Range istekleriyle okunan, salt-okunur, aranabilir dosya (blok önbellekli)."""

    def __init__(self, url, blok=1 << 20):
        self.url, self.blok, self.konum, self.onbellek = url, blok, 0, {}
        istek = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(istek, timeout=60) as yanit:
            self.boy = int(yanit.headers["Content-Range"].split("/")[1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.konum

    def seek(self, ofs, nereden=0):
        self.konum = {0: ofs, 1: self.konum + ofs, 2: self.boy + ofs}[nereden]
        return self.konum

    def _blok_al(self, no):
        if no not in self.onbellek:
            bas = no * self.blok
            son = min(self.boy, bas + self.blok) - 1
            for deneme in range(5):
                try:
                    istek = urllib.request.Request(self.url, headers={"Range": f"bytes={bas}-{son}"})
                    with urllib.request.urlopen(istek, timeout=120) as yanit:
                        self.onbellek[no] = yanit.read()
                    break
                except OSError:
                    if deneme == 4:
                        raise
            if len(self.onbellek) * self.blok > (32 << 20):  # bağlantı başına en çok ~32 MB önbellek
                self.onbellek.pop(next(iter(self.onbellek)))
        return self.onbellek[no]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.boy - self.konum
        parcalar = []
        while n > 0 and self.konum < self.boy:
            no, ic = divmod(self.konum, self.blok)
            veri = self._blok_al(no)[ic:ic + n]
            parcalar.append(veri)
            self.konum += len(veri)
            n -= len(veri)
        return b"".join(parcalar)

    def readinto(self, b):
        veri = self.read(len(b))
        b[:len(veri)] = veri
        return len(veri)


def isle(zf, jn, goruntu_adi, cikis, genislik):
    ad = Path(jn).stem
    etiket = json.loads(zf.read(jn))
    img = cv2.imdecode(np.frombuffer(zf.read(goruntu_adi), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    olcek = genislik / w
    kucuk = cv2.resize(img, (genislik, round(h * olcek)), interpolation=cv2.INTER_AREA)
    maske = np.zeros(kucuk.shape[:2], np.uint8)
    for sekil in etiket.get("shapes", []):
        if sekil.get("label") == "cable":
            nokta = np.round(np.array(sekil["points"], np.float32) * olcek).astype(np.int32)
            cv2.fillPoly(maske, [nokta], 1)
    cv2.imwrite(str(cikis / "goruntuler" / f"{ad}.jpg"), kucuk, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(cikis / "maskeler" / f"{ad}.png"), maske)
    return 100 * maske.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikis", default="/root/hattat/ttpla")
    ap.add_argument("--genislik", type=int, default=1280)
    ap.add_argument("--isci", type=int, default=6, help="paralel indirme sayısı (her biri ayrı Range bağlantısı)")
    ap.add_argument("--liste", action="store_true", help="yalnız zip içeriğini özetle")
    a = ap.parse_args()

    zf = zipfile.ZipFile(HttpDosyasi(URL))
    adlar = zf.namelist()
    jsonlar = sorted(n for n in adlar if n.endswith(".json"))
    print(f"zip: {len(adlar)} üye, {len(jsonlar)} json; örnek: {adlar[:3]}", flush=True)
    if a.liste:
        return
    cikis = Path(a.cikis)
    (cikis / "goruntuler").mkdir(parents=True, exist_ok=True)
    (cikis / "maskeler").mkdir(parents=True, exist_ok=True)
    goruntuler = {Path(n).stem: n for n in adlar if n.lower().endswith((".jpg", ".png"))}
    isler = [jn for jn in jsonlar if Path(jn).stem in goruntuler
             and not (cikis / "maskeler" / f"{Path(jn).stem}.png").exists()]
    print(f"işlenecek: {len(isler)}", flush=True)

    import threading
    from concurrent.futures import ThreadPoolExecutor
    yerel = threading.local()

    def calis(jn):
        if not hasattr(yerel, "zf"):  # her işçinin kendi bağlantısı ve zip görünümü
            yerel.zf = zipfile.ZipFile(HttpDosyasi(URL, blok=4 << 20))
        return jn, isle(yerel.zf, jn, goruntuler[Path(jn).stem], cikis, a.genislik)

    with ThreadPoolExecutor(a.isci) as havuz:
        for i, (jn, oran) in enumerate(havuz.map(calis, isler)):
            if i % 25 == 0:
                print(f"{i + 1}/{len(isler)} {Path(jn).stem} tel pikseli %{oran or 0:.2f}", flush=True)
    print("bitti", flush=True)


if __name__ == "__main__":
    main()
