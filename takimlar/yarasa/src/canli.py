"""Canlı mikrofon döngüsü: yakala, sınıflandır, azimut kestir, JSON satırı yaz.

Kart üzerinde `arecord` ile S24_LE ham akış okur; 1.5 s'lik kayan pencereyi
0.2 s'de bir sınıflar ve dört kanal varsa SRP-PHAT ile azimut ekler. Dosyadan
test için `--kaynak dosya.wav` kullanılabilir.

    python src/canli.py --model model/model.onnx --kanal 4
    python src/canli.py --model model/model.onnx --kaynak kayit.wav
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import wave
from collections import Counter, deque
from pathlib import Path

import numpy as np

from dizi import azimut_srp
from model import Siniflandirici
from okuyucu import kanal_sec, kayit_baslat, kayittan_oku, oku_wav

PENCERE_SN = 1.5
HOP_SN = 0.2
ATLA_SN = 1.0

RENKLER = {
    "arka-plan": "\033[2;37m",
    "drone": "\033[1;31m",
    "helikopter": "\033[1;33m",
    "ucak": "\033[1;35m",
}
RENK_SIFIRLA = "\033[0m"


def karar(kanallar: np.ndarray, sr: int, model: Siniflandirici) -> dict:
    """Bir pencere için sınıf ve (varsa) azimut üretir."""
    if kanallar.ndim == 1:
        kanallar = kanallar[:, None]
    olasilik = model.olasilik(kanal_sec(kanallar), sr)
    sinif = model.siniflar[int(np.argmax(olasilik))]
    sonuc = {
        "sinif": sinif,
        "guven": round(float(np.max(olasilik)), 4),
        "olasiliklar": {ad: round(float(p), 4)
                        for ad, p in zip(model.siniflar, olasilik)},
        "azimut": None,
        "azimut_guven": None,
    }
    if kanallar.shape[1] >= 3:
        aci, guven = azimut_srp(kanallar, sr)
        sonuc["azimut"] = round(aci, 1)
        sonuc["azimut_guven"] = round(guven, 3)
    return sonuc


def _yaz(satir: dict, dosya: Path | None, renk: bool = False) -> None:
    metin = json.dumps(satir, ensure_ascii=False)
    if renk:
        kod = RENKLER.get(satir.get("sinif"), "")
        print(f"{kod}{metin}{RENK_SIFIRLA}", flush=True)
    else:
        print(metin, flush=True)
    if dosya is not None:
        with open(dosya, "a", encoding="utf-8") as f:
            f.write(metin + "\n")


def _yumusat(satir: dict, gecmis: deque, n: int, k: int, esik: float,
             ucak_esik: float = 0.60, ucak_margin: float = 0.20) -> None:
    """Ardışık pencerelerde oy/ortalama ile konuşma kaynaklı tek pencere
    sıçramalarını bastırır. Dosya değerlendirmesi bu yolu kullanmaz."""
    if n <= 0:
        return
    gecmis.append(dict(satir["olasiliklar"]))
    while len(gecmis) > n:
        gecmis.popleft()
    adlar = list(satir["olasiliklar"])
    ortalama = {ad: round(sum(p[ad] for p in gecmis) / len(gecmis), 4)
                for ad in adlar}
    satir["olasiliklar"] = ortalama
    if len(gecmis) < n:
        satir["sinif"] = "arka-plan"
        satir["guven"] = ortalama.get("arka-plan", 0.0)
        return
    tepeler = Counter(max(p, key=p.get) for p in gecmis)
    aday = max((ad for ad in adlar if ad != "arka-plan"),
               key=lambda ad: (tepeler[ad], ortalama[ad]))
    if tepeler[aday] >= k and ortalama[aday] >= esik:
        if (aday == "ucak"
                and (ortalama["ucak"] < ucak_esik
                     or ortalama["ucak"] - ortalama["arka-plan"] < ucak_margin)):
            satir["sinif"] = "arka-plan"
            satir["guven"] = ortalama.get("arka-plan", 0.0)
            return
        satir["sinif"] = aday
        satir["guven"] = ortalama[aday]
    else:
        satir["sinif"] = "arka-plan"
        satir["guven"] = ortalama.get("arka-plan", 0.0)


def _kaydet_yaz(parcalar: list[np.ndarray], yol: Path, sr: int, kanal: int) -> None:
    if not parcalar:
        return
    x = np.vstack([p[:, None] if p.ndim == 1 else p for p in parcalar])
    pcm = (np.clip(x, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(yol), "wb") as f:
        f.setnchannels(kanal)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())


def dosyadan(args: argparse.Namespace, model: Siniflandirici) -> int:
    x, sr = oku_wav(args.kaynak)
    if x.ndim == 1:
        x = x[:, None]
    pencere = int(round(PENCERE_SN * sr))
    hop = int(round(HOP_SN * sr))
    if x.shape[0] < pencere:
        x = np.pad(x, ((0, pencere - x.shape[0]), (0, 0)))
    sayac = 0
    gecmis: deque = deque()
    for basla in range(0, x.shape[0] - pencere + 1, hop):
        satir = karar(x[basla:basla + pencere], sr, model)
        _yumusat(satir, gecmis, args.yumusatma, args.oy_esik, args.oy_guven,
                 args.ucak_guven, args.ucak_margin)
        satir["t"] = round(basla / sr, 2)
        _yaz(satir, args.jsonl, args.renk_aktif)
        sayac += 1
        if args.adet and sayac >= args.adet:
            break
    return 0


def _arecord_hatasi(surec: subprocess.Popen) -> str:
    if surec.poll() is None:
        return ""
    try:
        return surec.stderr.read().decode(errors="replace").strip()
    except Exception:
        return ""


class _Akis:
    """FIFO/stdin akışını Popen benzeri arayüzle sarar."""

    def __init__(self, akis) -> None:
        self.stdout = akis

    def poll(self):
        return None

    def terminate(self) -> None:
        pass


def canlidan(args: argparse.Namespace, model: Siniflandirici,
             surec: subprocess.Popen | None = None) -> int:
    if surec is None:
        surec = kayit_baslat(args.aygit, args.sr, args.kanal)
    time.sleep(0.3)
    if surec.poll() is not None:
        print(f"canli: arecord baslatilamadi: {_arecord_hatasi(surec)}",
              file=sys.stderr)
        return 1
    pencere = int(round(PENCERE_SN * args.sr))
    hop = int(round(HOP_SN * args.sr))
    atla = int(round(ATLA_SN * args.sr))
    model_sr = args.gercek_sr or args.sr
    if model_sr != args.sr:
        print(f"gercek ornekleme: {model_sr} Hz (nominal {args.sr})", file=sys.stderr)
    kayit_parcalar: list[np.ndarray] = []
    try:
        while atla > 0:
            parca = kayittan_oku(surec, min(hop, atla), args.kanal)
            if parca.shape[0] == 0:
                print(f"canli: arecord verisi yok: {_arecord_hatasi(surec)}",
                      file=sys.stderr)
                return 1
            kayit_parcalar.append(parca)
            atla -= parca.shape[0]
        tampon = kayittan_oku(surec, pencere, args.kanal)
        if tampon.shape[0] == pencere:
            kayit_parcalar.append(tampon)
        sayac = 0
        gecmis: deque = deque()
        baslangic = time.time()
        while tampon.shape[0] == pencere:
            satir = karar(tampon, model_sr, model)
            _yumusat(satir, gecmis, args.yumusatma, args.oy_esik, args.oy_guven,
                     args.ucak_guven, args.ucak_margin)
            satir["t"] = round(time.time() - baslangic, 2)
            _yaz(satir, args.jsonl, args.renk_aktif)
            sayac += 1
            if args.adet and sayac >= args.adet:
                break
            yeni = kayittan_oku(surec, hop, args.kanal)
            if yeni.shape[0] < hop:
                print(f"canli: arecord akisi kesildi: {_arecord_hatasi(surec)}",
                      file=sys.stderr)
                break
            kayit_parcalar.append(yeni)
            tampon = np.vstack((tampon[hop:], yeni))
    except KeyboardInterrupt:
        pass
    finally:
        surec.terminate()
        if args.kaydet is not None:
            _kaydet_yaz(kayit_parcalar, args.kaydet, args.sr, args.kanal)
    return 0


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="canli siniflandirma ve azimut")
    ayristirici.add_argument("--model", type=Path, default=Path("model/model.onnx"))
    ayristirici.add_argument("--aygit", default="hw:0,0")
    ayristirici.add_argument("--kanal", type=int, default=4, choices=(1, 2, 4))
    ayristirici.add_argument("--sr", type=int, default=16000)
    ayristirici.add_argument("--gercek-sr", type=int, default=0,
                             help="kartin gercek ornekleme orani; 0 ise --sr. "
                                  "T3 Gemstone O1'de olculen deger 15789")
    ayristirici.add_argument("--kaynak", type=Path, default=None,
                             help="dosyadan calistir (kart gerekmez)")
    ayristirici.add_argument("--fifo", type=Path, default=None,
                             help="ayri bir arecord'un yazdigi FIFO'dan oku")
    ayristirici.add_argument("--kaydet", type=Path, default=None,
                             help="canli yakalanan sesi WAV olarak kaydet")
    ayristirici.add_argument("--jsonl", type=Path, default=None)
    ayristirici.add_argument("--adet", type=int, default=0, help="0: sinirsiz")
    ayristirici.add_argument("--yumusatma", type=int, default=7,
                             help="canli oy penceresi; 0 kapatir")
    ayristirici.add_argument("--oy-esik", type=int, default=4,
                             help="oy penceresinde ayni sinif icin en az oy")
    ayristirici.add_argument("--oy-guven", type=float, default=0.50,
                             help="oy penceresinde sinifin ortalama olasiligi")
    ayristirici.add_argument("--ucak-guven", type=float, default=0.60,
                             help="ucak icin ek ortalama olasilik esigi")
    ayristirici.add_argument("--ucak-margin", type=float, default=0.20,
                             help="ucak icin arka plana karsi minimum fark")
    ayristirici.add_argument("--renk", choices=("auto", "her", "kapali"),
                             default="auto",
                             help="terminal renkleri; auto TTY'de acar")
    ayarlar = ayristirici.parse_args()
    ayarlar.renk_aktif = (ayarlar.renk == "her"
                          or (ayarlar.renk == "auto" and sys.stdout.isatty()))

    if ayarlar.kaynak is not None:
        model = Siniflandirici(ayarlar.model)
        if not model.hazir:
            raise SystemExit(f"model yok: {ayarlar.model}")
        print(f"model: {ayarlar.model} · saglayici: {model.saglayici} · "
              f"siniflar: {model.siniflar}", file=sys.stderr)
        return dosyadan(ayarlar, model)

    if ayarlar.fifo is not None:
        model = Siniflandirici(ayarlar.model)
        if not model.hazir:
            raise SystemExit(f"model yok: {ayarlar.model}")
        print(f"model: {ayarlar.model} · saglayici: {model.saglayici} · "
              f"siniflar: {model.siniflar}", file=sys.stderr)
        akis = open(ayarlar.fifo, "rb", buffering=0)
        return canlidan(ayarlar, model, _Akis(akis))

    # TIDL oturumu açıldıktan sonra arecord'u fork etmek kartta canlı akışı
    # kilitliyor (ölçüm, 2026-12-12). Kaydı modelden önce başlatıyoruz;
    # arecord çocuğu TIDL iş parçacıkları yokken fork edilir.
    surec = kayit_baslat(ayarlar.aygit, ayarlar.sr, ayarlar.kanal)
    model = Siniflandirici(ayarlar.model)
    if not model.hazir:
        surec.terminate()
        raise SystemExit(f"model yok: {ayarlar.model}")
    print(f"model: {ayarlar.model} · saglayici: {model.saglayici} · "
          f"siniflar: {model.siniflar}", file=sys.stderr)
    return canlidan(ayarlar, model, surec)


if __name__ == "__main__":
    sys.exit(main())
