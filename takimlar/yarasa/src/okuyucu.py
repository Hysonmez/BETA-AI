"""WAV ve ham kayıt okuyucuları, yalnızca numpy ile.

Değerlendirme hattı dosya okur; canlı uygulama `arecord`tan ham akış okur. İki yol da
[-1, 1] aralığında float32 örnek döndürür.

Canlı kayıt S24_LE kullanır: McASP kartı yalnızca S16_LE ve S24_LE sunar ve S16,
sürücünün dolu 24-bit slotu döndürmesine yol açıp işareti ve MSB'yi bozar (T3 Gemstone
O1'de ölçüldü, 2026-12-12).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np


def _wav_chunklari(ham: bytes, yol: str | Path) -> tuple[int, int, int, bytes]:
    """RIFF/WAVE içeriğini çözer -> (kanal, örnekleme oranı, örnek baytı, veri).

    Belirleyici alan block-align'dır. arecord'un S24_LE çıktısı 24 bit bildirir ama
    örnek başına dört bayt saklar; Python'un wave modülü bildirilen genişliğe güvenip
    yanlış kare sayısı verir.
    """
    if len(ham) < 12 or ham[:4] != b"RIFF" or ham[8:12] != b"WAVE":
        raise ValueError(f"RIFF/WAVE degil: {yol}")

    kanal = sr = bayt = None
    i = 12
    while i + 8 <= len(ham):
        cid = ham[i:i + 4]
        boy = int.from_bytes(ham[i + 4:i + 8], "little")
        govde = ham[i + 8:i + 8 + boy]
        if cid == b"fmt ":
            if len(govde) < 14:
                raise ValueError(f"bozuk fmt chunk: {yol}")
            kanal = int.from_bytes(govde[2:4], "little")
            sr = int.from_bytes(govde[4:8], "little")
            blok = int.from_bytes(govde[12:14], "little")
            bayt = blok // kanal if kanal else 0
        elif cid == b"data":
            if not kanal or not sr or not bayt:
                raise ValueError(f"data, gecerli fmt'ten once: {yol}")
            return kanal, sr, bayt, govde
        i += 8 + boy + (boy & 1)
    raise ValueError(f"data chunk yok: {yol}")


def oku_wav(yol: str | Path) -> tuple[np.ndarray, int]:
    """PCM WAV dosyası okur -> (float32 örnekler, örnekleme oranı).

    Çok kanallı dosyalar (kare, kanal), mono dosyalar (kare,) olarak döner.
    """
    with open(yol, "rb") as f:
        ham = f.read()
    kanal, sr, genislik, ham = _wav_chunklari(ham, yol)
    tam = len(ham) - len(ham) % (kanal * genislik)
    ham = ham[:tam]

    if genislik == 2:
        veri = np.frombuffer(ham, dtype="<i2").astype(np.float32) / 32768.0
    elif genislik == 3:
        # S24_LE: 3 bayta paketlenmiş 24-bit örnekler, işareti elle genişletilir.
        ham = np.frombuffer(ham, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        deger = ham[:, 0] | (ham[:, 1] << 8) | (ham[:, 2] << 16)
        deger = np.where(deger & 0x800000, deger - 0x1000000, deger)
        veri = deger.astype(np.float32) / 8388608.0
    elif genislik == 4:
        # Örnek başına dört baytı paylaşan iki olası yerleşim var. arecord'un S24_LE
        # çıktısı 24 geçerli biti alt üç baytta tutar ve üst bayt sıfırdır; gerçek bir
        # S32 dosyası işaret genişletir, yani negatiflerde üst bayt 0xff olur.
        isaretli = np.frombuffer(ham, dtype="<i4")
        if np.all((isaretli >> 24) == 0):
            deger = isaretli & 0xFFFFFF
            deger = np.where(deger & 0x800000, deger - 0x1000000, deger)
            veri = deger.astype(np.float32) / 8388608.0
        else:
            veri = isaretli.astype(np.float32) / 2147483648.0
    elif genislik == 1:
        veri = (np.frombuffer(ham, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"desteklenmeyen ornek genisligi: {genislik} bayt ({yol})")

    if kanal > 1:
        veri = veri.reshape(-1, kanal)
    return veri, sr


def mono(x: np.ndarray) -> np.ndarray:
    """(kare, kanal) dizisini (kare,) dizisine indirger."""
    return x.mean(axis=1) if x.ndim == 2 else np.asarray(x, dtype=np.float32)


def kanal_sec(x: np.ndarray) -> np.ndarray:
    """Çok kanallı kayıttan en yüksek enerjili kanalı seçer.

    Sınıflandırma için kanalları **ortalamak yanlış**: mikrofonlar arasındaki
    birkaç örneklik varış farkı, ortalamada yüksek frekansları söndürür (comb
    filtre). Ölçüm 2026-12-12, RW-DAD 8 kanal: ortalama tepe -14 dBFS, tek kanal
    -3 dBFS. Model tek kanal üzerinde eğitilir; burada en güçlü kanal seçilir.
    """
    if x.ndim == 1:
        return np.asarray(x, dtype=np.float32)
    guc = np.mean(np.asarray(x, dtype=np.float64) ** 2, axis=0)
    return np.asarray(x[:, int(np.argmax(guc))], dtype=np.float32)


def kayit_baslat(aygit: str, sr: int, kanal: int) -> subprocess.Popen:
    """`arecord`u stdout'a ham S24_LE akıtacak şekilde başlatır."""
    komut = [
        "arecord", "-q", "-D", aygit, "-t", "raw", "-f", "S24_LE",
        "-r", str(sr), "-c", str(kanal), "-",
    ]
    return subprocess.Popen(komut, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            bufsize=sr * kanal * 4)


def kayittan_oku(surec: subprocess.Popen, kare_sayisi: int, kanal: int) -> np.ndarray:
    """Tam `kare_sayisi` kare S24_LE okur ve float32'ye çevirir.

    24 geçerli bit alt üç baytta ve işaret genişletmesi olmadan durur; bu yüzden her
    kelime maskelenip işareti genişletildikten sonra 2**23 ile ölçeklenir.
    """
    beklenen = kare_sayisi * kanal * 4
    parcalar, okunan = [], 0
    while okunan < beklenen:
        parca = surec.stdout.read(beklenen - okunan)
        if not parca:
            break
        parcalar.append(parca)
        okunan += len(parca)
    ham = b"".join(parcalar)
    deger = np.frombuffer(ham[: (len(ham) // 4) * 4], dtype="<i4") & 0xFFFFFF
    deger = np.where(deger & 0x800000, deger - 0x1000000, deger)
    veri = deger.astype(np.float32) / 8388608.0
    if kanal > 1:
        veri = veri.reshape(-1, kanal)
    return veri
