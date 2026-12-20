"""Yapay zekâ tam yükteyken uçuş kontrolünün (ArduPilot, A53) etkilenip etkilenmediğini ölçer.

- Gerçek zaman oranı: ArduPilot'un kendi saatinin (SYSTEM_TIME.time_boot_ms) duvar saatine oranı.
  SITL --speedup 1 ile gerçek zamana kilitlidir; işlemci yetmezse oran 1'in altına düşer.
- Mesaj aralığı sapması: 10 Hz istenen SYSTEM_TIME mesajlarının geliş aralıklarının 100 ms'den
  sapması (p95, en yüksek). Zamanlayıcı gecikmesi burada görünür.
- SYS_STATUS.load: ana döngü süresinin kullanılan oranı. Gerçek uçakta (Linux HAL) asıl ölçüdür;
  SITL'de saat yalnız benzetim adımında ilerlediği için hep 0'dır, bilgi için yazılır.
- /proc/stat: aynı süre boyunca her A53 çekirdeğinin kullanımı.

Kullanım (SITL sitl/baslat.sh ile açıkken; ölçüm ayrı MAVLink kapısından: SERIAL2, tcp 5763):
  python3 sitl/dongu_olc.py --sure 60 --etiket bos
  python3 sitl/dongu_olc.py --sure 60 --etiket yapay_zeka_yuklu
Her ölçüm --cikti dosyasına bir JSON satırı olarak eklenir.
"""
import argparse
import json
import socket
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mavlink_mini import MavlinkGonderici, _crc_x25  # noqa: E402

SYS_STATUS = 1
SYSTEM_TIME = 2
CRC_EXTRA = {SYS_STATUS: 124, SYSTEM_TIME: 137}
YUK_BOYU = {SYS_STATUS: 31, SYSTEM_TIME: 12}
MAV_CMD_SET_MESSAGE_INTERVAL = 511
ARALIK_US = 100000  # 10 Hz


def mesajlari_ayikla(veri: bytes):
    """Akıştaki doğrulanmış SYS_STATUS ve SYSTEM_TIME mesajlarını (msgid, yük) ve tüketilen bayt sayısını döndürür.

    Yarım kalan son çerçeve tüketilmez; bir sonraki okumayla birleştirilir.
    """
    mesajlar = []
    i = 0
    while i + 12 <= len(veri):
        if veri[i] != 0xFD:
            i += 1
            continue
        uzunluk, uyumsuz = veri[i + 1], veri[i + 2]
        msgid = veri[i + 7] | veri[i + 8] << 8 | veri[i + 9] << 16
        son = i + 10 + uzunluk + 2 + (13 if uyumsuz & 1 else 0)
        if son > len(veri):
            break
        if msgid in CRC_EXTRA:
            crc = _crc_x25(veri[i + 1:i + 10 + uzunluk])
            crc = _crc_x25(bytes([CRC_EXTRA[msgid]]), crc)
            if crc == struct.unpack_from("<H", veri, i + 10 + uzunluk)[0]:
                # MAVLink v2 sondaki sıfırları kırpar
                mesajlar.append((msgid, veri[i + 10:i + 10 + uzunluk].ljust(YUK_BOYU[msgid], b"\x00")))
        i = son
    return mesajlar, i


def cpu_ornegi():
    with open("/proc/stat") as f:
        return [list(map(int, s.split()[1:])) for s in f if s.startswith("cpu") and s[3] != " "]


def cpu_kullanimi(once, sonra):
    sonuc = []
    for a, b in zip(once, sonra):
        bos = (b[3] + b[4]) - (a[3] + a[4])  # idle + iowait
        toplam = sum(b) - sum(a)
        sonuc.append(round(100.0 * (1 - bos / max(toplam, 1)), 1))
    return sonuc


def yuzdelik(degerler, oran):
    sirali = sorted(degerler)
    return sirali[int(oran * (len(sirali) - 1))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baglanti", default="tcp:127.0.0.1:5763")
    ap.add_argument("--sure", type=float, default=60.0)
    ap.add_argument("--etiket", default="olcum")
    ap.add_argument("--cikti", default="dongu_olcumleri.jsonl")
    a = ap.parse_args()

    mav = MavlinkGonderici(a.baglanti, bosalt=False)
    mav.soket.settimeout(0.5)
    yukler, saatler, son_kalp, tampon = [], [], 0.0, b""  # saatler: (duvar_s, time_boot_ms)
    cpu_once = cpu_ornegi()
    bas = time.time()
    while time.time() - bas < a.sure:
        if time.time() - son_kalp > 1.0:
            mav.heartbeat()
            for msgid in (SYS_STATUS, SYSTEM_TIME):
                mav.komut(MAV_CMD_SET_MESSAGE_INTERVAL, float(msgid), float(ARALIK_US))
            son_kalp = time.time()
        try:
            veri = mav.soket.recv(4096)
        except socket.timeout:
            continue
        if not veri:
            sys.exit("ArduPilot bağlantıyı kapattı")
        simdi = time.monotonic()
        mesajlar, tuketilen = mesajlari_ayikla(tampon + veri)
        tampon = (tampon + veri)[tuketilen:]
        for msgid, yuk in mesajlar:
            if msgid == SYS_STATUS:
                yukler.append(struct.unpack_from("<H", yuk, 12)[0])
            else:
                saatler.append((simdi, struct.unpack_from("<I", yuk, 8)[0]))
    cpu = cpu_kullanimi(cpu_once, cpu_ornegi())

    # Bağlantının ilk saniyelerindeki birikmiş mesajlar aralığı bozar; ilk 2 sn atılır
    saatler = [s for s in saatler if s[0] - saatler[0][0] > 2.0] if saatler else []
    if len(saatler) < 20 or not yukler:
        sys.exit("SYS_STATUS/SYSTEM_TIME gelmedi: SITL açık mı (sitl/baslat.sh), SERIAL2 tcp 5763'te mi?")
    duvar = saatler[-1][0] - saatler[0][0]
    oto = (saatler[-1][1] - saatler[0][1]) / 1000.0
    sapmalar = [abs((b[0] - a_[0]) * 1000 - ARALIK_US / 1000) for a_, b in zip(saatler, saatler[1:])]
    sonuc = {
        "etiket": a.etiket,
        "zaman": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sure_s": a.sure,
        "gercek_zaman_orani": round(oto / duvar, 4),
        "mesaj_araligi_sapma_p95_ms": round(yuzdelik(sapmalar, 0.95), 1),
        "mesaj_araligi_sapma_en_yuksek_ms": round(max(sapmalar), 1),
        "system_time_ornek": len(saatler),
        "ardupilot_load_ort_yuzde": round(sum(yukler) / len(yukler) / 10, 1),
        "ardupilot_load_en_yuksek_yuzde": round(max(yukler) / 10, 1),
        "cekirdek_kullanimi_yuzde": cpu,
    }
    print(json.dumps(sonuc, ensure_ascii=False))
    with open(a.cikti, "a", encoding="utf-8") as f:
        f.write(json.dumps(sonuc, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
