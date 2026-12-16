#!/usr/bin/env python3
"""Canlı demo: mikrofondan 5 sn'lik kayan pencereyle kuş türü tahmini (terminal + isteğe bağlı tarayıcı).

Bağımlılık: Python standart kütüphanesi + numpy + onnxruntime + `arecord` (alsa-utils). Model ve ön işleme
degerlendir.py ile aynıdır; TIDL varsa hızlandırıcı, yoksa CPU kullanılır. Değerlendirmede kullanılmaz.

Örnek:
  arecord -l                                              # cihazı bul (card 1, device 0 → plughw:1,0)
  python3 src/canli.py --cihaz plughw:1,0 --tarayici 8000   # http://localhost:8000
  python3 src/canli.py --dosya kayit.wav                    # mikrofonsuz deneme (32 kHz mono 16-bit)
  python3 src/canli.py --gunluk tespitler.csv               # eşiği geçen tespitleri CSV'ye ekle
  arecord -q -t raw -f S16_LE -c 1 -r 32000 | ssh kart 'cd <takım klasörü> && python3 src/canli.py --stdin'
                                                          # ses başka bilgisayarın mikrofonundan, çıkarım kartta
Karar son --yumusatma pencerenin olasılık ortalamasıyla verilir (1 = kapalı). --gunluk dosyasına yalnız
zaman (ISO 8601), sınıf ve ortalanmış olasılık yazılır (sessiz, belirsiz ve kus_yok yazılmaz); ham ses asla
hiçbir yere kaydedilmez.
Kartın sayfasını başka cihazdan açmak için --adres 0.0.0.0 (sayfa parolasızdır; yalnız güvenilen ağda).
"""
import argparse
import csv
import json
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from degerlendir import oturum_ac, softmax  # noqa: E402
from onisleme import ORNEKLEME_HIZI, PENCERE_ORNEK, girdi, wav_oku  # noqa: E402

TAKIM = Path(__file__).resolve().parents[1]
SAYFA = """<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Gagahertz canlı</title><style>body{font:18px system-ui;max-width:640px;margin:2em auto;padding:0 1em;
background:#101713;color:#eef5f0}h1{font-size:1.1em;color:#9db8a6}#ad{font-size:2.4em;font-weight:700;margin:.2em 0}
.c{background:#24332a;border-radius:6px;margin:.4em 0;position:relative;overflow:hidden}.c i{position:absolute;inset:0;
background:#2f7d4f;width:0}.c span{position:relative;display:block;padding:.4em .7em}small,li{color:#9db8a6}</style>
<h1>Gagahertz · canlı kuş türü tespiti</h1><div id="ad">…</div><div id="l"></div><small id="b"></small>
<ul id="g"></ul><script>
const $=i=>document.getElementById(i);async function y(){try{const d=await(await fetch('durum')).json();
if(d.zaman){$('ad').textContent=d.karar;$('l').replaceChildren(...d.ilk.map(([a,o])=>{const c=document.createElement('div'),
i=document.createElement('i'),s=document.createElement('span');c.className='c';i.style.width=100*o+'%';
s.textContent=a+'  %'+Math.round(100*o);c.append(i,s);return c}));
$('b').textContent=`${d.zaman} · ses ${d.dbfs} dBFS · işlem ${d.ms} ms · ${d.saglayici}`;
$('g').replaceChildren(...d.gecmis.map(x=>{const e=document.createElement('li');e.textContent=x;return e}))}}
catch(e){$('b').textContent='bağlantı yok'}setTimeout(y,500)}y()</script></html>"""


def tur_adlari():
    """docs/tur-adlari.csv (sinif,ad); ad boşsa bilimsel ad kullanılır."""
    yol = TAKIM / "docs" / "tur-adlari.csv"
    if not yol.exists():
        return {}
    with open(yol, encoding="utf-8") as f:
        return {r["sinif"]: r["ad"].strip() for r in csv.DictReader(f) if r["ad"].strip()}


def sunucu_ac(adres, port, durum):
    class Istek(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/durum":
                govde, tur = json.dumps(durum, ensure_ascii=False).encode(), "application/json"
            elif self.path == "/":
                govde, tur = SAYFA.encode(), "text/html"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", f"{tur}; charset=utf-8")
            self.send_header("Content-Length", str(len(govde)))
            self.end_headers()
            self.wfile.write(govde)

        def log_message(self, *a):
            pass

    s = ThreadingHTTPServer((adres, port), Istek)
    threading.Thread(target=s.serve_forever, daemon=True).start()


class Mikrofon:
    """arecord çıktısını (cihaz None ise standart girdiyi) ayrı iş parçacığında okur; çıkarım yavaşlasa da kayıt
    taşmaz, hep en yeni 5 sn işlenir. Ses yalnız bellekteki 5 sn'lik tamponda tutulur."""

    def __init__(self, cihaz):
        self.surec = None
        if cihaz is not None:
            self.surec = subprocess.Popen(["arecord", "-q", "-D", cihaz, "-t", "raw", "-f", "S16_LE", "-c", "1",
                                           "-r", str(ORNEKLEME_HIZI)], stdout=subprocess.PIPE)
        self.akis = self.surec.stdout if self.surec else sys.stdin.buffer
        self.tampon, self.toplam, self.kilit = np.zeros(PENCERE_ORNEK, np.float32), 0, threading.Condition()
        self.bitti = False
        threading.Thread(target=self._oku, daemon=True).start()

    def _oku(self):
        while True:
            ham = self.akis.read(2 * ORNEKLEME_HIZI // 10)
            with self.kilit:
                if not ham:
                    self.bitti = True
                else:
                    x = np.frombuffer(ham[:len(ham) // 2 * 2], "<i2").astype(np.float32) / 32768.0
                    self.tampon = np.concatenate([self.tampon[len(x):], x])
                    self.toplam += len(x)
                self.kilit.notify_all()
            if not ham:
                return

    def pencereler(self, adim):
        hedef = PENCERE_ORNEK
        while True:
            with self.kilit:
                self.kilit.wait_for(lambda: self.bitti or self.toplam >= hedef)
                if self.bitti:
                    if self.surec is None:
                        print("Ses akışı bitti.")
                        return
                    raise SystemExit("Mikrofon akışı kesildi (cihaz adını `arecord -l` ile kontrol edin).")
                x, hedef = self.tampon, self.toplam + adim
            yield x

    def kapat(self):
        if self.surec:
            self.surec.terminate()


def gunluk_ac(yol):
    """CSV'yi ekleme kipinde açar; dosya yoksa (veya boşsa) başlık yazılır."""
    yeni = not Path(yol).exists() or Path(yol).stat().st_size == 0
    f = open(yol, "a", encoding="utf-8", newline="")
    if yeni:
        f.write("zaman,sinif,olasilik\n")
        f.flush()
    return f


def dosya_pencereleri(yol, adim):
    ses = wav_oku(yol)
    for b in range(0, max(1, len(ses) - PENCERE_ORNEK + 1), adim):
        yield ses[b:b + PENCERE_ORNEK]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kaynak = p.add_mutually_exclusive_group()
    kaynak.add_argument("--cihaz", default="default", help="ALSA cihazı, ör. plughw:1,0")
    kaynak.add_argument("--dosya", help="mikrofon yerine WAV")
    kaynak.add_argument("--stdin", action="store_true",
                        help=f"mikrofon yerine standart girdiden ham akış ({ORNEKLEME_HIZI} Hz, mono, S16_LE)")
    p.add_argument("--adim", type=float, default=1.0, help="tahmin aralığı, sn")
    p.add_argument("--esik", type=float, default=0.5, help="bu olasılığın altında 'belirsiz'")
    p.add_argument("--sessiz", type=float, default=-60.0, help="bu seviyenin (dBFS) altında model sonucu gösterilmez")
    p.add_argument("--yumusatma", type=int, default=1, metavar="N",
                   help="son N pencerenin olasılık ortalaması (varsayılan 1 = kapalı)")
    p.add_argument("--gunluk", metavar="DOSYA", help="eşiği geçen tespitleri CSV'ye ekle (ham ses yazılmaz)")
    p.add_argument("--saglayici", choices=["otomatik", "tidl", "cpu"], default="otomatik")
    p.add_argument("--tarayici", type=int, metavar="PORT", help="sonuçları web sayfasında da göster")
    p.add_argument("--adres", default="127.0.0.1", help="sayfanın dinlediği adres")
    a = p.parse_args()
    if a.yumusatma < 1:
        p.error("--yumusatma en az 1 olmalı")

    siniflar = [s.strip() for s in (TAKIM / "model/siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    ad = tur_adlari()
    oturum, saglayici = oturum_ac(TAKIM / "model", a.saglayici)
    giris = oturum.get_inputs()[0].name
    durum = {"zaman": "", "gecmis": []}
    if a.tarayici:
        sunucu_ac(a.adres, a.tarayici, durum)
        print(f"Sayfa: http://{'localhost' if a.adres in ('127.0.0.1', '0.0.0.0') else a.adres}:{a.tarayici}")
    print(f"Sağlayıcı: {saglayici}. İlk tahmin 5 sn sonra. Çıkış: Ctrl+C", flush=True)

    adim = max(1, int(a.adim * ORNEKLEME_HIZI))
    mikrofon = None if a.dosya else Mikrofon(None if a.stdin else a.cihaz)
    son = None
    son_olasiliklar = deque(maxlen=a.yumusatma)
    gunluk = gunluk_ac(a.gunluk) if a.gunluk else None
    try:
        for x in (dosya_pencereleri(a.dosya, adim) if a.dosya else mikrofon.pencereler(adim)):
            t = time.perf_counter()
            o = softmax(oturum.run(None, {giris: girdi(x)})[0])[0]
            ms = (time.perf_counter() - t) * 1e3
            dbfs = 20 * np.log10(max(1e-6, float(np.sqrt(np.mean((x - x.mean()) ** 2)))))
            # Sessiz pencere ortalamaya girmez ve geçmişi siler: sessizlikten sonra eski tür sürüklenmez.
            if dbfs < a.sessiz:
                son_olasiliklar.clear()
            else:
                son_olasiliklar.append(o)
                o = np.mean(son_olasiliklar, axis=0)
            ilk = [(ad.get(siniflar[i], siniflar[i]), round(float(o[i]), 3)) for i in np.argsort(-o)[:3]]
            karar = "sessiz" if dbfs < a.sessiz else ilk[0][0] if ilk[0][1] >= a.esik else "belirsiz"
            zaman = time.strftime("%H:%M:%S")
            tespit = karar not in ("sessiz", "belirsiz") and siniflar[int(np.argmax(o))] != "kus_yok"
            if gunluk and tespit:
                gunluk.write(f"{datetime.now().astimezone().isoformat(timespec='seconds')},"
                             f"{siniflar[int(np.argmax(o))]},{o.max():.3f}\n")
                gunluk.flush()
            if karar != son and karar not in ("sessiz", "belirsiz"):
                durum["gecmis"] = [f"{zaman}  {karar}  %{100 * ilk[0][1]:.0f}"] + durum["gecmis"][:9]
            son = karar
            durum.update(zaman=zaman, karar=karar, ilk=ilk, dbfs=round(dbfs, 1), ms=round(ms, 1), saglayici=saglayici)
            print(f"{zaman} {dbfs:6.1f} dBFS {ms:6.1f} ms | {karar:<26} | "
                  + ", ".join(f"{n} %{100 * v:.0f}" for n, v in ilk), flush=True)
    except KeyboardInterrupt:
        print()
    finally:
        if mikrofon:
            mikrofon.kapat()
        if gunluk:
            gunluk.close()


if __name__ == "__main__":
    main()
