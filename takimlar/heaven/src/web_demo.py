"""Tarayıcı üzerinden demo: kart üzerinde çalışan küçük bir web sunucusu.

Çıkarımın tamamı kartta yapılır; tarayıcı yalnızca sonucu gösterir. Sayfa dışarıdan
hiçbir dosya yüklemez (internetsiz çalışır). Yalnızca Python standart kütüphanesi,
numpy, Pillow ve onnxruntime kullanır.

İki mod:
  1. Canlı akış: eğitimde kullanılmamış bir günün panel kareleri zaman sırasıyla kartta
     işlenir; tahmin edilen ve ölçülen güç kaybı eğri olarak gösterilir.
  2. Görsel yükle: bir panel görüntüsü yüklenir, kart tahmin eder (ek test aracı).

Kartta çalıştırma:
    sudo su
    source /opt/t3-edgeai-env
    python3 src/web_demo.py --kareler ~/demo --model model
Görüntüleme:
    - Kartın masaüstündeki tarayıcıda: http://localhost:8080
    - Kendi bilgisayarınızdan SSH tüneliyle:
        ssh -p 2222 -L 8080:localhost:8080 <kullanici>@<sunucu>
      sonra tarayıcıda http://localhost:8080
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cikarim import Tahminci  # noqa: E402
from onisleme import GIRIS_BOYUTU, tensore_cevir  # noqa: E402
from panel_bolme import analiz as genis_analiz  # noqa: E402
from veri_adi import coz  # noqa: E402

ESIK = 10.0
EN_BUYUK_YUKLEME = 10 * 1024 * 1024


def kart_adi() -> str:
    yol = Path("/proc/device-tree/model")
    try:
        return yol.read_bytes().decode(errors="ignore").strip("\x00 \n") or socket.gethostname()
    except OSError:
        return socket.gethostname()


def goruntu_baytlardan(veri: bytes, boyutlandir: bool = True) -> np.ndarray:
    with Image.open(io.BytesIO(veri)) as img:
        img = img.convert("RGB")
        if boyutlandir and img.size != (GIRIS_BOYUTU, GIRIS_BOYUTU):
            img = img.resize((GIRIS_BOYUTU, GIRIS_BOYUTU), Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8)


class Uygulama:
    def __init__(self, model: Path, kareler: Path | None, adim: int) -> None:
        self.tahminci = Tahminci(model)
        self.kilit = threading.Lock()
        self.kart = kart_adi()
        self.kareler = []
        if kareler and kareler.is_dir():
            adaylar = [q for q in kareler.iterdir() if coz(q.name)]
            self.kareler = sorted(adaylar, key=lambda q: coz(q.name).zaman)[::adim]
        print(f"Akış için {len(self.kareler)} kare hazır.", file=sys.stderr)

    def tahmin(self, goruntu: np.ndarray) -> tuple[float, float, float | None, bool]:
        tensor = tensore_cevir(goruntu)
        with self.kilit:
            t0 = time.perf_counter()
            y, benzerlik, destek = self.tahminci.ayrintili(tensor)
            return y, (time.perf_counter() - t0) * 1000, benzerlik, destek

    def bilgi(self) -> dict:
        return {"kart": self.kart, "saglayici": self.tahminci.saglayici,
                "tidl": self.tahminci.tidl, "kare_sayisi": len(self.kareler), "esik": ESIK}


def yanit(y: float, ms: float, benzerlik: float | None, destek: bool, uyg: Uygulama) -> dict:
    return {"tahmin": round(y, 2), "ms": round(ms, 2), "karar": bool(destek and y >= ESIK),
            "desteklenir": bool(destek),
            "benzerlik": None if benzerlik is None else round(benzerlik, 3),
            "saglayici": uyg.tahminci.saglayici}


class Isleyici(BaseHTTPRequestHandler):
    uyg: Uygulama

    def _json(self, veri: dict, kod: int = 200) -> None:
        govde = json.dumps(veri, ensure_ascii=False).encode()
        self.send_response(kod)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(govde)))
        self.end_headers()
        self.wfile.write(govde)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/":
            govde = SAYFA.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(govde)))
            self.end_headers()
            self.wfile.write(govde)
        elif self.path == "/api/bilgi":
            self._json(self.uyg.bilgi())
        elif self.path.startswith("/api/akis/"):
            try:
                i = int(self.path.rsplit("/", 1)[1])
                kare = self.uyg.kareler[i % len(self.uyg.kareler)]
            except (ValueError, ZeroDivisionError):
                self._json({"hata": "akış için kare yok"}, 404)
                return
            veri = kare.read_bytes()
            kayit = coz(kare.name)
            self._json({**yanit(*self.uyg.tahmin(goruntu_baytlardan(veri)), self.uyg), "olculen": round(kayit.kayip_yuzde, 2),
                        "zaman": kayit.zaman.strftime("%Y-%m-%d %H:%M:%S"),
                        "goruntu": base64.b64encode(veri).decode()})
        else:
            self._json({"hata": "bulunamadı"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/tahmin":
            self._json({"hata": "bulunamadı"}, 404)
            return
        uzunluk = int(self.headers.get("Content-Length", 0))
        if not 0 < uzunluk <= EN_BUYUK_YUKLEME:
            self._json({"hata": "görüntü boş ya da 10 MB'tan büyük"}, 400)
            return
        try:
            veri = self.rfile.read(uzunluk)
            goruntu = goruntu_baytlardan(veri)
        except Exception:
            self._json({"hata": "görüntü okunamadı (jpg/png yükleyin)"}, 400)
            return
        sonuc = yanit(*self.uyg.tahmin(goruntu), self.uyg)
        if not sonuc["desteklenir"]:
            # Yakın çekim tek panel değil: iki aşamalı deneysel analiz (panel bölme + kir ölçümü)
            sonuc["genis"] = genis_analiz(goruntu_baytlardan(veri, boyutlandir=False))
        self._json(sonuc)

    def log_message(self, *args) -> None:
        pass


SAYFA = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Güneş Paneli Kirlenme Kaynaklı Güç Kaybı – T3-GEM-O1</title>
<style>
:root{--bg:#14161a;--kart:#1d2026;--cizgi:#2c3038;--yazi:#e8eaed;--soluk:#9aa0a6;--yesil:#5fc06b;--turuncu:#f5a623;--kirmizi:#e5534b}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,Segoe UI,Arial,sans-serif;background:var(--bg);color:var(--yazi)}
header{padding:16px 24px;border-bottom:1px solid var(--cizgi);display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px}
h1{font-size:20px;margin:0}#durum{font-size:13px;color:var(--soluk)}#durum b{color:var(--yazi)}
.sekmeler{display:flex;gap:8px;padding:16px 24px 0}.sekmeler button{background:var(--kart);color:var(--yazi);border:1px solid var(--cizgi);padding:8px 16px;border-radius:8px;cursor:pointer;font-size:14px}
.sekmeler button.aktif{border-color:var(--turuncu);color:var(--turuncu)}
main{padding:16px 24px;display:grid;grid-template-columns:minmax(260px,400px) 1fr;gap:16px}
@media(max-width:800px){main{grid-template-columns:1fr}}
.kutu{background:var(--kart);border:1px solid var(--cizgi);border-radius:12px;padding:16px}
img#panel{width:100%;aspect-ratio:1;object-fit:contain;image-rendering:pixelated;border-radius:8px;background:#000;display:block}
.degerler{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px}
.deger{background:var(--bg);border-radius:8px;padding:12px}.deger small{color:var(--soluk);font-size:12px}.deger div{font-size:28px;font-weight:600;margin-top:4px}
#karar{margin-top:12px;padding:10px;border-radius:8px;text-align:center;font-weight:600}
.ok{background:rgba(95,192,107,.15);color:var(--yesil)}.notr{background:rgba(154,160,166,.15);color:var(--soluk);font-weight:500;font-size:14px}.uyari{background:rgba(229,83,75,.15);color:var(--kirmizi)}
canvas{width:100%;height:340px;display:block}.efsane{font-size:13px;color:var(--soluk);margin-bottom:8px}
.efsane span{display:inline-block;width:12px;height:3px;margin:0 6px 3px 12px;vertical-align:middle}
.kontroller{display:flex;gap:8px;margin-top:12px;align-items:center;flex-wrap:wrap}.kontroller button{background:var(--turuncu);color:#000;border:0;padding:8px 16px;border-radius:8px;font-weight:600;cursor:pointer}
#bilgiNotu{font-size:12px;color:var(--soluk);margin-top:12px;line-height:1.5}
#yukleAlani{border:2px dashed var(--cizgi);border-radius:8px;padding:24px;text-align:center;color:var(--soluk);cursor:pointer;margin-top:12px}
.gizli{display:none}
</style></head><body>
<header><h1>Güneş Paneli Kirlenme Kaynaklı Güç Kaybı Tahmini</h1><div id="durum">Bağlanıyor…</div></header>
<div class="sekmeler"><button id="sAkis" class="aktif">Canlı akış</button><button id="sYukle">Görsel yükle</button></div>
<main>
 <section class="kutu">
  <img id="panel" alt="Panel görüntüsü">
  <div class="degerler">
   <div class="deger"><small id="etiket">Tahmin (T3-GEM-O1)</small><div id="tahmin">–</div></div>
   <div class="deger" id="olculenKutu"><small>Ölçülen</small><div id="olculen">–</div></div>
  </div>
  <div id="karar" class="ok">–</div>
  <div id="akisKontrol" class="kontroller"><button id="oynat">Başlat</button><span id="zaman" style="color:var(--soluk);font-size:13px"></span></div>
  <div id="yukleKontrol" class="gizli"><div id="yukleAlani">Panel görüntüsü seçmek için tıklayın ya da buraya sürükleyin</div><input id="dosya" type="file" accept="image/*" class="gizli"></div>
 </section>
 <section class="kutu">
  <div class="efsane"><span style="background:var(--yesil)"></span>Ölçülen <span style="background:var(--turuncu)"></span>Tahmin <span style="background:var(--kirmizi);height:1px"></span>Temizlik eşiği (%10)</div>
  <canvas id="grafik"></canvas>
  <div id="bilgiNotu"></div>
 </section>
</main>
<script>
const $=id=>document.getElementById(id);let bilgi={},calisiyor=false,sira=0,olc=[],tah=[];const MAKS=240;
async function bilgiAl(){bilgi=await (await fetch('/api/bilgi')).json();
 $('durum').innerHTML=`Kart: <b>${bilgi.kart}</b> · Sağlayıcı: <b>${bilgi.saglayici}</b>${bilgi.tidl?'':' (CPU)'} · <span id="hiz"></span>`;
 $('bilgiNotu').textContent=`Çıkarımın tamamı kartta yapılır. Canlı akış modunda eğitimde kullanılmamış bir güne ait ${bilgi.kare_sayisi} panel karesi zaman sırasıyla kartta işlenir; "Ölçülen" değer veri setindeki fiziksel güç ölçümüdür.`}
function goster(r){
 $('etiket').textContent='Tahmin (T3-GEM-O1)';
 if(!r.desteklenir&&r.genis&&r.genis.panel_bulundu){const g=r.genis;$('panel').src='data:image/jpeg;base64,'+g.gorsel;
  $('etiket').textContent='Görsel kirlilik indeksi';$('tahmin').textContent='%'+g.kirlilik_indeksi.toFixed(1);
  $('karar').className=g.karar?'uyari':'ok';
  $('karar').innerHTML=(g.karar?'TEMİZLİK ÖNERİLİR':'Paneller temiz görünüyor')+`<div style="font-weight:400;font-size:12px;margin-top:6px">Geniş çekim algılandı (deneysel): paneller ayrıldı (görüntünün %${g.panel_orani.toFixed(0)}'i), kir yalnızca panel yüzeyinde ölçüldü. Bu bir güç kaybı tahmini değildir.</div>`}
 else if(!r.desteklenir){$('tahmin').textContent='–';$('karar').className='notr';
  $('karar').textContent='Desteklenmeyen görüntü: panel bulunamadı ya da görüntü eğitim koşullarına uymuyor. Öneri verilmez.'}
 else{$('tahmin').textContent='%'+r.tahmin.toFixed(1);
 $('karar').className=r.karar?'uyari':'ok';$('karar').textContent=r.karar?'TEMİZLİK ÖNERİLİR':'Panel temiz kabul edilir'}
 const h=$('hiz');if(h)h.textContent=`çıkarım ${r.ms.toFixed(1)} ms (${(1000/Math.max(r.ms,.001)).toFixed(0)} FPS)`}
function ciz(){const c=$('grafik'),o=window.devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;c.width=w*o;c.height=h*o;const g=c.getContext('2d');g.scale(o,o);
 const sol=44,ust=10,alt=24,sag=10,W=w-sol-sag,H=h-ust-alt,ymax=Math.max(30,...olc,...tah)*1.1,Y=v=>ust+H-H*Math.min(v,ymax)/ymax,X=i=>sol+W*i/(MAKS-1);
 g.font='12px system-ui';g.fillStyle='#9aa0a6';g.strokeStyle='#2c3038';
 for(let v=0;v<=ymax;v+=ymax>60?20:10){g.beginPath();g.moveTo(sol,Y(v));g.lineTo(sol+W,Y(v));g.stroke();g.fillText('%'+v,4,Y(v)+4)}
 g.strokeStyle='#e5534b';g.setLineDash([4,4]);g.beginPath();g.moveTo(sol,Y(bilgi.esik||10));g.lineTo(sol+W,Y(bilgi.esik||10));g.stroke();g.setLineDash([]);
 for(const [s,r] of [[olc,'#5fc06b'],[tah,'#f5a623']]){if(s.length<2)continue;g.strokeStyle=r;g.lineWidth=2;g.beginPath();const k=MAKS-s.length;s.forEach((v,i)=>i?g.lineTo(X(k+i),Y(v)):g.moveTo(X(k+i),Y(v)));g.stroke();g.lineWidth=1}}
async function adim(){if(!calisiyor)return;try{const r=await (await fetch('/api/akis/'+sira)).json();if(r.hata){$('zaman').textContent=r.hata;calisiyor=false;return}
 sira++;$('panel').src='data:image/jpeg;base64,'+r.goruntu;$('olculen').textContent='%'+r.olculen.toFixed(1);$('zaman').textContent=r.zaman;
 olc.push(r.olculen);tah.push(r.tahmin);if(olc.length>MAKS){olc.shift();tah.shift()}goster(r);ciz()}catch(e){$('zaman').textContent='Bağlantı hatası'}
 setTimeout(adim,120)}
$('oynat').onclick=()=>{calisiyor=!calisiyor;$('oynat').textContent=calisiyor?'Duraklat':'Devam';if(calisiyor)adim()};
function sekme(akis){$('sAkis').classList.toggle('aktif',akis);$('sYukle').classList.toggle('aktif',!akis);$('akisKontrol').classList.toggle('gizli',!akis);$('yukleKontrol').classList.toggle('gizli',akis);$('olculenKutu').style.visibility=akis?'visible':'hidden';if(!akis){calisiyor=false;$('oynat').textContent='Devam'}}
$('sAkis').onclick=()=>sekme(true);$('sYukle').onclick=()=>sekme(false);
async function yukle(f){if(!f)return;$('panel').src=URL.createObjectURL(f);$('tahmin').textContent='…';
 const r=await (await fetch('/api/tahmin',{method:'POST',headers:{'Content-Type':f.type||'application/octet-stream'},body:f})).json();
 if(r.hata){$('karar').className='uyari';$('karar').textContent=r.hata;return}goster(r)}
$('yukleAlani').onclick=()=>$('dosya').click();$('dosya').onchange=e=>yukle(e.target.files[0]);
$('yukleAlani').ondragover=e=>e.preventDefault();$('yukleAlani').ondrop=e=>{e.preventDefault();yukle(e.dataTransfer.files[0])};
window.onresize=ciz;bilgiAl().then(ciz);
</script></body></html>
"""


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path(__file__).resolve().parents[1] / "model")
    p.add_argument("--kareler", type=Path, default=None, help="canlı akış için demo kareleri")
    p.add_argument("--adim", type=int, default=6, help="her N. kare (5 sn'lik kayıtları hızlandırır)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args()

    Isleyici.uyg = Uygulama(args.model, args.kareler, args.adim)
    sunucu = ThreadingHTTPServer((args.host, args.port), Isleyici)
    print(f"Web demo: http://{args.host}:{args.port}  (durdurmak için Ctrl+C)", file=sys.stderr)
    try:
        sunucu.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        sunucu.server_close()
        Isleyici.uyg.tahminci.kapat()
    return 0


if __name__ == "__main__":
    sys.exit(main())
