#!/usr/bin/env python3
"""KulakNöbet live demo screen: same pipeline as src/canli.py, shown full-screen in a browser.

  sudo su; source /opt/t3-edgeai-env; cd takimlar/kulaknobet
  python3 src/canli_ekran.py                       # Lark / first USB card, page on http://127.0.0.1:8765
  python3 src/canli_ekran.py --dosya kayit.wav --sr 48000   # replay a WAV (rehearsal without the mic)
  # on the board's desktop (as the desktop user, not root):
  firefox --kiosk http://127.0.0.1:8765

Capture, energy gate, log-mel, TIDL model and k-of-n + hysteresis alarm are the same code as canli.py
(Halka/Yakalama from canli.py, src/yumusatma.py, src/esik.json). The page only receives numbers
(p, level, alarm state, latency) over a local server bound to 127.0.0.1: audio is never saved or sent.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import canli  # noqa: E402  (sets thread env vars, provides Halka/Yakalama/Gpio/usb_kart/internet_var)
import ozellik  # noqa: E402
from metrikler import softmax  # noqa: E402
from yumusatma import Alarm, esik_yukle  # noqa: E402


class Durum:
    """Latest state for the page; writers notify, the SSE handler waits."""

    def __init__(self, sabit: dict):
        self.sabit = sabit
        self.son: dict | None = None
        self.gecmis: deque = deque(maxlen=160)   # ~40 s at 4 decisions/s, for page reloads
        self.no = 0
        self.kosul = threading.Condition()

    def yayinla(self, d: dict) -> None:
        with self.kosul:
            self.son = d
            self.gecmis.append(d)
            self.no += 1
            self.kosul.notify_all()

    def bekle(self, no: int, zaman: float = 1.0) -> tuple[int, dict | None]:
        with self.kosul:
            if self.no == no:
                self.kosul.wait(zaman)
            return self.no, self.son


def isleyici(durum: Durum):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep the terminal clean
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with durum.kosul:
                    ilk = {"sabit": durum.sabit, "gecmis": list(durum.gecmis)}
                govde = SAYFA.replace("/*ILK*/null", json.dumps(ilk)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(govde)))
                self.end_headers()
                self.wfile.write(govde)
            elif self.path == "/sabit":
                govde = json.dumps(durum.sabit).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(govde)
            elif self.path == "/akis":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                no = -1
                try:
                    while True:
                        no, d = durum.bekle(no)
                        if d is not None:
                            self.wfile.write(f"data: {json.dumps(d)}\n\n".encode())
                        else:
                            self.wfile.write(b": bekleniyor\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
            else:
                self.send_error(404)
    return H


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cihaz", help="ALSA capture device (default: first USB card, plughw:N,0)")
    ap.add_argument("--sr", type=int, default=48000)
    ap.add_argument("--dosya", type=Path, help="replay a mono 16-bit WAV at real-time pace instead of the mic")
    ap.add_argument("--gpio", help="alarm output line 'chip:line'")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--esik", type=Path, default=SRC / "esik.json")
    ap.add_argument("--sessiz-esik", type=float, default=-60.0, help="energy gate dBFS (-200 disables), as canli.py")
    ap.add_argument("--sure", type=float, default=0, help="stop after N seconds (0 = until Ctrl-C / end of file)")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()

    from cikarim import Cikarici
    ayar = esik_yukle(a.esik)
    norm = ozellik.normalizasyon_yukle(SRC / "normalizasyon.json")
    takim = SRC.parent
    art = takim / "model" / "tidl_artifacts"
    cihaz = None
    if not a.dosya:
        cihaz = a.cihaz or canli.usb_kart()
        if not cihaz:
            raise SystemExit("no USB capture card found (arecord -l); pass --cihaz")
    # bind the port BEFORE opening the TIDL session: a second copy must fail fast and hold nothing
    durum = Durum({})
    try:
        sunucu = ThreadingHTTPServer(("127.0.0.1", a.port), isleyici(durum))
    except OSError as h:
        raise SystemExit(f"[ekran] port {a.port} busy ({h.strerror}): is canli_ekran.py already running?")
    sunucu.daemon_threads = True
    try:
        cik = Cikarici(takim / "model" / "model.onnx", art if art.is_dir() else None, tidl=not a.cpu, cekirdek=1)
    except BaseException:
        sunucu.server_close()
        raise
    durum.sabit.update({"model": cik.meta.get("model_kimligi", "?"), "saglayici": cik.saglayici,
                        "t_on": ayar["t_on"], "t_off": ayar["t_off"], "k": ayar["k"], "n": ayar["n"],
                        "kapi": a.sessiz_esik if a.sessiz_esik > -200 else None,
                        "kaynak": a.dosya.name if a.dosya else cihaz, "sr": a.sr})
    # requests wait in the listen backlog until here, so "page answers" means "model is loaded"
    threading.Thread(target=sunucu.serve_forever, daemon=True).start()
    print(f"[ekran] provider {cik.saglayici}, t_on {ayar['t_on']:.3f}, energy gate "
          f"{durum.sabit['kapi'] if durum.sabit['kapi'] is not None else 'off'}; page: http://127.0.0.1:{a.port}")

    halka = canli.Halka(int(canli.TAMPON_S * a.sr))
    yak = canli.Yakalama(halka, a.sr, cihaz, a.dosya)
    gpio = canli.Gpio(a.gpio)
    alarm = Alarm.ayarlardan(ayar)
    m = int(round(ozellik.PENCERE * a.sr / ozellik.SR)) + int(0.1 * a.sr)
    yak.start()
    t_bas = time.monotonic()
    sonraki = t_bas + ozellik.PENCERE / ozellik.SR
    son_aktif, alarm_sayisi, kapili_sayisi, karar, zamanlar = False, 0, 0, 0, []
    net, net_t = canli.internet_var(), time.monotonic()
    try:
        while True:
            simdi = time.monotonic()
            if sonraki > simdi:
                time.sleep(sonraki - simdi)
            sonraki += canli.HOP_S
            if yak.hata:
                raise SystemExit(f"[ekran] capture error: {yak.hata}")
            if a.sure and time.monotonic() - t_bas > a.sure:
                break
            if yak.bitti and (a.dosya or yak.hata):
                break
            x = halka.son(m)
            if x is None:
                continue
            t0 = time.perf_counter()
            x = x.astype(np.float32) / 32768.0
            if a.sr != ozellik.SR:
                x = ozellik.yeniden_ornekle(x, a.sr, ozellik.SR)
            w = x[-ozellik.PENCERE:]
            seviye = 20.0 * np.log10(float(np.sqrt(np.mean(np.square(w, dtype=np.float64)))) + 1e-10)
            kapili = bool(seviye < a.sessiz_esik)
            kapili_sayisi += int(kapili)
            p = 0.0 if kapili else float(softmax(cik(ozellik.ozellik(w, norm)))[1])
            aktif = alarm.guncelle(p)
            gec_ms = (time.perf_counter() - t0) * 1e3
            karar += 1
            zamanlar = (zamanlar + [time.monotonic()])[-20:]
            fps = (len(zamanlar) - 1) / (zamanlar[-1] - zamanlar[0]) if len(zamanlar) > 1 else 0.0
            if aktif != son_aktif:
                gpio.ayarla(aktif)
                alarm_sayisi += aktif
                print(f"[ekran] {time.monotonic() - t_bas:7.2f} s {'ALARM ON' if aktif else 'alarm off'}", flush=True)
                son_aktif = aktif
            if time.monotonic() - net_t > 2.0:
                net, net_t = canli.internet_var(), time.monotonic()
            durum.yayinla({"t": round(time.monotonic() - t_bas, 3), "p": round(p, 4), "aktif": bool(aktif),
                           "seviye": round(float(seviye), 1), "kapili": bool(kapili), "gec_ms": round(gec_ms, 1),
                           "fps": round(fps, 2), "alarm_sayisi": alarm_sayisi, "karar": karar,
                           "kapili_sayisi": kapili_sayisi, "xrun": int(yak.kayip), "net": bool(net)})
    except KeyboardInterrupt:
        pass
    finally:
        yak.durdur()
        gpio.kapat()
        cik.kapat()
        sunucu.shutdown()
    print(f"[ekran] {karar} decisions, gated {kapili_sayisi}, alarms {alarm_sayisi}, xruns {yak.kayip}, "
          f"provider {cik.saglayici}")
    return 0


SAYFA = r"""<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><title>KulakNöbet — Canlı</title>
<style>
:root{--bg:#0d1117;--panel:#161b22;--line:#30363d;--fg:#e6edf3;--dim:#8b949e;--ok:#2ea043;--alarm:#da3633;--warn:#d29922;--accent:#58a6ff}
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%;background:var(--bg);color:var(--fg);font-family:"DejaVu Sans",system-ui,sans-serif;overflow:hidden}
.grid{display:grid;height:100vh;padding:24px;gap:20px;grid-template-columns:1.05fr 1fr;grid-template-rows:auto minmax(0,1fr) 250px auto}
header{grid-column:1/3;display:flex;align-items:baseline;justify-content:space-between}
h1{font-size:38px;font-weight:700;letter-spacing:.5px}
h1 span{color:var(--dim);font-weight:400;font-size:24px;margin-left:14px}
#saat{font-size:30px;color:var(--dim);font-variant-numeric:tabular-nums}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px 22px}
#durum{display:flex;flex-direction:column;align-items:center;justify-content:center;transition:background .2s;border-width:3px}
#durum.ok{border-color:var(--ok)} #durum.alarm{background:var(--alarm);border-color:#ff7b72;animation:yanip 0.8s infinite}
@keyframes yanip{50%{background:#8e1519}}
#durumYazi{font-size:120px;font-weight:800;letter-spacing:4px}
#durum.ok #durumYazi{color:var(--ok)}
#durumAlt{font-size:28px;color:var(--dim);margin-top:8px}
#durum.alarm #durumAlt{color:#fff}
.sag{display:grid;grid-template-rows:auto auto 1fr;gap:16px;min-height:0}
.etiket{font-size:20px;color:var(--dim);margin-bottom:10px;display:flex;justify-content:space-between}
.buyuk{font-size:72px;font-weight:700;font-variant-numeric:tabular-nums;line-height:1}
.cubuk{position:relative;height:34px;background:#0b0f14;border:1px solid var(--line);border-radius:8px;margin-top:14px;overflow:hidden}
.dolu{position:absolute;left:0;top:0;bottom:0;width:0;transition:width .12s}
.isaret{position:absolute;top:-4px;bottom:-4px;width:3px;background:#fff}
.isaretYazi{position:absolute;top:38px;font-size:16px;color:var(--dim);transform:translateX(-50%)}
#gecmisP{grid-column:1/3}
canvas{width:100%;height:100%;display:block}
footer{grid-column:1/3;display:flex;gap:14px;flex-wrap:wrap}
.rozet{padding:10px 18px;border-radius:999px;border:1px solid var(--line);font-size:22px;background:var(--panel);font-variant-numeric:tabular-nums}
.rozet.yesil{border-color:var(--ok);color:#7ee787} .rozet.sari{border-color:var(--warn);color:#e3b341} .rozet.kirmizi{border-color:var(--alarm);color:#ff7b72}
#baglanti{display:none;position:fixed;inset:0;background:rgba(0,0,0,.85);font-size:40px;align-items:center;justify-content:center}
</style></head><body>
<div class="grid">
 <header><h1>KulakNöbet <span>Canlı drone tespiti · T3-GEM-O1 (AM67A)</span></h1><div id="saat">--:--:--</div></header>
 <div id="durum" class="panel ok"><div id="durumYazi">SESSİZ</div><div id="durumAlt">Drone yok</div></div>
 <div class="sag">
  <div class="panel"><div class="etiket"><span>Drone olasılığı p</span><span id="esikYazi"></span></div>
   <div class="buyuk" id="pYazi">0.00</div>
   <div class="cubuk" style="margin-bottom:22px"><div class="dolu" id="pDolu"></div><div class="isaret" id="tonIsaret"></div><div class="isaretYazi" id="tonYazi"></div></div></div>
  <div class="panel"><div class="etiket"><span>Giriş seviyesi</span><span id="kapiYazi"></span></div>
   <div class="buyuk" id="sevYazi" style="font-size:60px">-- dBFS</div>
   <div class="cubuk" style="margin-bottom:22px"><div class="dolu" id="sevDolu" style="background:var(--accent)"></div><div class="isaret" id="kapiIsaret"></div><div class="isaretYazi" id="kapiIsaretYazi"></div></div></div>
  <div class="panel" style="display:flex;flex-direction:column;justify-content:center;gap:10px;font-size:24px">
   <div>Alarm sayısı: <b id="alarmSayisi">0</b></div>
   <div>Karar: <b id="karar">0</b> · kapıda: <b id="kapili">0</b></div>
   <div>Süre: <b id="sure">0.0 s</b></div></div>
 </div>
 <div id="gecmisP" class="panel" style="padding:14px 18px;display:flex;flex-direction:column"><div class="etiket"><span>Son 30 saniye — p (kırmızı alan: alarm, gri: enerji kapısı)</span><span id="kural"></span></div><div style="flex:1;min-height:0"><canvas id="grafik"></canvas></div></div>
 <footer>
  <div class="rozet" id="rSaglayici">—</div><div class="rozet" id="rGecikme">— ms</div><div class="rozet" id="rFps">— karar/s</div>
  <div class="rozet" id="rXrun">xrun 0</div><div class="rozet" id="rNet">—</div><div class="rozet yesil">Ses kaydedilmiyor</div>
  <div class="rozet" id="rKaynak">—</div><div class="rozet" id="rModel">—</div>
 </footer>
</div>
<div id="baglanti">Bağlantı bekleniyor…</div>
<script>
const $=id=>document.getElementById(id);
const ILK=/*ILK*/null;
let S={}, gecmis=[], PENCERE=30;
const pct=(v,a,b)=>Math.max(0,Math.min(100,(v-a)/(b-a)*100));
const SEV_MIN=-80, SEV_MAX=-10;
function sabitAyarla(s){S=s;
 $('esikYazi').textContent=`eşik t_on ${s.t_on.toFixed(2)} · t_off ${s.t_off.toFixed(2)}`;
 $('tonIsaret').style.left=pct(s.t_on,0,1)+'%'; $('tonYazi').style.left=pct(s.t_on,0,1)+'%'; $('tonYazi').textContent='t_on';
 $('kural').textContent=`alarm kuralı: son ${s.n} kararın ${s.k}'ü ≥ t_on`;
 if(s.kapi!==null){$('kapiYazi').textContent=`enerji kapısı ${s.kapi.toFixed(0)} dBFS`;$('kapiIsaret').style.left=pct(s.kapi,SEV_MIN,SEV_MAX)+'%';
  $('kapiIsaretYazi').style.left=pct(s.kapi,SEV_MIN,SEV_MAX)+'%';$('kapiIsaretYazi').textContent='kapı';}
 else $('kapiYazi').textContent='enerji kapısı kapalı';
 const tidl=s.saglayici==='TIDLExecutionProvider';
 $('rSaglayici').textContent=tidl?'TIDL · C7x/MMA':'CPU (TIDL YOK!)'; $('rSaglayici').className='rozet '+(tidl?'yesil':'kirmizi');
 $('rKaynak').textContent='Mikrofon: '+s.kaynak+' · '+(s.sr/1000)+' kHz'; $('rModel').textContent='Model '+s.model;}
function ciz(){
 const c=$('grafik'), r=c.getBoundingClientRect(), dpr=window.devicePixelRatio||1;
 c.width=r.width*dpr; c.height=r.height*dpr; const g=c.getContext('2d'); g.scale(dpr,dpr);
 const W=r.width,H=r.height, son=gecmis.length?gecmis[gecmis.length-1].t:0, bas=son-PENCERE;
 const X=t=>(t-bas)/PENCERE*W, Y=p=>H-p*H;
 for(const d of gecmis){const x=X(d.t), w=Math.max(2,W/PENCERE*0.25+1);
  if(d.aktif){g.fillStyle='rgba(218,54,51,.35)';g.fillRect(x-w,0,w,H);} else if(d.kapili){g.fillStyle='rgba(139,148,158,.12)';g.fillRect(x-w,0,w,H);}}
 g.strokeStyle='#30363d';g.lineWidth=1;g.font='14px DejaVu Sans';g.fillStyle='#8b949e';
 for(let s=0;s<=PENCERE;s+=5){const x=W-s/PENCERE*W;g.beginPath();g.moveTo(x,0);g.lineTo(x,H);g.stroke();g.fillText(s?`-${s}s`:'şimdi',Math.min(x+4,W-42),H-6);}
 if(S.t_on!==undefined){g.setLineDash([8,6]);g.strokeStyle='#fff';g.beginPath();g.moveTo(0,Y(S.t_on));g.lineTo(W,Y(S.t_on));g.stroke();
  g.strokeStyle='#8b949e';g.beginPath();g.moveTo(0,Y(S.t_off));g.lineTo(W,Y(S.t_off));g.stroke();g.setLineDash([]);
  g.fillStyle='#fff';g.fillText('t_on',6,Y(S.t_on)-6);g.fillStyle='#8b949e';g.fillText('t_off',6,Y(S.t_off)-6);}
 g.strokeStyle='#58a6ff';g.lineWidth=3;g.beginPath();gecmis.forEach((d,i)=>{const x=X(d.t),y=Y(d.p);i?g.lineTo(x,y):g.moveTo(x,y);});g.stroke();
}
function guncelle(d){
 gecmis.push(d); while(gecmis.length&&gecmis[0].t<d.t-PENCERE-1)gecmis.shift();
 $('durum').className='panel '+(d.aktif?'alarm':'ok');
 $('durumYazi').textContent=d.aktif?'DRONE ALARMI':'SESSİZ'; $('durumAlt').textContent=d.aktif?'Drone sesi algılandı':'Drone yok';
 $('pYazi').textContent=d.p.toFixed(2); $('pDolu').style.width=(d.p*100)+'%';
 $('pDolu').style.background=d.p>=S.t_on?'var(--alarm)':(d.p>=S.t_off?'var(--warn)':'var(--ok)');
 $('sevYazi').textContent=d.seviye.toFixed(0)+' dBFS'+(d.kapili?'  · kapıda':''); $('sevDolu').style.width=pct(d.seviye,SEV_MIN,SEV_MAX)+'%';
 $('sevDolu').style.background=d.kapili?'#8b949e':'var(--accent)';
 $('alarmSayisi').textContent=d.alarm_sayisi; $('karar').textContent=d.karar; $('kapili').textContent=d.kapili_sayisi; $('sure').textContent=d.t.toFixed(1)+' s';
 $('rGecikme').textContent=`işleme ${d.gec_ms.toFixed(0)} ms`; $('rFps').textContent=`${d.fps.toFixed(1)} karar/s`;
 $('rXrun').textContent='xrun '+d.xrun; $('rXrun').className='rozet '+(d.xrun?'sari':'');
 $('rNet').textContent=d.net?'İnternet VAR':'İnternet yok'; $('rNet').className='rozet '+(d.net?'sari':'yesil');
 ciz();
}
function baglan(){const es=new EventSource('/akis');
 es.onopen=()=>$('baglanti').style.display='none';
 es.onmessage=e=>guncelle(JSON.parse(e.data));
 es.onerror=()=>{$('baglanti').style.display='flex';};}
const saat=()=>{$('saat').textContent=new Date().toLocaleTimeString('tr-TR');}; saat(); setInterval(saat,500);
if(ILK){sabitAyarla(ILK.sabit); ILK.gecmis.forEach(guncelle);} else fetch('/sabit').then(r=>r.json()).then(sabitAyarla);
window.addEventListener('resize',ciz); baglan();
</script></body></html>
"""

if __name__ == "__main__":
    sys.exit(main())
