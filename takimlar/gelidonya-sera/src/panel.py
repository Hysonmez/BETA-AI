"""Yerel web paneli: kartın kendi web sunucusu (Python standart kütüphanesi). İnternet ve CDN kullanmaz.
Aynı ağdaki telefon/bilgisayardan http://<kart-ip>:8080 ile açılır."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SAYFA = """<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Gelidonya Sera · Gemstone</title>
<style>
body{margin:0;font-family:system-ui,Segoe UI,Arial,sans-serif;background:#F6F7F3;color:#141A16}
header{background:#13261D;color:#EEF3EE;padding:14px 20px;display:flex;justify-content:space-between;align-items:center}
header b{font-size:20px} header span{font-size:13px;color:#B9CBBF}
main{max-width:1000px;margin:auto;padding:16px;display:grid;gap:14px}
.izgara{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.kart{background:#FDFDFB;border-radius:14px;padding:14px 16px;box-shadow:0 2px 8px rgba(0,0,0,.06)}
.etiket{font-size:12px;letter-spacing:1.5px;text-transform:uppercase;color:#177A40;font-weight:600}
.deger{font-size:34px;font-weight:700;margin-top:4px}
.uyari{border-radius:14px;padding:16px;font-size:18px;font-weight:600}
.yok{background:#D7EEDD;color:#13261D}.takip{background:#FCEBC7;color:#5A3D00}.onlem{background:#F7D3CC;color:#6B140A}
.veri_bekleniyor{background:#EBEFE7;color:#4F5C54}
svg{width:100%;height:220px} table{width:100%;border-collapse:collapse;font-size:14px}
td{padding:6px 4px;border-top:1px solid #E1E6DE}
</style></head><body>
<header><b>Gelidonya Sera · <span id="ad"></span></b><span id="saat"></span></header>
<main>
<div id="uyari" class="uyari veri_bekleniyor">Yükleniyor…</div>
<div id="demo" class="kart" style="display:none;border:2px solid #219F56">
 <div class="etiket">Sunum · gerçek gece tekrar oynatılıyor (Kumluca, 19–20 Ocak 2026)</div>
 <div style="display:flex;gap:24px;flex-wrap:wrap;align-items:baseline;margin:6px 0">
  <div><span style="color:#4F5C54">Saat </span><b id="dan" style="font-size:22px"></b></div>
  <div><span style="color:#4F5C54">Dış hava </span><b id="dt" style="font-size:22px"></b></div>
  <div><span style="color:#4F5C54">Tahmin (6 sa en düşük) </span><b id="dp" style="font-size:22px"></b></div>
  <div><span style="color:#4F5C54">Gerçekte olan </span><b id="dg" style="font-size:22px"></b></div>
 </div>
 <div id="du" class="uyari veri_bekleniyor" style="font-size:16px"></div>
 <svg id="dsvg" viewBox="0 0 1000 200" preserveAspectRatio="none" style="height:180px"></svg>
</div>
<div class="izgara">
 <div class="kart"><div class="etiket">Sera içi sıcaklık</div><div class="deger" id="t">–</div></div>
 <div class="kart"><div class="etiket">Nem</div><div class="deger" id="h">–</div></div>
 <div class="kart"><div class="etiket">Toprak nemi</div><div class="deger" id="s">–</div></div>
 <div class="kart"><div class="etiket">Isıtıcı</div><div class="deger" id="i">–</div><div id="in" style="font-size:13px;color:#4F5C54"></div></div>
 <div class="kart"><div class="etiket">6 saatte en düşük</div><div class="deger" id="m6">–</div></div>
 <div class="kart"><div class="etiket">12 saatte en düşük</div><div class="deger" id="m12">–</div></div>
</div>
<div class="kart"><div class="etiket">Son 30 saat · sıcaklık (°C), turuncu: ısıtıcı açık</div><svg id="g" viewBox="0 0 1000 220" preserveAspectRatio="none"></svg></div>
<div class="kart"><div class="etiket">Olaylar</div><table id="o"></table></div>
<div style="font-size:12px;color:#4F5C54;text-align:center">Bütün hesaplar bu kartın üzerinde yapılır; internet bağlantısı gerekmez.</div>
</main>
<script>
function f(v,b){return v==null?'–':v.toFixed(1)+b}
async function yenile(){
 const d=await (await fetch('/api/durum')).json();
 document.getElementById('ad').textContent=d.sera_adi+' · '+d.urun;
 document.getElementById('saat').textContent=d.zaman;
 const u=document.getElementById('uyari'); u.className='uyari '+d.tahmin.seviye; u.textContent=d.tahmin.mesaj;
 document.getElementById('t').textContent=f(d.olcum.sicaklik_c,' °C');
 document.getElementById('h').textContent=f(d.olcum.nem_yuzde,' %');
 document.getElementById('s').textContent=f(d.olcum.toprak_yuzde,' %')+(d.sulama?' ⚠':'');
 document.getElementById('i').textContent=d.isitici.acik?'AÇIK':'Kapalı';
 document.getElementById('in').textContent=d.isitici.neden;
 document.getElementById('m6').textContent=f(d.tahmin.min6_p50,' °C');
 document.getElementById('m12').textContent=f(d.tahmin.min12_p50,' °C');
 const g=d.gecmis, svg=document.getElementById('g'); let h='';
 const ts=g.map(r=>r[1]).filter(v=>v!=null);
 if(ts.length>1){
  const lo=Math.min(...ts)-1, hi=Math.max(...ts)+1, n=g.length, X=i=>i/(n-1)*1000, Y=v=>200-(v-lo)/(hi-lo)*180;
  g.forEach((r,i)=>{if(r[4])h+=`<rect x="${X(i)}" y="0" width="${1000/n+1}" height="220" fill="#F6C79B" opacity=".45"/>`});
  if(d.acilis_c>lo&&d.acilis_c<hi)h+=`<line x1="0" x2="1000" y1="${Y(d.acilis_c)}" y2="${Y(d.acilis_c)}" stroke="#D9534A" stroke-dasharray="6 6"/>`;
  h+='<polyline fill="none" stroke="#219F56" stroke-width="3" points="'+g.map((r,i)=>r[1]==null?'':X(i)+','+Y(r[1])).join(' ')+'"/>';
  h+=`<text x="4" y="14" font-size="13" fill="#4F5C54">${hi.toFixed(0)}°</text><text x="4" y="214" font-size="13" fill="#4F5C54">${lo.toFixed(0)}°</text>`;
 }
 svg.innerHTML=h;
 const dm=d.demo, kd=document.getElementById('demo');
 if(dm&&dm.gecmis){kd.style.display='block';
  document.getElementById('dan').textContent=dm.an; document.getElementById('dt').textContent=f(dm.sicaklik_c,' °C');
  document.getElementById('dp').textContent=f(dm.tahmin.min6_p10,' °C'); document.getElementById('dg').textContent=f(dm.gercek_min6,' °C');
  const du=document.getElementById('du'); du.className='uyari '+dm.tahmin.seviye; du.textContent=dm.tahmin.mesaj;
  const v=dm.gecmis.map(r=>r[1]), lo=Math.min(-3,...v)-1, hi=Math.max(...v)+1, n=Math.max(v.length,34), X=i=>i/(n-1)*1000, Y=x=>190-(x-lo)/(hi-lo)*175;
  let q=`<line x1="0" x2="1000" y1="${Y(d.esik_c)}" y2="${Y(d.esik_c)}" stroke="#D9534A" stroke-dasharray="6 6"/><text x="6" y="${Y(d.esik_c)-6}" font-size="13" fill="#D9534A">ürün eşiği ${d.esik_c} °C</text>`;
  q+='<polyline fill="none" stroke="#219F56" stroke-width="3" points="'+v.map((x,i)=>X(i)+','+Y(x)).join(' ')+'"/>';
  document.getElementById('dsvg').innerHTML=q;}
 document.getElementById('o').innerHTML=d.olaylar.map(o=>`<tr><td>${o[0].replace('T',' ')}</td><td>${o[2]}</td></tr>`).join('');
}
yenile(); setInterval(yenile,5000);
</script></body></html>"""


def baslat(port: int, durum_fn):
    class Isleyici(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/api/durum"):
                govde = json.dumps(durum_fn(), ensure_ascii=False, default=str).encode()
                tur = "application/json; charset=utf-8"
            elif self.path in ("/", "/index.html"):
                govde, tur = SAYFA.encode(), "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", tur)
            self.send_header("Content-Length", str(len(govde)))
            self.end_headers()
            self.wfile.write(govde)

        def log_message(self, *a):
            pass

    sunucu = ThreadingHTTPServer(("0.0.0.0", port), Isleyici)
    threading.Thread(target=sunucu.serve_forever, daemon=True).start()
    return sunucu
