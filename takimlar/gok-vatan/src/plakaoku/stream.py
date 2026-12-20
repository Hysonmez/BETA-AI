import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

page = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Plaka tespiti ve okuma · T3 Gemstone O1</title>
<style>
body{margin:0;background:#111418;color:#e8eaed;font-family:system-ui,sans-serif}
header{padding:10px 16px;font-weight:600;border-bottom:1px solid #2a2f36}
main{display:flex;flex-wrap:wrap;gap:16px;padding:16px}
img{max-width:100%;border:1px solid #2a2f36;background:#000}
table{border-collapse:collapse;font-variant-numeric:tabular-nums}
td{padding:4px 12px 4px 0;border-bottom:1px solid #2a2f36}
td:first-child{color:#9aa0a6}
.plaka{font-size:1.4rem;font-weight:700;letter-spacing:.06em}
button{margin:12px 8px 12px 0;padding:8px 14px;font:inherit;color:#e8eaed;background:#2a2f36;border:1px solid #444b55;border-radius:6px;cursor:pointer}
button:disabled{opacity:.5;cursor:default}
</style></head><body>
<header>Plaka tespiti ve okuma · çıkarımın tamamı T3 Gemstone O1 üzerinde</header>
<main><img src="/akis.mjpg" alt="canlı görüntü"><section><table id="durum"></table><button id="kaynakDugmesi" hidden></button><button id="gizliDugmesi" hidden title="Hedef dışındaki plakalar bulanıklaşır, listeye ve günlüğe yazılmaz; ham kare kaydı durur. Kip yalnız uygulama yeniden başlatılınca kapanır.">Gizlilik kipini aç</button><div id="plakalar"></div></section></main>
<script>
const etiket={kaynak:"Kaynak",motor:"Çıkarım",kameraFps:"Kamera (kare/sn)",tespitFps:"Tespit (kare/sn)",tespitMs:"Tespit süresi (ms)",okumaMs:"Okuma süresi (ms)",
okumaSayisi:"Okuma sayısı",sicaklik:"Yonga sıcaklığı (°C)",hedef:"Hedef plaka",kilit:"Hedef kilidi",gizlilik:"Gizlilik kipi"};
const dugme=document.getElementById("kaynakDugmesi");
const gizli=document.getElementById("gizliDugmesi");
gizli.onclick=async()=>{gizli.disabled=true;try{await fetch("/gizli",{method:"POST"});}catch(e){}gizli.disabled=false;};
let bekle=0,istenen="";
dugme.onclick=async()=>{
  istenen=dugme.dataset.sec;dugme.disabled=true;bekle=Date.now()+10000;dugme.textContent="Kaynak değişiyor…";
  try{await fetch("/kaynak?sec="+dugme.dataset.sec,{method:"POST"});}catch(e){}
};
async function yenile(){
  try{
    const d=await (await fetch("/durum.json")).json();
    document.getElementById("durum").innerHTML=Object.keys(etiket).filter(k=>d[k]!==undefined&&d[k]!==null&&d[k]!=="").map(k=>`<tr><td>${etiket[k]}</td><td>${d[k]}</td></tr>`).join("");
    dugme.hidden=!d.secilebilir;
    gizli.hidden=d.gizlilik!=="KAPALI";
    if(d.secilebilir&&!d.geciliyor&&(d.secim===istenen||Date.now()>bekle)){
      istenen=d.secim;
      dugme.disabled=false;dugme.dataset.sec=d.secim==="test"?"ana":"test";
      dugme.textContent=d.secim==="test"?"Canlı kameraya dön":"Test videosunu oynat";
    }
    document.getElementById("plakalar").innerHTML=(d.plakalar||[]).map(p=>`<p class="plaka">${p}</p>`).join("");
  }catch(e){}
  setTimeout(yenile,500);
}
yenile();
</script></body></html>
"""


class Broadcast:
    def __init__(self):
        self.ready, self.jpeg, self.count, self.state, self.viewers, self.asked = threading.Condition(), None, 0, {}, 0, 0.0
        self.onSource, self.onPrivate = None, None

    @property
    def watched(self):
        return self.jpeg is None or self.viewers > 0 or time.monotonic() - self.asked < 2.0

    def fresh(self, timeout=1.5):
        self.asked = time.monotonic()
        return self.wait(self.count, timeout)[0]

    def watch(self, change):
        with self.ready: self.viewers += change

    def publish(self, jpeg):
        with self.ready:
            self.jpeg, self.count = jpeg, self.count + 1
            self.ready.notify_all()

    def wait(self, seen, timeout=2.0):
        with self.ready:
            self.ready.wait_for(lambda: self.count != seen, timeout)
            return self.jpeg, self.count


def handlerFor(broadcast):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, kind, body):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            path, _, query = self.path.partition("?")
            if path == "/gizli" and broadcast.onPrivate is not None: return self.reply("application/json", json.dumps({"gizli": bool(broadcast.onPrivate())}).encode("utf-8"))
            if path != "/kaynak" or broadcast.onSource is None: return self.send_error(404)
            choice = dict(part.partition("=")[::2] for part in query.split("&")).get("sec", "")
            if not broadcast.onSource(choice): return self.send_error(400)
            self.reply("application/json", json.dumps({"sec": choice}).encode("utf-8"))

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/": return self.reply("text/html; charset=utf-8", page.encode("utf-8"))
            if path == "/durum.json": return self.reply("application/json", json.dumps(broadcast.state, ensure_ascii=False).encode("utf-8"))
            if path == "/kare.jpg" and broadcast.jpeg: return self.reply("image/jpeg", broadcast.fresh() or broadcast.jpeg)
            if path != "/akis.mjpg": return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            broadcast.watch(1)
            seen = 0
            try:
                while True:
                    jpeg, count = broadcast.wait(seen)
                    if jpeg is None or count == seen: continue
                    seen = count
                    self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            except OSError:
                pass
            finally:
                broadcast.watch(-1)

    return Handler


def serve(broadcast, port, host="0.0.0.0"):
    server = ThreadingHTTPServer((host, port), handlerFor(broadcast))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="yayin", daemon=True).start()
    return server
