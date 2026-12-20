#!/usr/bin/env python3
"""T3 Gemstone O1 (AM67A) kartinda TIDL ile YOLOX-s-lite calistirma + sure olcumu.

Root olarak, Edge AI ortami yuklu iken:
  sudo su
  source /opt/t3-edgeai-env
  python3 kart_calistir.py --model ~/yolox_s_lite --resimler ~/test_resimleri --adet 50
  python3 kart_calistir.py --model ~/yolox_s_lite --video /dev/video2 --kaydet demo.mp4   # kamera
  python3 kart_calistir.py --model ~/yolox_s_lite --video giris.mp4 --kaydet cikis.mp4    # video dosyasi
  python3 kart_calistir.py --model ~/yolox_s_lite --csi imx219 --kaydet canli.mp4         # CSI IMX219 kamera
    (once: /opt/edgeai-gst-apps/scripts/setup_cameras.sh  -> /dev/video-imx219-cam0 olusur)

--model: tidl_derle.py cikti klasoru (model.onnx + artifacts/).
"""
import argparse
import glob
import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import sys
import time

import cv2
import numpy as np
import onnxruntime as rt

SINIFLAR = ["araba", "arama_kurtarma", "insan"]
RENK = [(0, 165, 255), (255, 0, 0), (0, 255, 0)]  # BGR
GIRIS = 640


def on_isle(img):
    """Egitim ve derleme ile AYNI: BGR, 0-255, oranli kucultme, sag/alt 114 dolgu."""
    h, w = img.shape[:2]
    r = min(GIRIS / w, GIRIS / h)
    yeni = cv2.resize(img, (int(w * r + 0.5), int(h * r + 0.5)), interpolation=cv2.INTER_LINEAR)
    kanvas = np.full((GIRIS, GIRIS, 3), 114, np.uint8)
    kanvas[: yeni.shape[0], : yeni.shape[1]] = yeni
    return kanvas.transpose(2, 0, 1)[None].astype(np.float32), r


IZINLI = {1, 2}  # varsayilan: arama_kurtarma, insan (araba gizli) -> --siniflar ile degisir


def tespit(sess, ad, img, esik):
    x, r = on_isle(img)
    t = time.perf_counter()
    cikti = sess.run(None, {ad: x})
    ms = (time.perf_counter() - t) * 1000
    dets = np.asarray(cikti[0]).reshape(-1, 5)
    labels = np.asarray(cikti[1]).reshape(-1)
    # model 3 sinifli kalir (yeniden egitim yok); izinli olmayan siniflar burada tamamen atilir:
    # kutu, sayac, panel ve kayitta gorunmezler. NMS sinif bazinda oldugu icin digerlerini etkilemez.
    k = (dets[:, 4] >= esik) & np.isin(labels.astype(int), list(IZINLI))
    return dets[k, :4] / r, dets[k, 4], labels[k].astype(int), ms


def ciz(img, kutular, skorlar, siniflar):
    for b, s, c in zip(kutular, skorlar, siniflar):
        x1, y1, x2, y2 = [int(v) for v in b]
        cv2.rectangle(img, (x1, y1), (x2, y2), RENK[c % 3], 2)
        cv2.putText(img, f"{SINIFLAR[c]} {s:.2f}", (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, RENK[c % 3], 1)
    return img


class ZamanliYazici:
    """Gercek zamanli mp4 kaydi.
    - Kodlama ayri is parcaciginda: tespit dongusu hic beklemez.
    - Kareler zaman damgasina gore sabit FPS'e yerlestirilir (yavas anlarda son kare tekrarlanir),
      boylece 72 sn'lik kayit 72 sn oynar.
    - dur() cagrildigi AN biter: o andan sonraki kareler alinmaz, dosya o ana kadar doldurulup kapanir.
    - Kuyruk kucuk; kodlayici yetismezse EN ESKI kare atilir (gecikme birikmez)."""

    def __init__(self, yol, boyut, fps=10):
        import queue
        self.queue = queue
        self.yol, self.fps = yol, fps
        self.boyut = boyut
        self.q = queue.Queue(maxsize=4)
        self.t0 = None
        self.t_dur = None
        self.bitti = False
        self.yazilan = 0
        self.atlanan = 0
        self.yazici = cv2.VideoWriter(yol, cv2.VideoWriter_fourcc(*"mp4v"), fps, boyut)
        self.is_ = threading.Thread(target=self._calis, daemon=True)
        self.is_.start()

    def _koy(self, oge):
        while True:
            try:
                self.q.put_nowait(oge)
                return
            except self.queue.Full:
                try:
                    self.q.get_nowait()  # en eskiyi at
                    self.atlanan += 1
                except self.queue.Empty:
                    pass

    def write(self, kare):
        if self.t_dur is not None:
            return
        t = time.time()
        if self.t0 is None:
            self.t0 = t
        self._koy((t, kare))

    def _yaz_kadar(self, kare, t):
        hedef = int((t - self.t0) * self.fps) + 1
        while self.yazilan < hedef:
            self.yazici.write(kare)
            self.yazilan += 1

    def _calis(self):
        son = None
        while True:
            oge = self.q.get()
            if oge is None:
                break
            t, kare = oge
            if self.t_dur is not None and t > self.t_dur:
                continue
            if (kare.shape[1], kare.shape[0]) != self.boyut:
                kare = cv2.resize(kare, self.boyut, interpolation=cv2.INTER_AREA)
            self._yaz_kadar(kare, t)
            son = kare
        if son is not None and self.t_dur is not None:
            self._yaz_kadar(son, self.t_dur)  # sadece DURDUR anina kadar doldur
        self.yazici.release()
        self.bitti = True
        print(f"kayit hazir: {self.yol}  ({self.yazilan / self.fps:.1f} sn, {self.yazilan} kare @ {self.fps} FPS"
              + (f", {self.atlanan} kare kodlayici yetismedigi icin atlandi)" if self.atlanan else ")"))

    def dur(self):
        """Hemen doner (dongu beklemez); dosya arka planda kapanir, bitince .bitti = True."""
        if self.t_dur is None:
            self.t_dur = time.time()
            self._koy(None)

    def release(self):
        self.dur()
        self.is_.join()


def kayit_boyutu(kare, hedef):
    """Kareyi oranini koruyarak hedef kutuya sigdir (cift sayi)."""
    h, w = kare.shape[:2]
    r = min(hedef[0] / w, hedef[1] / h, 1.0)
    return (int(w * r) // 2 * 2, int(h * r) // 2 * 2)


class Isik:
    """Yazilim tarafinda isik ayari (model DUZELTILMIS kareyi gorur). Sensor pozlamasina dokunmaz:
    ISP'nin kendi 2A otomatik pozlamasi zaten acik; v4l2 ile pozlama degistirmek onunla cakisir.
    Manuel: parlaklik (-100..100), kontrast (0.5..2.0). Oto: ortalama parlakligi hedefe (~120) yumusakca ceker.
    Hepsi tek bir 256'lik LUT ile uygulanir (~1 ms). CLAHE istege bagli (daha pahali)."""

    def __init__(self, parlaklik=0.0, kontrast=1.0, oto=False, clahe=False, hedef=120.0):
        self.parlaklik, self.kontrast, self.oto, self.clahe, self.hedef = parlaklik, kontrast, oto, clahe, hedef
        self.kazanc = 1.0
        self.ortalama = 0.0
        self.ms = 0.0
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._x = np.arange(256, dtype=np.float32)

    def uygula(self, img):
        t = time.perf_counter()
        kucuk = cv2.resize(img, (160, 90), interpolation=cv2.INTER_AREA)
        self.ortalama = float(cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY).mean())
        if self.oto:
            hedef_kazanc = float(np.clip(self.hedef / max(self.ortalama, 1.0), 0.5, 3.0))
            self.kazanc += 0.15 * (hedef_kazanc - self.kazanc)  # yumusak gecis, titremesin
        else:
            self.kazanc = 1.0
        if not self.oto and self.parlaklik == 0 and self.kontrast == 1.0 and not self.clahe:
            self.ms = (time.perf_counter() - t) * 1000
            return img
        lut = np.clip((self._x - 128.0) * self.kontrast + 128.0, 0, 255) * self.kazanc + self.parlaklik
        img = cv2.LUT(img, np.clip(lut, 0, 255).astype(np.uint8))
        if self.clahe:
            ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
            ycc[:, :, 0] = self._clahe.apply(ycc[:, :, 0])
            img = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
        self.ms = (time.perf_counter() - t) * 1000
        return img

    def durum(self):
        return {"parlaklik": self.parlaklik, "kontrast": self.kontrast, "oto": self.oto, "clahe": self.clahe,
                "kazanc": round(self.kazanc, 2), "ortalama": round(self.ortalama, 1), "isik_ms": round(self.ms, 2)}


class Geometri:
    """Dijital goruntu duzeltme (model DUZELTILMIS kareyi gorur):
    ince dondurme (-15..15 derece), 180 derece, yatay/dikey cevirme, yakinlastirma (1..3x), merkez kaydirma (% olarak).
    Dondurmede siyah kose kalmasin diye gereken en az yakinlastirma otomatik eklenir. Tek warpAffine ile uygulanir."""

    def __init__(self, aci=0.0, d180=False, yatay=False, dikey=False, zoom=1.0, kx=0.0, ky=0.0):
        self.aci, self.d180, self.yatay, self.dikey, self.zoom, self.kx, self.ky = aci, d180, yatay, dikey, zoom, kx, ky
        self.ms = 0.0

    def sifirla(self):
        self.aci, self.d180, self.yatay, self.dikey, self.zoom, self.kx, self.ky = 0.0, False, False, False, 1.0, 0.0, 0.0

    def uygula(self, img):
        t = time.perf_counter()
        if self.aci or self.zoom != 1.0 or self.kx or self.ky:
            h, w = img.shape[:2]
            th = np.deg2rad(abs(self.aci))
            doldur = max((w * np.cos(th) + h * np.sin(th)) / w, (w * np.sin(th) + h * np.cos(th)) / h)
            M = cv2.getRotationMatrix2D((w / 2, h / 2), self.aci, self.zoom * doldur)
            # kaydirma: goruntunun hangi kismi merkeze gelsin (% genislik/yukseklik), zoom'la olceklenir
            M[0, 2] -= self.kx / 100.0 * w * self.zoom * doldur
            M[1, 2] -= self.ky / 100.0 * h * self.zoom * doldur
            img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        kod = None
        yatay = self.yatay != self.d180   # 180 derece = yatay + dikey cevirme
        dikey = self.dikey != self.d180
        if yatay and dikey:
            kod = -1
        elif yatay:
            kod = 1
        elif dikey:
            kod = 0
        if kod is not None:
            img = cv2.flip(img, kod)
        self.ms = (time.perf_counter() - t) * 1000
        return img

    def durum(self):
        return {"aci": self.aci, "d180": self.d180, "yatay": self.yatay, "dikey": self.dikey,
                "zoom": self.zoom, "kx": self.kx, "ky": self.ky, "geo_ms": round(self.ms, 2)}


def kamera_hazir_mi(cihaz):
    """Kart yeniden basladiktan sonra gereken adimlari kontrol eder; eksikse net mesajla cikar."""
    eksik = []
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        eksik.append("root degilsiniz -> 'sudo su'")
    if "TIDLExecutionProvider" not in rt.get_available_providers():
        eksik.append("Edge AI ortami yuklu degil -> 'source /opt/t3-edgeai-env'")
    if not os.path.exists(cihaz):
        eksik.append(f"{cihaz} yok -> '/opt/edgeai-gst-apps/scripts/setup_cameras.sh' (her acilista bir kez)")
    if eksik:
        print("\nKAMERA/ORTAM HAZIR DEGIL. Kart yeniden basladiysa sirasiyla:")
        for e in eksik:
            print("  -", e)
        sys.exit(1)


def imx219_hatti(cihaz, subdev, w, h):
    """TI edgeai-gst-apps 11.00 (gst_wrapper.py + gst_plugins_map.yaml j722s) ile ayni IMX219 hatti:
    bayer -> tiovxisp (VISS + 2A, /opt/imaging/imx219 DCC) -> NV12 -> tiovxmultiscaler -> RGB -> appsink."""
    dcc = "/opt/imaging/imx219/linear"
    return (
        f"v4l2src device={cihaz} io-mode=5 ! queue leaky=2 ! "
        f"video/x-bayer,width=1920,height=1080,format=rggb ! "
        f"tiovxisp sink_0::device={subdev} sensor-name=SENSOR_SONY_IMX219_RPI "
        f"dcc-isp-file={dcc}/dcc_viss.bin sink_0::dcc-2a-file={dcc}/dcc_2a.bin format-msb=7 ! "
        f"video/x-raw,format=NV12 ! tiovxmultiscaler target=0 ! video/x-raw,format=NV12,width={w},height={h} ! "
        f"tiovxdlcolorconvert out-pool-size=4 ! video/x-raw,format=RGB ! "
        f"appsink name=sink max-buffers=2 drop=true sync=false"
    )


class GstOkuyucu:
    """Once OpenCV'nin GStreamer destegini dener; yoksa dogrudan GStreamer (gi) appsink kullanir.
    read() -> (ok, BGR kare)"""

    def __init__(self, hat, w, h):
        self.w, self.h = w, h
        self.cap = None
        if "GStreamer:                   YES" in cv2.getBuildInformation():
            cap = cv2.VideoCapture(hat.replace("format=RGB !", "format=RGB ! videoconvert ! video/x-raw,format=BGR !"),
                                   cv2.CAP_GSTREAMER)
            if cap.isOpened():
                self.cap = cap
                print("kamera: OpenCV CAP_GSTREAMER")
                return
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init(None)
        self.Gst = Gst
        self.pipe = Gst.parse_launch(hat)
        self.sink = self.pipe.get_by_name("sink")
        if self.pipe.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            sys.exit("HATA: GStreamer hatti baslamadi. setup_cameras.sh calisti mi? GST_DEBUG=2 ile tekrar deneyin.")
        print("kamera: GStreamer appsink (gi)")

    def isOpened(self):
        return True

    def read(self):
        if self.cap is not None:
            return self.cap.read()
        ornek = self.sink.emit("try-pull-sample", 5 * self.Gst.SECOND)
        if ornek is None:
            return False, None
        buf = ornek.get_buffer()
        ok, m = buf.map(self.Gst.MapFlags.READ)
        if not ok:
            return False, None
        kare = np.frombuffer(m.data, np.uint8)[: self.w * self.h * 3].reshape(self.h, self.w, 3)[:, :, ::-1].copy()
        buf.unmap(m)
        return True, kare

    def release(self):
        if self.cap is not None:
            self.cap.release()
        else:
            self.pipe.set_state(self.Gst.State.NULL)


SAYFA = """<!doctype html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>T3 canlı tespit</title>
<style>
body{margin:0;background:#111;color:#ddd;font:14px system-ui,sans-serif}
.kap{display:flex;gap:16px;padding:12px;flex-wrap:wrap;justify-content:center}
#gor{max-width:960px;width:100%;height:auto;border-radius:6px;background:#000;display:block}
#gor.sigdir{max-width:none;width:auto;max-height:calc(100vh - 24px)}
.pan{background:#1c1c1c;border-radius:6px;padding:12px;min-width:220px;max-width:260px}
.pan h3{margin:0 0 8px;font-size:15px;color:#fff}
.sat{display:flex;justify-content:space-between;padding:2px 0}
.deg{font-variant-numeric:tabular-nums;color:#fff}
button{background:#333;color:#eee;border:1px solid #444;border-radius:4px;padding:6px 10px;margin:4px 4px 0 0;cursor:pointer}
button:hover{background:#444}
button.acik{background:#1d5c2e;border-color:#2e8b47}
#kayitBtn.kayitta{background:#7a1010;border-color:#a33}
#nokta{display:none;width:10px;height:10px;border-radius:50%;background:#e22;margin-right:6px;animation:y 1s infinite}
@keyframes y{50%{opacity:.2}}
input[type=range]{width:100%}
a{color:#8ab4f8}
.araba{color:#ffa500}.arama_kurtarma{color:#4b7bff}.insan{color:#2ecc40}
</style></head><body><div class="kap">
<div><img id="gor" src="/akis" alt="canlı görüntü"></div>
<div class="pan">
<h3>Durum</h3>
<div class="sat"><span>FPS</span><span class="deg" id="fps">-</span></div>
<div class="sat"><span>Model</span><span class="deg" id="ms">-</span></div>
<h3 style="margin-top:12px">Karedeki tespitler</h3>
<div class="sat" id="r0"><span class="araba">araba</span><span class="deg" id="s0">0</span></div>
<div class="sat" id="r1"><span class="arama_kurtarma">arama_kurtarma</span><span class="deg" id="s1">0</span></div>
<div class="sat" id="r2"><span class="insan">insan</span><span class="deg" id="s2">0</span></div>
<h3 style="margin-top:12px">Güven eşiği: <span id="esikY">-</span></h3>
<input type="range" id="esik" min="0.05" max="0.95" step="0.05">
<h3 style="margin-top:12px">Işık</h3>
<div class="sat"><span>Parlaklık</span><span class="deg" id="parY">0</span></div>
<input type="range" id="par" min="-100" max="100" step="5">
<div class="sat"><span>Kontrast</span><span class="deg" id="konY">1.00</span></div>
<input type="range" id="kon" min="0.5" max="2" step="0.05">
<button id="otoBtn">Oto ışık: kapalı</button><button id="claheBtn">CLAHE: kapalı</button><button id="sifBtn">Sıfırla</button>
<div class="sat"><span>Ortalama / kazanç</span><span class="deg" id="ort">-</span></div>
<div class="sat"><span>Işık işlemi</span><span class="deg" id="ims">-</span></div>
<h3 style="margin-top:12px">Kamera açısı</h3>
<div class="sat"><span>Döndür</span><span class="deg" id="aciY">0°</span></div>
<input type="range" id="aci" min="-15" max="15" step="0.5">
<div class="sat"><span>Yakınlaştır</span><span class="deg" id="zoomY">1.00x</span></div>
<input type="range" id="zoom" min="1" max="3" step="0.05">
<div class="sat"><span>Kaydır X / Y</span><span class="deg" id="kY">0 / 0</span></div>
<input type="range" id="kx" min="-30" max="30" step="1"><input type="range" id="ky" min="-30" max="30" step="1">
<button id="d180Btn">180°</button><button id="yatayBtn">Yatay çevir</button><button id="dikeyBtn">Dikey çevir</button><button id="geoSifBtn">Sıfırla</button>
<div class="sat"><span>Açı işlemi</span><span class="deg" id="gms">-</span></div>
<h3 style="margin-top:12px">Kayıt</h3>
<div class="sat" style="justify-content:flex-start;align-items:center"><span id="nokta"></span><span id="kSure">kayıt yok</span></div>
<button id="kayitBtn">Kayıt başlat</button>
<div id="son" style="margin-top:6px"></div>
<h3 style="margin-top:12px">Görüntü</h3>
<button id="sigBtn">Ekrana sığdır</button><button id="tamBtn">Tam ekran</button>
</div></div>
<script>
const $=id=>document.getElementById(id);
let kayitta=false, esikDegisiyor=false, isikDegisiyor=false, isikDurum={oto:false,clahe:false};
const isikGonder=q=>fetch('/isik?'+q,{method:'POST'});
let geoDegisiyor=false, geoDurum={d180:false,yatay:false,dikey:false};
const geoGonder=q=>fetch('/geo?'+q,{method:'POST'});
async function durum(){
  try{
    const d=await (await fetch('/durum')).json();
    $('fps').textContent=d.fps.toFixed(1); $('ms').textContent=d.ms.toFixed(1)+' ms';
    for(let i=0;i<3;i++){ $('s'+i).textContent=d.sayim[i]; $('r'+i).style.display=(d.siniflar||[0,1,2]).includes(i)?'flex':'none'; }
    if(!esikDegisiyor){ $('esik').value=d.esik; }
    $('esikY').textContent=Number(d.esik).toFixed(2);
    kayitta=d.kayit;
    $('kayitBtn').disabled=!!d.kapaniyor;
    $('kayitBtn').textContent=d.kapaniyor?'Kaydediliyor...':(kayitta?'Kaydı durdur':'Kayıt başlat');
    $('kayitBtn').classList.toggle('kayitta',kayitta);
    $('nokta').style.display=kayitta?'inline-block':'none';
    $('kSure').textContent=d.kapaniyor?'dosya kapanıyor...':kayitta?('kayıtta '+Math.floor(d.kayit_sure/60)+':'+String(Math.floor(d.kayit_sure%60)).padStart(2,'0')):'kayıt yok';
    if(d.isik){
      const i=d.isik;
      if(!isikDegisiyor){ $('par').value=i.parlaklik; $('kon').value=i.kontrast; }
      $('parY').textContent=Math.round(i.parlaklik); $('konY').textContent=Number(i.kontrast).toFixed(2);
      $('otoBtn').textContent='Oto ışık: '+(i.oto?'açık':'kapalı'); $('otoBtn').classList.toggle('acik',i.oto);
      $('claheBtn').textContent='CLAHE: '+(i.clahe?'açık':'kapalı'); $('claheBtn').classList.toggle('acik',i.clahe);
      $('ort').textContent=i.ortalama+' / x'+i.kazanc; $('ims').textContent=i.isik_ms+' ms';
      isikDurum=i;
    }
    if(d.geo){
      const g=d.geo;
      if(!geoDegisiyor){ $('aci').value=g.aci; $('zoom').value=g.zoom; $('kx').value=g.kx; $('ky').value=g.ky; }
      $('aciY').textContent=Number(g.aci).toFixed(1)+'°'; $('zoomY').textContent=Number(g.zoom).toFixed(2)+'x';
      $('kY').textContent=Math.round(g.kx)+' / '+Math.round(g.ky); $('gms').textContent=g.geo_ms+' ms';
      for(const k of ['d180','yatay','dikey']) $(k+'Btn').classList.toggle('acik',g[k]);
      geoDurum=g;
    }
    const son=$('son'); son.textContent='';
    if(d.son_kayit){ const a=document.createElement('a'); a.href='/kayit/son'; a.textContent='Hazır: son kaydı indir ('+d.son_kayit+')'; son.appendChild(a); }
  }catch(e){}
}
setInterval(durum,500); durum();
$('esik').addEventListener('input',()=>{esikDegisiyor=true; $('esikY').textContent=Number($('esik').value).toFixed(2);});
$('esik').addEventListener('change',async()=>{await fetch('/esik?deger='+$('esik').value,{method:'POST'}); esikDegisiyor=false;});
for(const [id,ad] of [['par','parlaklik'],['kon','kontrast']]){
  $(id).addEventListener('input',()=>{isikDegisiyor=true; isikGonder(ad+'='+$(id).value);});
  $(id).addEventListener('change',()=>{isikGonder(ad+'='+$(id).value).then(()=>{isikDegisiyor=false;});});
}
$('otoBtn').addEventListener('click',async()=>{await isikGonder('oto='+(isikDurum.oto?0:1)); durum();});
$('claheBtn').addEventListener('click',async()=>{await isikGonder('clahe='+(isikDurum.clahe?0:1)); durum();});
$('sifBtn').addEventListener('click',async()=>{await isikGonder('sifirla=1'); durum();});
for(const id of ['aci','zoom','kx','ky']){
  $(id).addEventListener('input',()=>{geoDegisiyor=true; geoGonder(id+'='+$(id).value);});
  $(id).addEventListener('change',()=>{geoGonder(id+'='+$(id).value).then(()=>{geoDegisiyor=false;});});
}
for(const k of ['d180','yatay','dikey']) $(k+'Btn').addEventListener('click',async()=>{await geoGonder(k+'='+(geoDurum[k]?0:1)); durum();});
$('geoSifBtn').addEventListener('click',async()=>{await geoGonder('sifirla=1'); durum();});
$('kayitBtn').addEventListener('click',async()=>{await fetch(kayitta?'/kayit/dur':'/kayit/basla',{method:'POST'}); durum();});
$('sigBtn').addEventListener('click',()=>{const s=$('gor').classList.toggle('sigdir'); $('sigBtn').textContent=s?'Normal boyut':'Ekrana sığdır';});
$('tamBtn').addEventListener('click',()=>{const g=$('gor'); (g.requestFullscreen||g.webkitRequestFullscreen).call(g);});
</script></body></html>"""


class Yayin:
    """Ek paket gerektirmeyen web arayuzu: http://KART_IP:PORT/
    MJPEG akis + durum paneli + canli esik + web'den kayit. Tespit dongusunu beklemez."""

    def __init__(self, port, boyut, kalite, esik, kayit_klasor, kayit_boyut=(960, 540), kayit_fps=10):
        self.kare = None
        self.sayac = 0
        self.kosul = threading.Condition()
        self.kilit = threading.Lock()
        self.durum = {"fps": 0.0, "ms": 0.0, "sayim": [0, 0, 0]}
        self.esik = esik
        self.yw, self.yh = boyut
        self.kalite = kalite
        self.kayit_klasor = kayit_klasor
        self.kayit_istek = None  # "basla" / "dur" (dongu uygular)
        self.kayit_yazici = None
        self.kapanan = None  # durdurulmus, arka planda kapanmakta olan kayit
        self.kayit_boyut, self.kayit_fps = kayit_boyut, kayit_fps
        self.kayit_bas = 0.0
        self.son_kayit = None
        self.isik = None
        self.geo = None
        yayin = self

        class Isleyici(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _yanit(self, kod, govde=b"", tip="text/plain; charset=utf-8", ek=None):
                self.send_response(kod)
                self.send_header("Content-Type", tip)
                self.send_header("Content-Length", str(len(govde)))
                self.send_header("Cache-Control", "no-cache")
                for k, v in (ek or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(govde)

            def do_POST(self):
                if self.path.startswith("/esik"):
                    try:
                        d = float(self.path.split("deger=")[1])
                        yayin.esik = min(max(d, 0.01), 0.99)
                    except (IndexError, ValueError):
                        return self._yanit(400, b"hatali deger")
                    return self._yanit(200, b"ok")
                if self.path.startswith("/isik") and yayin.isik is not None:
                    from urllib.parse import parse_qs, urlparse
                    q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
                    i = yayin.isik
                    try:
                        if "parlaklik" in q:
                            i.parlaklik = float(np.clip(float(q["parlaklik"]), -100, 100))
                        if "kontrast" in q:
                            i.kontrast = float(np.clip(float(q["kontrast"]), 0.5, 2.0))
                        if "oto" in q:
                            i.oto = q["oto"] == "1"
                        if "clahe" in q:
                            i.clahe = q["clahe"] == "1"
                        if q.get("sifirla") == "1":
                            i.parlaklik, i.kontrast, i.oto, i.clahe = 0.0, 1.0, False, False
                    except ValueError:
                        return self._yanit(400, b"hatali deger")
                    return self._yanit(200, b"ok")
                if self.path.startswith("/geo") and yayin.geo is not None:
                    from urllib.parse import parse_qs, urlparse
                    q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
                    g = yayin.geo
                    try:
                        if "aci" in q:
                            g.aci = float(np.clip(float(q["aci"]), -15, 15))
                        if "zoom" in q:
                            g.zoom = float(np.clip(float(q["zoom"]), 1.0, 3.0))
                        if "kx" in q:
                            g.kx = float(np.clip(float(q["kx"]), -30, 30))
                        if "ky" in q:
                            g.ky = float(np.clip(float(q["ky"]), -30, 30))
                        for k in ("d180", "yatay", "dikey"):
                            if k in q:
                                setattr(g, k, q[k] == "1")
                        if q.get("sifirla") == "1":
                            g.sifirla()
                    except ValueError:
                        return self._yanit(400, b"hatali deger")
                    return self._yanit(200, b"ok")
                if self.path == "/kayit/basla":
                    with yayin.kilit:
                        yayin.kayit_istek = "basla"
                    return self._yanit(200, b"ok")
                if self.path == "/kayit/dur":
                    with yayin.kilit:
                        yayin.kayit_istek = "dur"
                    return self._yanit(200, b"ok")
                self._yanit(404, b"yok")

            def do_GET(self):
                if self.path.startswith("/akis"):
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    son = -1
                    try:
                        while True:
                            with yayin.kosul:
                                yayin.kosul.wait_for(lambda: yayin.sayac != son, timeout=5)
                                kare, son = yayin.kare, yayin.sayac
                            if kare is None:
                                continue
                            h, w = kare.shape[:2]
                            r = min(yayin.yw / w, yayin.yh / h, 1.0)
                            if r < 1.0:
                                kare = cv2.resize(kare, (int(w * r), int(h * r)), interpolation=cv2.INTER_AREA)
                            ok, jpg = cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, yayin.kalite])
                            self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(jpg)).encode() + b"\r\n\r\n" + jpg.tobytes() + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        return
                elif self.path.startswith("/durum"):
                    with yayin.kilit:
                        kapaniyor = yayin.kapanan is not None and not yayin.kapanan.bitti
                        d = dict(yayin.durum, esik=yayin.esik, kayit=yayin.kayit_yazici is not None,
                                 kapaniyor=kapaniyor,
                                 kayit_sure=(time.time() - yayin.kayit_bas) if yayin.kayit_yazici else 0,
                                 son_kayit=(os.path.basename(yayin.son_kayit)
                                            if yayin.son_kayit and yayin.kayit_yazici is None and not kapaniyor else None),
                                 isik=yayin.isik.durum() if yayin.isik else None,
                                 geo=yayin.geo.durum() if yayin.geo else None,
                                 siniflar=sorted(IZINLI))
                    self._yanit(200, json.dumps(d).encode(), "application/json")
                elif self.path.startswith("/kayit/son"):
                    with yayin.kilit:
                        hazir = yayin.kayit_yazici is None and (yayin.kapanan is None or yayin.kapanan.bitti)
                        yol = yayin.son_kayit if hazir else None
                    if not yol or not os.path.isfile(yol):
                        return self._yanit(404, "indirilecek bitmis kayit yok".encode())
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(os.path.getsize(yol)))
                    self.send_header("Content-Disposition", f'attachment; filename="{os.path.basename(yol)}"')
                    self.end_headers()
                    with open(yol, "rb") as f:
                        shutil.copyfileobj(f, self.wfile)
                else:
                    self._yanit(200, SAYFA.encode(), "text/html; charset=utf-8")

        self.sunucu = ThreadingHTTPServer(("0.0.0.0", port), Isleyici)
        self.sunucu.daemon_threads = True
        threading.Thread(target=self.sunucu.serve_forever, daemon=True).start()
        print(f"yayin: http://<kart-ip>:{port}/  (kayitlar: {kayit_klasor})")

    def guncelle(self, kare, fps, ms, siniflar):
        """Dongu her karede cagirir: durum + web kaydi (yazici sadece bu iş parcaciginda kullanilir)."""
        sayim = [int((siniflar == i).sum()) for i in range(3)]
        with self.kilit:
            self.durum = {"fps": float(fps), "ms": float(ms), "sayim": sayim}
            istek, self.kayit_istek = self.kayit_istek, None
            if istek == "basla" and self.kayit_yazici is None and (self.kapanan is None or self.kapanan.bitti):
                os.makedirs(self.kayit_klasor, exist_ok=True)
                yol = os.path.join(self.kayit_klasor, time.strftime("kayit_%Y%m%d_%H%M%S.mp4"))
                self.kayit_yazici = ZamanliYazici(yol, kayit_boyutu(kare, self.kayit_boyut), self.kayit_fps)
                self.kayit_bas, self.son_kayit = time.time(), yol
                print("web kaydi basladi:", yol)
            elif istek == "dur" and self.kayit_yazici is not None:
                self.kayit_yazici.dur()  # aninda biter, dosya arka planda kapanir
                self.kapanan, self.kayit_yazici = self.kayit_yazici, None
                print("web kaydi bitti:", self.son_kayit)
            if self.kayit_yazici is not None:
                self.kayit_yazici.write(kare)
        with self.kosul:
            self.kare = kare
            self.sayac += 1
            self.kosul.notify_all()

    def kapat(self):
        with self.kilit:
            y, self.kayit_yazici = self.kayit_yazici, None
        if y is not None:
            y.release()
        if self.kapanan is not None:
            self.kapanan.is_.join()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--resimler")
    ap.add_argument("--video", help="/dev/videoN (USB) ya da video dosyasi")
    ap.add_argument("--csi", choices=["imx219"], help="CSI kamera (GStreamer + ISP)")
    ap.add_argument("--csi-cihaz", default="/dev/video-imx219-cam0")
    ap.add_argument("--csi-subdev", default="/dev/v4l-imx219-subdev0")
    ap.add_argument("--csi-boyut", default="1280x720", help="ISP sonrasi kare boyutu (GxY)")
    ap.add_argument("--gst", help="ozel GStreamer hatti (appsink name=sink, format=RGB ile bitmeli)")
    ap.add_argument("--parlaklik", type=float, default=0.0, help="-100..100 (web'den de degisir)")
    ap.add_argument("--kontrast", type=float, default=1.0, help="0.5..2.0 (web'den de degisir)")
    ap.add_argument("--oto-isik", action="store_true", help="otomatik isik ayari acik baslasin")
    ap.add_argument("--clahe", action="store_true", help="CLAHE (yerel kontrast) acik baslasin")
    ap.add_argument("--dondur", type=float, default=0.0, help="ince dondurme derece (-15..15, + = saat yonu tersi)")
    ap.add_argument("--dondur180", action="store_true", help="goruntuyu 180 derece cevir (kamera ters takiliysa)")
    ap.add_argument("--yatay-cevir", action="store_true")
    ap.add_argument("--dikey-cevir", action="store_true")
    ap.add_argument("--yakinlastir", type=float, default=1.0, help="1..3")
    ap.add_argument("--kaydir-x", type=float, default=0.0, help="-30..30 (%% genislik)")
    ap.add_argument("--kaydir-y", type=float, default=0.0, help="-30..30 (%% yukseklik)")
    ap.add_argument("--sure", type=float, default=0, help="kamera: kac saniye calissin (0 = Ctrl+C'ye kadar)")
    ap.add_argument("--adet", type=int, default=50)
    ap.add_argument("--esik", type=float, default=0.3, help="cizim/sayim esigi")
    ap.add_argument("--kaydet", help="cizilmis cikti videosu (.mp4) ya da resim klasoru")
    ap.add_argument("--siniflar", default="arama_kurtarma,insan",
                    help="gosterilecek siniflar, virgulle (araba da istenirse: araba,arama_kurtarma,insan)")
    ap.add_argument("--yayin", type=int, default=0, help="tarayicidan izleme portu (orn. 8080)")
    ap.add_argument("--yayin-boyut", default="960x540", help="yayin karesi en fazla bu boyut (GxY)")
    ap.add_argument("--yayin-kalite", type=int, default=70, help="yayin JPEG kalitesi (1-100)")
    ap.add_argument("--kayit-boyut", default="960x540", help="kayit en fazla bu boyut (kart CPU'su icin)")
    ap.add_argument("--kayit-fps", type=int, default=10)
    ap.add_argument("--kayit-klasor", default=os.path.join(os.getcwd(), "kayitlar"), help="web'den baslatilan kayitlar")
    ap.add_argument("--goster", action="store_true", help="ekrana pencere ac (monitor bagliysa)")
    ap.add_argument("--cpu", action="store_true", help="TIDL kapali, sadece CPU (karsilastirma icin)")
    a = ap.parse_args()
    global IZINLI
    istenen = [x.strip() for x in a.siniflar.split(",") if x.strip()]
    bilinmeyen = [x for x in istenen if x not in SINIFLAR]
    if bilinmeyen or not istenen:
        sys.exit(f"HATA: --siniflar icinde bilinmeyen sinif {bilinmeyen}. Secenekler: {','.join(SINIFLAR)}")
    IZINLI = {SINIFLAR.index(x) for x in istenen}
    print("gosterilen siniflar:", ", ".join(SINIFLAR[i] for i in sorted(IZINLI)))

    model = os.path.join(os.path.expanduser(a.model), "model.onnx")
    art = os.path.join(os.path.expanduser(a.model), "artifacts")
    print("providers:", rt.get_available_providers())
    if a.cpu:
        sess = rt.InferenceSession(model, providers=["CPUExecutionProvider"])
    else:
        if "TIDLExecutionProvider" not in rt.get_available_providers():
            sys.exit("HATA: TIDLExecutionProvider yok. 'sudo su' + 'source /opt/t3-edgeai-env' yaptiniz mi?")
        sess = rt.InferenceSession(model, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                   provider_options=[{"artifacts_folder": art, "debug_level": 0}, {}],
                                   sess_options=rt.SessionOptions())
    ad = sess.get_inputs()[0].name

    # isinma
    bos = np.full((480, 640, 3), 114, np.uint8)
    for _ in range(5):
        tespit(sess, ad, bos, a.esik)

    sureler, toplam_kare = [], []
    if a.resimler:
        yollar = sorted(glob.glob(os.path.join(os.path.expanduser(a.resimler), "*.jpg")) +
                        glob.glob(os.path.join(os.path.expanduser(a.resimler), "*.png")))[: a.adet]
        if a.kaydet:
            os.makedirs(a.kaydet, exist_ok=True)
        for y in yollar:
            img = cv2.imread(y)
            t0 = time.perf_counter()
            b, s, c, ms = tespit(sess, ad, img, a.esik)
            toplam_kare.append((time.perf_counter() - t0) * 1000)
            sureler.append(ms)
            print(f"{os.path.basename(y)[:45]:45s} {len(b):2d} tespit  model {ms:6.1f} ms")
            if a.kaydet:
                cv2.imwrite(os.path.join(a.kaydet, os.path.basename(y)), ciz(img, b, s, c))
    elif a.video or a.csi or a.gst:
        if a.csi:
            kamera_hazir_mi(a.csi_cihaz)
        if a.csi or a.gst:
            w, h = [int(v) for v in a.csi_boyut.split("x")]
            hat = a.gst or imx219_hatti(a.csi_cihaz, a.csi_subdev, w, h)
            print("GStreamer:", hat)
            cap = GstOkuyucu(hat, w, h)
        else:
            kaynak = int(a.video.replace("/dev/video", "")) if a.video.startswith("/dev/video") else a.video
            cap = cv2.VideoCapture(kaynak)
        if not cap.isOpened():
            sys.exit(f"HATA: {a.video} acilamadi (ls /dev/video* ile kamerayi bulun)")
        baslangic = time.time()
        yayin = (Yayin(a.yayin, [int(v) for v in a.yayin_boyut.split("x")], a.yayin_kalite, a.esik,
                       a.kayit_klasor, [int(v) for v in a.kayit_boyut.split("x")], a.kayit_fps)
                 if a.yayin else None)
        isik = Isik(a.parlaklik, a.kontrast, a.oto_isik, a.clahe)
        geo = Geometri(a.dondur, a.dondur180, a.yatay_cevir, a.dikey_cevir, a.yakinlastir, a.kaydir_x, a.kaydir_y)
        if yayin:
            yayin.isik = isik
            yayin.geo = geo
        yazici = None
        n = 0
        try:
            while True:
                ok, img = cap.read()
                if not ok or (a.sure and time.time() - baslangic > a.sure):
                    break
                t0 = time.perf_counter()
                img = isik.uygula(geo.uygula(img))
                b, s, c, ms = tespit(sess, ad, img, yayin.esik if yayin else a.esik)
                toplam_kare.append((time.perf_counter() - t0) * 1000)
                sureler.append(ms)
                img = ciz(img, b, s, c)
                fps = 1000 / np.mean(toplam_kare[-30:])
                cv2.putText(img, f"{fps:.1f} FPS  model {ms:.1f} ms", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                if yayin:
                    yayin.guncelle(img, fps, ms, c)
                if a.kaydet:
                    if yazici is None:
                        yazici = ZamanliYazici(a.kaydet, kayit_boyutu(img, [int(v) for v in a.kayit_boyut.split("x")]),
                                               a.kayit_fps)
                    yazici.write(img)
                if a.goster:
                    cv2.imshow("T3 YOLOX-s-lite", img)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                n += 1
                if n % 30 == 0:
                    print(f"kare {n}: {fps:.1f} FPS, model {np.mean(sureler[-30:]):.1f} ms")
        except KeyboardInterrupt:
            print("\ndurduruldu (Ctrl+C)")
        if yayin:
            yayin.kapat()
        cap.release()
        if yazici:
            yazici.release()
    else:
        sys.exit("--resimler, --video, --csi ya da --gst verin")

    if sureler:
        m = np.array(sureler)
        t = np.array(toplam_kare)
        print(f"\n{len(m)} kare | model (sess.run): ort {m.mean():.1f} ms, medyan {np.median(m):.1f} ms, "
              f"en kotu {m.max():.1f} ms -> {1000 / m.mean():.1f} FPS")
        print(f"on isleme dahil: ort {t.mean():.1f} ms -> {1000 / t.mean():.1f} FPS")


if __name__ == "__main__":
    main()
