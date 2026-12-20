#!/usr/bin/env python3
"""Tespit (kamera) + yatis (Gemstone IMU) -> servo komutu. Yalniz YER gosterimi.
  python3 yonelme.py          servolari oynatir
  python3 yonelme.py --kuru   komutu yalniz ekrana yazar
  python3 yonelme.py --yon    burnun yonunu karta ogretir (kartin ucaktaki yeri degisince bir kez)
  python3 yonelme.py --sina   hesaplari dener"""
import glob, json, math, os, sys, time

KAYIT = "/home/gemstone/kayitlar/*_%s/tespit.jsonl"   # %s: acilis kimligi; kartin saati geri kaldigi icin tarihe guvenilmez
GEN, YUK = 1280, 720
YON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yon.json")   # burnun yonu (IMU eksenlerinde), --yon yazar
EN_COK_BURUN = 20           # hedef yukarida/asagidayken istenen burun acisi (derece)
EN_COK_YATIS = 45           # hedef goruntunun kenarindayken istenen yatis (derece)
USTUSTE, KAYIP_SN = 3, 1.0  # bu kadar kare gormeden komut yok; bu kadar gormeyince servolar ortaya
KAZANC = 4.0                # buyudukce ortadan az sapan hedefte de yuzeyler belirgin oynar
TAM_ACI = 25                # bu kadar derecelik hata yuzeyi sonuna kadar oynatir; kuculdukce IMU tepkisi sertlesir
BURUN_TAM = 10              # burun icin ayni sey: bu kadar derecede kuyruk sonuna kadar gider
HZ, YUMUSAT = 50, 0.5       # komut hizi; YUMUSAT yalniz kameradaki yere uygulanir, IMU beklemez
ATLAMA = 250                # hedef bir karede bundan cok (piksel) yer degistirmez


def komut(hedef, yatis, burun):
    """hedef (piksel ya da None), yatis (+ sag kanat asagi), burun (+ yukari) -> kanatcik (+ sag), irtifa (+ asagi), -1..1
    Kamera istenen yatis ve burun acisini verir, IMU simdiki aciyi; yuzey aradaki farka gore oynar.
    Hedef yokken istenen acilar 0'dir (ucagi duzeltir)."""
    kirp = lambda v: max(-1.0, min(1.0, v))
    if hedef is None: return kirp(-yatis / TAM_ACI), kirp(burun / BURUN_TAM)
    x, y, r = (hedef[0] - GEN / 2) / (GEN / 2), (hedef[1] - YUK / 2) / (GEN / 2), math.radians(yatis)
    sag, asagi = x * math.cos(r) - y * math.sin(r), x * math.sin(r) + y * math.cos(r)  # ufka gore yon
    return kirp((EN_COK_YATIS * kirp(KAZANC * sag) - yatis) / TAM_ACI), kirp((burun + EN_COK_BURUN * kirp(KAZANC * asagi * GEN / YUK)) / BURUN_TAM)


def sec(kutular, hedef):
    """Hedef varken ona en yakin kutu (ATLAMA pikselden uzaksa yok say), yokken en yuksek puanli. Merkez dondurur."""
    m = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[4]) for b in kutular]
    if not m: return None
    if hedef is None: return max(m, key=lambda v: v[2])[:2]
    y = min(m, key=lambda v: math.dist(v[:2], hedef))
    return y[:2] if math.dist(y[:2], hedef) < ATLAMA else None


nokta = lambda p, q: sum(i * j for i, j in zip(p, q))
carp = lambda p, q: [p[1]*q[2]-p[2]*q[1], p[2]*q[0]-p[0]*q[2], p[0]*q[1]-p[1]*q[0]]
def birim(v): n = math.hypot(*v); return [i / n for i in v]
def dik(v, u): return birim([i - nokta(v, u) * j for i, j in zip(v, u)])   # v'nin u'ya dik kismi


class Durus:
    """Yukari yonunu govdede izler: jiroskop aninda, ivme yavasca duzeltir. Acilistaki durus duz sayilir."""
    def __init__(self, a, ileri):
        self.u = self.duz = birim(a); self.t = time.monotonic()
        self.ileri = dik(ileri, self.duz); self.sol = carp(self.duz, self.ileri)
    def acilar(self):
        yatis = math.degrees(math.atan2(nokta(self.u, self.sol), nokta(self.u, self.duz)))
        return yatis, math.degrees(math.asin(max(-1, min(1, nokta(self.u, self.ileri)))))
    def guncelle(self, a, g, t):
        dt, self.t = t - self.t, t
        w = carp([math.radians(v) * dt for v in g], self.u)
        n = math.hypot(*a); k = min(1, dt / 0.5) if 0.8 < n < 1.2 else 0     # sarsinti varken ivmeye guvenme
        self.u = birim([(1 - k) * (i - j) + k * v / (n or 1) for i, j, v in zip(self.u, w, a)])
        return self.acilar()


def yon_bul():
    from imu import Imu
    imu = Imu()
    def ort(n=50):
        v = []
        for _ in range(n): v.append(imu.oku()[0]); time.sleep(0.01)
        return birim([sum(k) / n for k in zip(*v)]), max(max(k) - min(k) for k in zip(*v))
    aci = lambda p, q: math.degrees(math.acos(max(-1, min(1, nokta(p, q)))))
    def bekle(uygun, istenen):
        """Aci uygun aralikta ve 1 sn boyunca 8 dereceden az oynuyorsa kabul eder; elin titremesi sorun olmaz."""
        son, gecmis = time.monotonic() + 120, []
        while time.monotonic() < son:
            u, _ = ort(20); gecmis = (gecmis + [u])[-5:]; a = aci(u, duz)
            print(f"\r   egim {a:3.0f} derece (istenen {istenen})   ", end="", flush=True)
            if len(gecmis) == 5 and all(uygun(aci(g, duz)) and aci(g, u) < 8 for g in gecmis):
                print(); return birim([sum(k) for k in zip(*gecmis)])
        sys.exit("\n2 dakikada olmadi. Son egimi yukaridaki satirdan bana yazin")
    print("1) Ucagi DUZ ve hareketsiz tutun...", flush=True); time.sleep(3)
    duz, oynama = ort(100)
    if oynama > 0.3: sys.exit("Kart kipirdadi, yeniden calistirin")
    print("2) BURNU YUKARI kaldirin (yarim dik) ve oyle TUTUN...", flush=True)
    ileri = dik(bekle(lambda a: 20 < a < 80, "20-80"), duz)
    print("   tamam. 3) Yeniden DUZE getirin...", flush=True); bekle(lambda a: a < 12, "0-12")
    print("   tamam. 4) SAGA YATIRIN (sag kanat asagi) ve oyle TUTUN...", flush=True)
    ds = Durus(duz, ileri); ds.u = bekle(lambda a: 20 < a < 80, "20-80"); yatis, burun = ds.acilar()
    if yatis < 20 or abs(burun) > 20:
        sys.exit(f"UYUSMADI (yatis {yatis:+.0f}, burun {burun:+.0f}), kaydedilmedi. Yeniden calistirin")
    json.dump([round(i, 4) for i in ileri], open(YON, "w"))
    print(f"YON KAYDEDILDI {[round(i, 2) for i in ileri]} (saga yatista yatis {yatis:+.0f}, burun {burun:+.0f})", flush=True)


class Tespitler:
    """En yeni tespit.jsonl dosyasinin sonunu izler."""
    def __init__(self): self.yol, self.f, self.bak, self.kalan = None, None, 0, ""
    def oku(self):
        if time.monotonic() > self.bak:
            self.bak = time.monotonic() + 1
            d = glob.glob(KAYIT.replace("%s", open("/proc/sys/kernel/random/boot_id").read()[:8]))
            y = max(d, key=os.path.getmtime) if d else None
            if y != self.yol: self.yol, self.f, self.kalan = y, open(y), ""; self.f.seek(0, 2)
        if not self.f: return []
        *satirlar, self.kalan = (self.kalan + self.f.read()).split("\n")
        return [k for k in map(json.loads, satirlar) if "kutular" in k]


def ana(kuru, tespit=None, bildir=None):
    from imu import Imu
    if not os.path.exists(YON): sys.exit("ONCE YON AYARI: python3 ~/yonelme/yonelme.py --yon")
    imu = Imu(); print("IMU sifirlaniyor, ucagi KANATLARI DUZ ve hareketsiz tutun...", flush=True); imu.kalibre()
    a = [sum(v) / 100 for v in zip(*(imu.oku()[0] for _ in range(100)))]
    durus, tespit, servo = Durus(a, json.load(open(YON))), tespit or Tespitler(), None
    if not kuru:
        from servo import Servo
        servo = Servo()
        if not 4.5 <= servo.guc[1] <= 8.6: sys.exit("servo hattinda uygun gerilim yok: %.2f V" % servo.guc[1])
    print("HAZIR", flush=True)
    sayac, hedef, yum, gorulen, kilit, yaz = 0, None, None, 0, False, 0
    try:
        while True:
            t = time.monotonic(); fi, burun = durus.guncelle(*imu.oku(), t)
            for s in tespit.oku():
                yer = sec(s["kutular"], hedef)
                if yer:
                    yum = [YUMUSAT * n + (1 - YUMUSAT) * o for n, o in zip(yer, yum or yer)]
                    hedef, gorulen, sayac = yer, t, sayac + 1
                else: sayac = 0
            # kilitlenince tek kacan kare kilidi bozmaz, KAYIP_SN bozar
            if hedef and t - gorulen > KAYIP_SN: hedef, yum, sayac, kilit = None, None, 0, False
            elif sayac >= USTUSTE: kilit = True
            k, e = komut(yum if kilit else None, fi, burun)
            if servo: servo.gonder(k, e)
            if bildir: bildir(fi, burun, hedef if kilit else None, k, e, servo)
            if t - yaz > 0.5:
                yaz = t
                print(f"yatis {fi:+6.1f} burun {burun:+6.1f} | " + (f"HEDEF {hedef[0]:4.0f},{hedef[1]:3.0f}" if kilit else "hedef yok    ") +
                      f" | kanatcik {k:+.2f} irtifa {e:+.2f}", flush=True)
            time.sleep(max(0, 1 / HZ - (time.monotonic() - t)))
    except KeyboardInterrupt: pass
    finally:
        if servo: servo.birak()


def sina():
    yak = lambda a, b: all(abs(i - j) < 0.02 for i, j in zip(a, b))
    assert yak(komut((640, 360), 0, 0), (0, 0)) and yak(komut((1280, 360), 0, 0), (1, 0)) and yak(komut((0, 360), 0, 0), (-1, 0))
    assert yak(komut((640, 0), 0, 0), (0, -1)) and yak(komut((640, 720), 0, 0), (0, 1))       # yalniz kamera
    assert yak(komut((640, 360), 0, 15), (0, 1)) and yak(komut((640, 360), 0, -15), (0, -1))    # hedef ortada, yalniz kart
    assert yak(komut((640, 0), 0, EN_COK_BURUN), (0, 0)) and yak(komut((640, 0), 0, 40), (0, 1))  # hedef yukarida, burun yeterince/fazla kalkti
    assert yak(komut((640, 360), 45, 0), (-1, 0))               # hedef ortada, ucak sagda yatik: sola duzelt
    assert yak(komut(None, 12.5, 0), (-.5, 0)) and yak(komut(None, 0, BURUN_TAM / 2), (0, .5)) and yak(komut(None, 0, -BURUN_TAM / 2), (0, -.5)) and yak(komut(None, 0, -90), (0, -1))
    r = math.radians(30); x, y = 640 + 64 * math.cos(r), 360 - 64 * math.sin(r)
    assert yak(komut((x, y), 30, 0), ((45 * 0.1 * KAZANC - 30) / TAM_ACI, 0))   # sagdaki hedef, yatikken yukarida gorunur
    ucak, lamba = [580, 340, 700, 380, .5], [1100, 0, 1280, 160, .8]
    assert sec([ucak, lamba], (620, 350)) == (640, 360)         # kilitliyken guclu lambaya atlamaz
    assert sec([lamba], (620, 350)) is None and sec([ucak, lamba], None) == (1190, 80) and sec([], None) is None
    # Benzetim: ucagi bilinen aciyla dondur, algilayici ne gorurdu hesapla, Durus ayni aciyi bulmali
    # kart egik ve capraz takili olsa da
    yuk = birim([.2, -.1, -1]); f = dik([.7, .6, .1], yuk); sol = carp(yuk, f)
    def don(u, e, aci):   # govde e ekseni etrafinda +aci donunce yukari yonu govdede ters doner
        r = math.radians(-aci); ic = sum(i * j for i, j in zip(e, u)); cp = carp(e, u)
        return [i*math.cos(r) + j*math.sin(r) + k*ic*(1-math.cos(r)) for i, j, k in zip(u, cp, e)]
    for ad, e, hangi, hiz in (("yatis", f, 0, 100), ("burun", sol, 1, -100)):   # sol eksende + donus burnu indirir
        u = yuk; ds = Durus(u, f); t = ds.t; enb = 0
        for n in range(1, 101):
            w = hiz if n <= 20 else 0; u = don(u, e, w / HZ); t += 1 / HZ
            s = ds.guncelle(u, [w * i for i in e], t); enb = max(enb, abs(s[hangi] - 100 * min(n, 20) / HZ), abs(s[1 - hangi]))
        assert enb < 1.5, (ad, enb)
    print("SINAMA GECTI")


if __name__ == "__main__":
    yon_bul() if "--yon" in sys.argv else sina() if "--sina" in sys.argv else ana("--kuru" in sys.argv)
