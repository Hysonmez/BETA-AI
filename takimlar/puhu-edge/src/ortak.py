"""GeceGor-SAR için ortak çıkarım ve kutu işlemleri."""
import argparse
import os
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter, sleep

import cv2
import numpy as np
import onnxruntime as ort

from paketle import dogrula

ESIK = 0.001
NMS_IOU = 0.55  # Doğrulama kümesinde 0,40-0,70 arasından seçildi
ADAY_SINIRI = 1000  # Izgara başına, NMS öncesi
KOK = Path(__file__).resolve().parents[1]
SINIFLAR = ("Insan", "Arac")
ADIMLAR = (8, 16, 32)
ASAMALAR = ("on_islem", "gecegor", "cozum_nms")
GIRDI = {"image": [1, 3, 640, 640]}
CIKTILAR = {f"p{s}": [1, 7, 640 // s, 640 // s] for s in ADIMLAR}
CIKTILAR["kazanc"] = [1, 3, 160, 160]
TIDL = "TIDLExecutionProvider"
CPU = "CPUExecutionProvider"


class Komut(argparse.ArgumentParser):
    def __init__(self, aciklama):
        super().__init__(description=aciklama, add_help=False, allow_abbrev=False)
        self._optionals.title = "Seçenekler"
        self.add_argument("-h", "--help", action="help", help="Yardımı göster")
        self.add_argument("--model", type=Path, default=KOK / "model", metavar="DİZİN",
                          help="ONNX dosyalarının ve artifacts/ klasörünün konumu")
        self.add_argument("--cpu", action="store_true", help="TIDL yerine yalnız CPU kullan")

    def format_help(self):
        return super().format_help().replace("usage:", "Kullanım:")

    def error(self, message):
        self.exit(2, "Geçersiz seçenek veya değer. Yardım için --help kullanın.\n")


def goruntuler(dizin):
    yollar = sorted(p for p in dizin.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not yollar:
        raise ValueError(f"Görüntü bulunamadı: {dizin}")
    return yollar


def oku(yol):
    kare = cv2.imread(str(yol), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if kare is None:
        raise ValueError(f"Görüntü okunamadı: {yol}")
    return kare


def _boyut(kare):
    h, w = kare.shape[:2]
    s = 640 / max(w, h)
    return max(1, round(w*s)), max(1, round(h*s))


def _yerlestir(kare, hedef):
    x, y = boyut = _boyut(kare)
    cv2.resize(kare, boyut, dst=hedef[:y, :x])
    hedef[y:] = hedef[:, x:] = 114
    return boyut


def letterbox(kare, rgb=None):
    """BGR kareyi sol üste yerleştir. Dolgusuz genişlik ve yüksekliği de döndür."""
    if rgb is None:
        rgb = np.empty((640, 640, 3), np.uint8)
    x, y = boyut = _yerlestir(kare, rgb)
    cv2.cvtColor(rgb[:y, :x], cv2.COLOR_BGR2RGB, dst=rgb[:y, :x])
    return rgb, boyut


def iou(kutu, kutular):
    sol = np.maximum(kutu[:2], kutular[:, :2])
    sag = np.minimum(kutu[2:4], kutular[:, 2:4])
    ortak = np.maximum(sag - sol, 0).prod(axis=1)
    alan = (kutu[2] - kutu[0]) * (kutu[3] - kutu[1])
    diger = (kutular[:, 2:4] - kutular[:, :2]).prod(axis=1)
    return ortak / (alan + diger - ortak)


def nms(adaylar, esik=NMS_IOU, sinir=100):
    """Satır düzeni x1, y1, x2, y2, puan, sınıf. Sınır sınıf başınadır."""
    if sinir <= 0:
        return adaylar[:0]
    secilen = []
    for sinif in range(len(SINIFLAR)):
        indis = np.flatnonzero(adaylar[:, 5] == sinif)
        sira = indis[np.argsort(-adaylar[indis, 4], kind="stable")]
        # Sonraki grup önceki seçimleri değiştiremez. 100 kutu gerçekten
        # seçilene kadar devam et, eşit puanlarda giriş sırasını koru.
        onceki = []
        for bas in range(0, len(sira), 128):
            grup = sira[bas:bas+128]
            if onceki:
                grup = grup[_uyum(adaylar[onceki], adaylar[grup], esik).all(axis=0)]
            if not len(grup):
                continue
            uygun = _uyum(adaylar[grup], adaylar[grup], esik)
            kalan = np.ones(len(grup), bool)
            for i, konum in enumerate(grup):
                if kalan[i]:
                    onceki.append(konum)
                    if len(onceki) == sinir:
                        break
                    kalan &= uygun[i]
            if len(onceki) == sinir:
                break
        secilen.extend(onceki)

    return adaylar[secilen]


def _uyum(a, b, esik):
    x, y, u, v = np.ascontiguousarray(a[:, :4].T)[:, :, None]
    X, Y, U, V = np.ascontiguousarray(b[:, :4].T)
    w = np.minimum(u, U) - np.maximum(x, X)
    h = np.minimum(v, V) - np.maximum(y, Y)
    ortak = np.maximum(w, 0) * np.maximum(h, 0)
    return ortak / ((u-x)*(v-y) + (U-X)*(V-Y) - ortak) <= esik


IZGARA = {s: np.indices((640//s, 640//s), dtype=np.float32)[::-1].reshape(2, -1)
          for s in ADIMLAR}


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def adaylar(ciktilar, boyut, esik):
    """Kutuları dolgusuz görüntüye göre 0..1 aralığına dönüştür."""
    sonuc = []
    # Yuvarlama sınırında aday kaybetmemek için kesin karşılaştırma puanda.
    alt = np.log(esik / (1-esik)) - .001 if 1e-30 < esik < .999 else -np.inf
    for s, cikti in zip(ADIMLAR, ciktilar, strict=True):
        p = cikti.reshape(7, -1)
        i = np.flatnonzero(p[4] > alt)
        if not len(i):
            continue
        puan = sigmoid(p[4, i]) * sigmoid(p[5:, i])
        c, j = np.where(puan > esik)
        if not len(j):
            continue
        if len(j) > ADAY_SINIRI:
            en_iyi = np.argpartition(-puan[c, j], ADAY_SINIRI)[:ADAY_SINIRI]
            en_iyi.sort()
            c, j = c[en_iyi], j[en_iyi]
        k = i[j]
        kutu = np.empty((len(k), 6), np.float32)
        for d in (0, 1):
            merkez = (p[d, k] + IZGARA[s][d, k]) * s
            yari = np.exp(np.clip(p[d+2, k], -80, 80)) * (s / 2)
            kutu[:, d] = (merkez - yari) / boyut[d]
            kutu[:, d+2] = (merkez + yari) / boyut[d]
        np.clip(kutu[:, :4], 0, 1, out=kutu[:, :4])
        kutu[:, 4] = puan[c, j]
        kutu[:, 5] = c
        sonuc.append(kutu[(kutu[:, 2] > kutu[:, 0]) & (kutu[:, 3] > kutu[:, 1])])
    return np.concatenate(sonuc) if sonuc else np.empty((0, 6), np.float32)


def decode(ciktilar, boyut=(640, 640), esik=ESIK):
    return nms(adaylar(ciktilar, boyut, esik))


RPMSG = Path("/sys/bus/rpmsg/devices")
RPROC = Path("/sys/class/remoteproc")
UPTIME = Path("/proc/uptime")


def tidl_hazir(acilis_payi=60):
    """C7x ve R5F haberleşme kanalları kurulmadıysa dur.

    Bazı açılışlarda uzak çekirdeklerin IPC kanalları hiç kurulmaz. TIDL oturumu
    o zaman ya hata verir ya da süresiz takılır, yeniden başlatmadan da düzelmez.
    Her çalışan uzak çekirdek bir ti.ipc4.ping-pong kanalı açar.
    """
    try:
        if not (RPMSG.is_dir() and RPROC.is_dir()):
            return
        while True:
            calisan = sum((r / "state").read_text().strip() == "running"
                          for r in RPROC.iterdir())
            kanal = sum("ti.ipc4.ping-pong" in d.name for d in RPMSG.iterdir())
            if calisan and kanal >= calisan:
                return
            # Kanallar açılıştan yaklaşık 11 sn sonra kurulur.
            if float(UPTIME.read_text().split()[0]) > acilis_payi:
                break
            sleep(1)
    except OSError:
        return
    raise RuntimeError(
        f"TIDL hızlandırıcısı bu açılışta hazır değil: uzak çekirdeklerin haberleşme "
        f"kanalları kurulmadı ({kanal}/{calisan}). Bu durum kendiliğinden düzelmez. "
        f"Kartı yeniden başlatıp tekrar çalıştırın.")


def oturum(dizin, cpu, kok, cekirdek):
    ad = "gecegor"
    saglayici = CPU if cpu else TIDL
    if saglayici not in ort.get_available_providers():
        raise RuntimeError(f"{saglayici} bulunamadı. CPU denemesi için --cpu verin.")
    if not cpu:
        tidl_hazir()
    yol = dizin / f"{ad}.onnx"
    if not yol.is_file():
        raise ValueError(f"Model dosyası bulunamadı: {yol}")
    ayar = ort.SessionOptions()
    ayar.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    ayar.intra_op_num_threads = 1
    liste = [CPU]
    if not cpu:
        if not (kok / "ozet.json").is_file():
            raise RuntimeError(f"Derlenmiş TIDL dosyaları bulunamadı ({kok}). "
                               f"Önce kurulum.sh'ı çalıştırın.")
        dogrula(dizin, kok, ad)
        klasor = (kok / ad).resolve()
        liste.insert(0, (TIDL, {"artifacts_folder": str(klasor), "debug_level": "0",
                                "core_number": str(cekirdek),
                                "tidl_tools_path": os.getenv("TIDL_TOOLS_PATH", "")}))
    ot = ort.InferenceSession(str(yol), sess_options=ayar, providers=liste)
    ot.disable_fallback()
    etkin = ot.get_providers()
    print(f"{ad} oturum sağlayıcıları: {', '.join(etkin)}", flush=True)
    if not etkin or etkin[0] != saglayici:
        raise RuntimeError(f"{ad} için {saglayici} etkinleştirilemedi.")
    for bilgiler, beklenen, tur in [(ot.get_inputs(), GIRDI, "tensor(uint8)"),
                                    (ot.get_outputs(), CIKTILAR, "tensor(float)")]:
        if ({v.name: v.shape for v in bilgiler} != beklenen
                or any(v.type != tur for v in bilgiler)):
            raise ValueError(f"{ad} için beklenen {tur} arayüzü: {beklenen}")
    return ot


class Tampon:
    def __init__(self):
        self.bgr = np.empty((640, 640, 3), np.uint8)
        self.ham = np.empty(GIRDI["image"], np.uint8)
        self.kazanc = None


class Uygulama:
    def __init__(self, dizin, cpu, kok=None, *, is_parcacigi=4, cift=None):
        cv2.setNumThreads(is_parcacigi)
        kok = kok or dizin / "artifacts"
        print(f"ONNX Runtime {ort.__file__}", flush=True)
        if cift is None:
            cift = not cpu
        self.tespitler = [oturum(dizin, cpu, kok, i) for i in ((1, 2) if cift else (1,))]
        self.etiket = "CPU" if cpu else "TIDL oturumu"
        self.tampon = Tampon()

    @contextmanager
    def boru_olcumu(self):
        onceki = cv2.getNumThreads()
        cv2.setNumThreads(1)
        try:
            yield
        finally:
            cv2.setNumThreads(onceki)

    def hazirla(self, kare, tampon):
        boyut = _yerlestir(kare, tampon.bgr)
        # BGR kanallarını doğrudan RGB düzlemlerine yaz.
        cv2.split(tampon.bgr, list(tampon.ham[0, ::-1]))
        return boyut

    def tespit_et(self, tampon, denetle=False, ot=None):
        ot = ot or self.tespitler[0]
        p = ot.run(list(CIKTILAR), {"image": tampon.ham})
        if denetle:
            for (ad, sekil), veri in zip(CIKTILAR.items(), p, strict=True):
                cikti_dogrula(ad, veri, sekil)
        tampon.kazanc = p[-1]
        return p[:-1]

    def coz(self, p, boyut, esik):
        kutular = adaylar(p, boyut, esik)
        self.aday_sayisi = len(kutular)
        return nms(kutular)

    def calistir(self, kare, esik=ESIK, denetle=False):
        t = [perf_counter()]
        boyut = self.hazirla(kare, self.tampon)
        t.append(perf_counter())
        p = self.tespit_et(self.tampon, denetle)
        t.append(perf_counter())
        kutular = self.coz(p, boyut, esik)
        t.append(perf_counter())
        return kutular, self.tampon.kazanc, boyut, np.diff(t) * 1000


def cikti_dogrula(ad, veri, sekil):
    if veri.shape != tuple(sekil) or veri.dtype != np.float32 or not np.isfinite(veri).all():
        raise ValueError(f"{ad} çıktısının boyutu, türü veya değerleri geçersiz.")


def baslat(islem):
    try:
        islem()
    except OSError as hata:
        raise SystemExit(f"Sistem hatası {hata.errno} ({hata.filename or 'giriş/çıkış'})") from None
    except (ValueError, RuntimeError) as hata:
        raise SystemExit(f"Hata: {hata}") from None
