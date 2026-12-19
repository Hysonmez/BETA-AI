"""YOLOX-lite taşıt/insan tespiti — O1 üzerinde onnxruntime + TIDL.

Hızlandırıcı (C7x/MMA, TIDL): tüm evrişim gövdesi, FPN ve başlık (sigmoid dahil).
CPU (ARM): görüntü ön işleme (letterbox), ızgara kod çözme, sınıf bazlı NMS,
kesit birleştirme.
"""
import os
import time

import numpy as np

from goruntu import boyutla

try:
    import cv2  # yalnız ciz() için (canlı demo)
except ImportError:
    cv2 = None

SINIFLAR = ['tasit', 'insan']
ADIMLAR = (8, 16, 32)


def oturum_ac(onnx_yolu, artifacts=None, tidl=True, cekirdek=None):
    """cekirdek: TIDL'de modelin koşacağı C7x (1 tabanlı; AM67A'da 1 ya da 2). None = varsayılan."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if tidl and artifacts and 'TIDLExecutionProvider' in ort.get_available_providers():
        secenek = {'artifacts_folder': artifacts, 'debug_level': 0}
        if cekirdek is not None:
            secenek['core_number'] = int(cekirdek)
        s = ort.InferenceSession(onnx_yolu, providers=['TIDLExecutionProvider', 'CPUExecutionProvider'],
                                 provider_options=[secenek, {}], sess_options=so)
        return s, 'TIDL'
    return ort.InferenceSession(onnx_yolu, providers=['CPUExecutionProvider'], sess_options=so), 'CPU'


def adimlari_bul(h, w, n):
    """Çıkış satır sayısından seviyeleri çıkar: (8,16,32) ya da P2'li (4,8,16,32)."""
    for adimlar in ((8, 16, 32), (4, 8, 16, 32)):
        if sum((h // s) * (w // s) for s in adimlar) == n:
            return adimlar
    raise ValueError(f'model çıkışı ({n} satır) bilinen seviyelerle eşleşmiyor')


def izgara(h, w, adimlar=ADIMLAR):
    g, a = [], []
    for s in adimlar:
        yv, xv = np.meshgrid(np.arange(h // s), np.arange(w // s), indexing='ij')
        g.append(np.stack((xv, yv), 2).reshape(-1, 2))
        a.append(np.full((g[-1].shape[0], 1), s))
    return np.concatenate(g).astype(np.float32), np.concatenate(a).astype(np.float32)


def nms(kutular, skorlar, esik):
    x1, y1, x2, y2 = kutular.T
    alan = (x2 - x1) * (y2 - y1)
    sira = skorlar.argsort()[::-1]
    tut = []
    while sira.size:
        i = sira[0]
        tut.append(i)
        xx1 = np.maximum(x1[i], x1[sira[1:]]); yy1 = np.maximum(y1[i], y1[sira[1:]])
        xx2 = np.minimum(x2[i], x2[sira[1:]]); yy2 = np.minimum(y2[i], y2[sira[1:]])
        kes = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = kes / (alan[i] + alan[sira[1:]] - kes + 1e-9)
        sira = sira[1:][iou <= esik]
    return np.array(tut, dtype=np.int64)


def sinif_nms(kutular, skorlar, siniflar, esik):
    if len(kutular) == 0:
        return np.zeros(0, dtype=np.int64)
    kaydir = siniflar[:, None].astype(np.float32) * 1e5  # sınıflar birbirini bastırmasın
    return nms(kutular + kaydir, skorlar, esik)


def kutu_birlestir(kutular, skorlar, siniflar, esik=0.55, kaynak=2):
    """Ağırlıklı kutu birleştirme (WBF benzeri): aynı nesneye farklı geçişlerden (tam kare,
    kesitler) gelen kutular atılmak yerine skorla ağırlıklı ortalanır. Birden çok geçişin
    onayladığı kutunun skoru korunur, tek geçişte görülenin skoru hafifçe düşer."""
    if len(kutular) == 0:
        return kutular, skorlar, siniflar
    ck, cs, cc = [], [], []
    for sn in np.unique(siniflar):
        m = siniflar == sn
        k, sk = kutular[m], skorlar[m]
        o = sk.argsort()[::-1]
        k, sk = k[o], sk[o]
        merkez = np.zeros((0, 4), np.float32)
        top_k, top_s, top_n, en_s = [], [], [], []
        for b, v in zip(k, sk):
            if len(merkez):
                x1 = np.maximum(b[0], merkez[:, 0]); y1 = np.maximum(b[1], merkez[:, 1])
                x2 = np.minimum(b[2], merkez[:, 2]); y2 = np.minimum(b[3], merkez[:, 3])
                kes = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
                a1 = (b[2] - b[0]) * (b[3] - b[1]); a2 = (merkez[:, 2] - merkez[:, 0]) * (merkez[:, 3] - merkez[:, 1])
                u = kes / (a1 + a2 - kes + 1e-9)
                j = int(u.argmax())
                if u[j] > esik:
                    top_k[j] += b * v; top_s[j] += v; top_n[j] += 1
                    merkez[j] = top_k[j] / top_s[j]
                    continue
            merkez = np.vstack([merkez, b[None]])
            top_k.append(b * v); top_s.append(float(v)); top_n.append(1); en_s.append(float(v))
        n = np.array(top_n, np.float32)
        ck.append(merkez); cc.append(np.full(len(merkez), sn, siniflar.dtype))
        cs.append(0.5 * np.array(en_s) + 0.5 * np.array(top_s) / n * np.minimum(n, kaynak) / kaynak)
    return np.concatenate(ck), np.concatenate(cs).astype(np.float32), np.concatenate(cc)


class Tespitci:
    def __init__(self, onnx_yolu, artifacts=None, tidl=True, giris=(544, 960), guven=0.25, nms_esik=0.5,
                 cekirdekler=None):
        """cekirdekler: ör. (1, 2) -> her C7x için ayrı oturum; hassas kipin kesitleri ve canlı
        kipin ardışık kareleri iki hızlandırıcıya paralel dağıtılır. None = tek oturum."""
        cek = list(cekirdekler) if cekirdekler else [None]
        acilan = [oturum_ac(onnx_yolu, artifacts, tidl, cek[0])]
        for c in cek[1:]:  # ek çekirdek açılamazsa tek çekirdekle devam (değerlendirme çökmesin)
            try:
                acilan.append(oturum_ac(onnx_yolu, artifacts, tidl, c))
            except Exception as e:  # noqa: BLE001
                print(f'uyarı: C7x_{c} oturumu açılamadı, tek çekirdekle devam: {e}', flush=True)
                break
        cek = cek[:len(acilan)]
        self.oturumlar = [o for o, _ in acilan]
        self.arka = acilan[0][1] + (f' x{len(cek)} C7x' if len(cek) > 1 and acilan[0][1] == 'TIDL' else '')
        if acilan[0][1] != 'TIDL' and not os.environ.get('TESPIT_CPU_COKLU'):
            self.oturumlar = self.oturumlar[:1]  # CPU'da ikinci oturum hız kazandırmaz (test: TESPIT_CPU_COKLU=1)
        self.oturum = self.oturumlar[0]
        gi = self.oturum.get_inputs()[0]
        self.giris_adi = gi.name
        self.giris_tipi = np.uint8 if 'uint8' in gi.type else np.float32
        self.h, self.w = giris
        self.guven, self.nms_esik = guven, nms_esik
        n = self.oturum.get_outputs()[0].shape[1]
        self.adimlar = adimlari_bul(self.h, self.w, n) if isinstance(n, int) else ADIMLAR
        self.izgara, self.adim = izgara(self.h, self.w, self.adimlar)
        self.son_cikarim_ms = 0.0
        self._havuz = None
        import threading
        from concurrent.futures import ThreadPoolExecutor as _H
        self._yerel = threading.local()
        # Kesit ön işleme havuzu: bir kesit C7x'te çalışırken sıradakiler CPU'da hazırlanır.
        self._on_havuz = _H(2)
        if len(self.oturumlar) > 1:
            from concurrent.futures import ThreadPoolExecutor
            self._havuz = ThreadPoolExecutor(len(self.oturumlar))

    def _on_isle(self, bgr):
        H, W = bgr.shape[:2]
        r = min(self.h / H, self.w / W)
        if cv2 is not None and self.giris_tipi == np.uint8:
            return self._on_isle_hizli(bgr, int(W * r), int(H * r)), r
        yeni = boyutla(bgr, int(W * r), int(H * r))
        tuval = np.full((self.h, self.w, 3), 114, np.uint8)
        tuval[:yeni.shape[0], :yeni.shape[1]] = yeni
        return np.ascontiguousarray(tuval.transpose(2, 0, 1)[None], dtype=self.giris_tipi), r

    def _on_isle_hizli(self, bgr, w, h):
        """Aynı letterbox, A53 için daha az bellek dolaşımıyla (kartta 12,4 -> ~9 ms/kesit, çıktı aynı):
        yeniden boyutlandırma doğrudan iş parçacığına özel tuvale yazılır (dolgu bir kez), HWC->CHW
        çevrimi cv2.split ile (NEON) yapılır."""
        yerel = self._yerel
        if getattr(yerel, 'boyut', None) != (w, h):
            yerel.tuval = np.full((self.h, self.w, 3), 114, np.uint8)
            yerel.boyut = (w, h)
        tuval = yerel.tuval
        cv2.resize(bgr, (w, h), dst=tuval[:h, :w], interpolation=cv2.INTER_LINEAR)
        x = np.empty((1, 3, self.h, self.w), np.uint8)
        for k, d in enumerate(cv2.split(tuval)):
            x[0, k] = d
        return x

    def _coz(self, cikis, r, ox=0.0, oy=0.0, alt_guven=None):
        p = cikis.reshape(-1, 5 + len(SINIFLAR))
        esik = alt_guven if alt_guven is not None else self.guven
        # Sınıf olasılığı <= 1 olduğundan skor >= eşik için nesnellik >= eşik şart: önce buna göre
        # süzmek sonucu değiştirmez, A53'te ~10 bin çapanın hepsini çözmekten kurtarır.
        ix = np.flatnonzero(p[:, 4] >= esik)
        p = p[ix]
        sk = p[:, 4:5] * p[:, 5:]
        sinif = sk.argmax(1)
        skor = sk[np.arange(len(sk)), sinif]
        m = skor >= esik
        if not m.any():
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
        p, skor, sinif, ix = p[m], skor[m], sinif[m], ix[m]
        xy = (p[:, :2] + self.izgara[ix]) * self.adim[ix]
        wh = np.exp(np.clip(p[:, 2:4], -10, 10)) * self.adim[ix]
        k = np.concatenate([xy - wh / 2, xy + wh / 2], 1) / r
        k[:, [0, 2]] += ox
        k[:, [1, 3]] += oy
        return k, skor, sinif

    def _calistir(self, x, i=0):
        t = time.perf_counter()
        y = self.oturumlar[i].run(None, {self.giris_adi: x})[0]
        self.son_cikarim_ms = (time.perf_counter() - t) * 1000
        return y

    def tespit(self, bgr, i=0):
        """Canlı kip: tek geçiş, tam kare. i: kullanılacak C7x oturumu (ardışık kareler için)."""
        x, r = self._on_isle(bgr)
        k, s, c = self._coz(self._calistir(x, i), r)
        t = sinif_nms(k, s, c, self.nms_esik)
        return k[t], s[t], c[t]

    def _parcalar(self, H, W, kesitler, ortusme, tam=False):
        """(x0, y0, genişlik, yükseklik) listesi: her n için n x n örtüşmeli kesit (+ istenirse tam kare).
        Test setinde 2x2 kesit tek başına tam kare + 2x2 ile aynı mAP'yi verdi (0,777 / 0,776);
        tam kare atlanınca 4 geçiş iki C7x'e ikişer bölünür. 640p/720p karelerde tam kare + 2x2 (5 geçiş),
        daha küçük karelerde yalnız tam kare kullanılır."""
        buyuk = max(H, W) > 1.6 * self.w
        # 640p/720p karelerde (model genişliğine yakın) 2x2 tek başına insanı kaybediyor, tam kare de
        # küçük nesneyi: ikisi birlikte doğrulama setinin bu karelerinde mAP 0,672 (tam) -> 0,686.
        orta = not buyuk and max(H, W) >= 0.9 * self.w
        p = [(0, 0, W, H)] if (tam or orta) else []
        if buyuk or orta:
            for n in kesitler:
                cw, ch = int(W / n * (1 + ortusme)), int(H / n * (1 + ortusme))
                for j in range(n):
                    for i in range(n):
                        p.append((min(int(i * (W - cw) / max(n - 1, 1)), W - cw),
                                  min(int(j * (H - ch) / max(n - 1, 1)), H - ch), cw, ch))
        return p or [(0, 0, W, H)]

    def _kesitler_isle(self, bgr, parcalar, i):
        """Kesitleri C7x_i'de sırayla çalıştırır; ön işlemeler havuzda önden hazırlanır."""
        hazir = [self._on_havuz.submit(self._on_isle, bgr[y0:y0 + ch, x0:x0 + cw])
                 for x0, y0, cw, ch in parcalar]
        return [self._parca_isle(bgr, p, i, h.result()) for p, h in zip(parcalar, hazir)]

    def _parca_isle(self, bgr, parca, i, hazir=None):
        x0, y0, cw, ch = parca
        H, W = bgr.shape[:2]
        xp, rp = hazir if hazir is not None else self._on_isle(bgr[y0:y0 + ch, x0:x0 + cw])
        k, s, c = self._coz(self._calistir(xp, i), rp, x0, y0)
        if (cw, ch) != (W, H):
            # Kesit kenarına yapışık (kesilmiş) kutuları at; komşu kesit/tam kare yakalar.
            ic = ((k[:, 0] > x0 + 2) | (x0 == 0)) & ((k[:, 2] < x0 + cw - 2) | (x0 + cw >= W)) & \
                 ((k[:, 1] > y0 + 2) | (y0 == 0)) & ((k[:, 3] < y0 + ch - 2) | (y0 + ch >= H))
            k, s, c = k[ic], s[ic], c[ic]
        return k, s, c

    def tespit_hassas(self, bgr, kesitler=(2,), ortusme=0.15, birlestirme='nms', tam=False, cekirdek=None):
        """Hassas kip: n x n örtüşmeli kesitler (kesitler=(2,) ya da (2, 3)), tam=True ise tam kare de.
        Yüksek çözünürlüklü karelerde küçük nesneleri (uzaktaki insanlar) yakalar.
        Birden çok C7x varsa parçalar hızlandırıcılara paralel dağıtılır. cekirdek=i verilirse tüm
        kesitler o C7x'te sırayla işlenir: canlı uygulamada iki işçi ardışık kareleri ayrı
        hızlandırıcılarda işler, bir karenin CPU ön/son işlemi ötekinin çıkarımıyla örtüşür."""
        H, W = bgr.shape[:2]
        parcalar = self._parcalar(H, W, kesitler, ortusme, tam)
        if cekirdek is not None or self._havuz is None:
            tum = self._kesitler_isle(bgr, parcalar, cekirdek or 0)
        else:
            n = len(self.oturumlar)
            def is_(i):  # her iş parçacığı kendi C7x oturumuyla sırayla çalışır
                return self._kesitler_isle(bgr, parcalar[i::n], i)
            tum = sum(self._havuz.map(is_, range(n)), [])
        k = np.concatenate([a[0] for a in tum]); s = np.concatenate([a[1] for a in tum])
        c = np.concatenate([a[2] for a in tum])
        if birlestirme == 'wbf':
            return kutu_birlestir(k, s, c)
        t = sinif_nms(k, s, c, self.nms_esik)
        return k[t], s[t], c[t]


def ciz(bgr, kutular, skorlar, siniflar, kimlikler=None):
    renk = {0: (40, 160, 255), 1: (80, 220, 60)}
    for i, (k, c) in enumerate(zip(kutular.astype(int), siniflar)):
        cv2.rectangle(bgr, (k[0], k[1]), (k[2], k[3]), renk[int(c)], 2)
        if kimlikler is not None:  # canlı demo: sınıf renkten belli, yalnız iz numarası (kalabalıkta okunur kalsın)
            if kimlikler[i] is None:
                continue
            et = f'#{kimlikler[i]}'
        else:
            et = SINIFLAR[int(c)] + (f' {skorlar[i]:.2f}' if skorlar is not None else '')
        cv2.putText(bgr, et, (k[0], max(12, k[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, renk[int(c)], 1, cv2.LINE_AA)
    return bgr
