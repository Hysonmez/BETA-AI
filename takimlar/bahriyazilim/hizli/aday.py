"""Aday · ana GRU'nun tek pencere CPU çağrısında Python/NumPy yükünü azaltır.

Değişmeyenler: ONNX modeli ve Candidate'in açtığı oturum, öznitelik tanımı, ölçekleme,
karışım ağırlığı, seçim, güven payı ve hata durumları. Yeniden yazılan tek şey
src.features09.features ile src.predict09.Forecast içindeki tek pencere hesabının NumPy
çağrılarıdır: her değer aynı float32 işlemlerinden aynı sırayla geçer, yalnız çağrı sayısı azalır.

Her çağrı tek bir 20 x 3 geçmiş alır ve modeli bir kez, batch=1 ile çalıştırır. Çağrılar
arasında durum, çıktı önbelleği veya paylaşılan tampon yoktur. Her çağrı kendi dizilerini
ayırır, girdiye yazmaz. Dört gecikme tek pencerenin kendi satırları üzerinde birlikte
hesaplanır. Bu istekler arası toplu işlem değildir.

Olağan dışı her durumda iş değiştirilmemiş Candidate.scores yoluna devredilir: ndarray
olmayan girdi, 20 x 3 dışı boyut, float32/float64 dışı tür, sonlu olmayan ölçek veya çıktı,
{'gru': 1.0} dışı ağırlık ve başarısız özdenetim. Hata türü ve iletisi o yoldan gelir.
"""
import math
import numpy as np
from src.predict09 import Candidate
from src.features09 import features

_F32, _F64, _ND = np.float32, np.float64, np.ndarray
_topla, _kok, _log = np.add.reduce, np.sqrt, np.log
_carp, _cikar, _bol = np.multiply, np.subtract, np.divide
_enaz, _encok = np.maximum, np.minimum
_sifir, _bos, _sonlu = np.zeros, np.empty, math.isfinite

# features() içindeki sabitlerin float32 karşılıkları: .04 tabanı, 20 blok, +-6 kırpma.
_TABAN, _BLOK, _UST, _ALT = _F32(.04), _F32(20), _F32(6), _F32(-6)
_AGIRLIK = {'gru': 1.0}
_GECIKME = (1, 2, 4, 8)
# Her gecikme için aynı pencerenin (i, i-gecikme) satır çiftleri: 19+18+16+12 = 65.
_CIFT = np.stack([np.concatenate([np.arange(k, 20) for k in _GECIKME]),
                  np.concatenate([np.arange(0, 20 - k) for k in _GECIKME])])
# Düz 20 x 10 dizide hedef konumlar: önce iç çarpım (kanal 2,4,6,8), sonra fark normu (3,5,7,9).
_IC = np.concatenate([np.arange(k, 20) * 10 + 2 + 2 * j for j, k in enumerate(_GECIKME)])
_YER = np.concatenate([_IC, _IC + 1])
for _sabit in (_CIFT, _YER):
    _sabit.flags.writeable = False


def olcek(g):
    """Blok başına kare toplamı p (20,) ve hareket ölçeği s (1,). g: 20 x 3 float32.

    features() ile aynı: p=(g*g).sum(-1), s=sqrt(.04+p.mean()). Ortalama, aynı 20 elemanlı
    add.reduce ve float32 bölmeyle alınır. s sonlu ise girdinin tamamı sonludur.
    """
    p = _topla(g * g, axis=1)
    s = _topla(p, keepdims=True)
    s /= _BLOK
    s += _TABAN
    _kok(s, out=s)
    return p, s


def kanallar(g, p, s):
    """1 x 20 x 10 öznitelik. İşlem sırası features() ile aynıdır. p yerinde değişir."""
    a = g / s
    x = _sifir(200, _F32)                       # gecikme kanallarının ilk satırları sıfır kalır
    _kok(p, out=p)
    _bol(p, s, out=x[0::10])                    # kanal 0: |g| / s
    x[1::10] = _log(s)                          # kanal 1: log s
    ab = a.take(_CIFT, axis=0)                  # (2, 65, 3)
    hi, lo = ab[0], ab[1]
    t = _bos((130, 3), _F32)
    _carp(hi, lo, out=t[:65])                   # iç çarpım terimleri
    d = t[65:]
    _cikar(hi, lo, out=d)
    _carp(d, d, out=d)                          # fark kareleri
    v = _topla(t, axis=1)                       # satır başına üç terimin toplamı
    w = v[65:]
    _kok(w, out=w)                              # fark normu
    x[_YER] = v
    _enaz(x, _ALT, out=x)                       # clip(-6, 6) = min(max(x, -6), 6)
    _encok(x, _UST, out=x)
    return x.reshape(1, 20, 10)


def ozellik(g):
    """features(g[None]) ile bit düzeyinde aynı (x, s). Test ve özdenetim için, sonlu ölçek ister."""
    g = np.asarray(g, dtype=_F32)
    if g.shape != (20, 3):
        raise ValueError('history')
    p, s = olcek(g)
    if not _sonlu(float(s[0])):
        raise ValueError('history')
    return kanallar(g, p, s), s.reshape(1, 1)


def _sonda():
    """Özdenetim pencereleri. Formülle üretilir, kayıtlı veriden türetilmez."""
    t = np.arange(20, dtype=np.float64)[:, None]
    dalga = np.concatenate([3 * np.sin(.6 * t), 2 * np.cos(.4 * t + .5), -1.5 * np.sin(.9 * t + 1)], 1)
    kesikli = (t * np.array([1., -2., 3.])) % 5 - 2
    return [np.zeros((20, 3), _F32), kesikli.astype(_F32)] + [(dalga * k).astype(_F32) for k in (1e-3, 1., 300.)]


class Aday(Candidate):
    """Candidate ile aynı arayüz ve aynı sayısal çıktı. hizli False ise her çağrı referans yoldadır."""

    def __init__(self, settings=None):
        super().__init__(settings)
        self.hizli = False
        self.neden = self._ozdenetim()          # boş dize: hızlı yol açık
        self.hizli = not self.neden

    def _ozdenetim(self):
        """Hızlı yol bu ortamda referansla bit düzeyinde aynı değilse kapalı kalır."""
        if self.cfg['weights'] != _AGIRLIK:
            return 'ağırlık ayarı farklı'
        try:
            oturum = self.forecast.nets['gru']
            giris, cikis = oturum.get_inputs(), oturum.get_outputs()
            if len(giris) != 1 or giris[0].name != 'x' or len(cikis) != 1:
                return 'model imzası farklı'
            self.hizli = True
            for h in _sonda():
                x, s = ozellik(h)
                xr, sr = features(h[None])
                if (x.dtype, x.shape, x.tobytes()) != (xr.dtype, xr.shape, xr.tobytes()) or s.tobytes() != sr.tobytes():
                    return 'öznitelik farkı'
                y, sv = self.scores(h)
                yr, svr = Candidate.scores(self, h)
                if (y.dtype, y.shape, y.tobytes(), sv) != (yr.dtype, yr.shape, yr.tobytes(), svr):
                    return 'çıktı farkı'
        except Exception as hata:
            return 'özdenetim hatası ' + type(hata).__name__
        finally:
            self.hizli = False
        return ''

    def scores(self, g):
        # 20 x 3 tek dinamik girdi, nedensel uygulama. Dönüş: (10,) float32 tahmin ve ölçek.
        if (not self.hizli or type(g) is not _ND or g.shape != (20, 3)
                or self.cfg['weights'] != _AGIRLIK):
            return super().scores(g)
        h = g
        if h.dtype != _F32:
            if h.dtype != _F64:
                return super().scores(g)
            h = h.astype(_F32)                  # Forecast içindeki np.asarray(g, 'f') ile aynı dönüşüm
        p, s = olcek(h)
        sv = float(s[0])
        if not _sonlu(sv):                      # NaN, inf veya taşma: ValueError referans yoldan gelir
            return super().scores(g)
        y = self.forecast.nets['gru'].run(None, {'x': kanallar(h, p, s)})[0][0] * s
        # Ağırlık 1.0 iken mix() tam özdeşliktir. Softplus x pozitif ölçek eksi sıfır üretmez.
        if y.shape != (10,) or not _sonlu(sum(y.tolist())):
            return super().scores(g)
        return y, sv
