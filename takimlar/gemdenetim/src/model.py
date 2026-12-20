"""GemDenetim çıkarım çekirdeği: ön işleme, ONNX Runtime (TIDL / CPU) oturumu ve son işleme.

Akış:
    RGB görüntü → ortadan kare kırpma → 256×256 → (1, 3, 256, 256) float32, 0–255 aralığında
    → TEK ONNX GRAFİĞİ (öğretmen + öğrenci PDN, fark², kanal ortalaması) → 56×56 ham harita
    → kantil normalizasyonu → skor = haritanın en büyük değeri → eşikle karar

ImageNet normalizasyonu ve /255 ölçeklemesi ilk konvolüsyonların ağırlıklarına gömülüdür
(training/onnx_disa_aktar.py). Bu yüzden kartta ön işleme yalnızca kırpma ve boyutlandırmadır.

Bu dosya hem kartta (aarch64, TI onnxruntime) hem bilgisayarda (x86, TIDL emülasyonu ya da
standart onnxruntime) aynı şekilde çalışır.
"""

from __future__ import annotations

import json
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

try:  # Görüntü çözme için Pillow tercih edilir (requirements.txt'de sabit sürüm).
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None
try:  # OpenCV varsa boyutlandırma ve video için kullanılır.
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

GIRIS_BOYUTU = 256
HARITA_BOYUTU = 56
# Dolgusuz PDN'de her harita pikseli 33×33'lük bir yamaya karşılık gelir; harita, görüntünün
# kenarlarından 4 harita pikseli (16 görüntü pikseli) içeride başlar. Görselleştirmede bu kadar
# dolgu eklenir (EfficientAD makalesi ile aynı).
HARITA_KENAR = 4

MODEL_DIZINI = Path(__file__).resolve().parent.parent / "model"


# --------------------------------------------------------------------------- ön işleme

def goruntu_oku(yol: str | Path) -> np.ndarray:
    """Dosyadan (H, W, 3) RGB uint8 dizi okur."""
    if Image is not None:
        with Image.open(yol) as goruntu:
            return np.asarray(goruntu.convert("RGB"))
    if cv2 is not None:
        bgr = bgr_oku(yol)
        if bgr is None:
            raise OSError(f"görüntü okunamadı: {yol}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    raise RuntimeError("Görüntü okumak için Pillow ya da OpenCV gerekli (requirements.txt)")


def bgr_oku(yol: str | Path) -> np.ndarray | None:
    """OpenCV ile BGR okur. cv2.imread Windows'ta Türkçe/ASCII dışı karakterli yolları açamadığı için
    dosya önce numpy ile okunup bellekte çözülür (Linux'ta da aynı sonucu verir)."""
    try:
        veri = np.fromfile(str(yol), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(veri, cv2.IMREAD_COLOR) if veri.size else None


def kare_kirp(rgb: np.ndarray) -> np.ndarray:
    """Görüntünün ortasındaki en büyük kareyi döndürür."""
    yukseklik, genislik = rgb.shape[:2]
    kenar = min(yukseklik, genislik)
    y0, x0 = (yukseklik - kenar) // 2, (genislik - kenar) // 2
    return rgb[y0:y0 + kenar, x0:x0 + kenar]


def boyutla(rgb: np.ndarray, boyut: int = GIRIS_BOYUTU) -> np.ndarray:
    """Kare görüntüyü boyut×boyut yapar (küçültmede alan ortalaması)."""
    if rgb.shape[0] == boyut and rgb.shape[1] == boyut:
        return rgb
    if cv2 is not None:
        return cv2.resize(rgb, (boyut, boyut), interpolation=cv2.INTER_AREA)
    if Image is not None:
        return np.asarray(Image.fromarray(rgb).resize((boyut, boyut), Image.BOX))
    raise RuntimeError("Boyutlandırma için Pillow ya da OpenCV gerekli")


def hazirla(rgb: np.ndarray, boyut: int = GIRIS_BOYUTU) -> np.ndarray:
    """Eğitimde, değerlendirmede ve demoda kullanılan TEK ön işleme: kare kırp + boyutla."""
    return boyutla(kare_kirp(rgb), boyut)


def tensore_cevir(rgb256: np.ndarray) -> np.ndarray:
    """(256, 256, 3) uint8 → (1, 3, 256, 256) float32, 0–255 aralığında."""
    return np.ascontiguousarray(rgb256.transpose(2, 0, 1)[None].astype(np.float32))


# --------------------------------------------------------------------------- son işleme

def haritayi_normalle(ham: np.ndarray, q_bas: float, q_son: float) -> np.ndarray:
    """EfficientAD kantil normalizasyonu: doğrulama setindeki %90 kantili 0'a, %99,5 kantili 0,1'e eşler."""
    return 0.1 * (ham - q_bas) / max(q_son - q_bas, 1e-12)


def harita_skoru(harita: np.ndarray, havuz: int = 1) -> float:
    """Anomali haritasından görüntü düzeyi skor üretir.

    havuz=1: tek piksel maksimumu (v1 varsayılanı).
    havuz>1 (ör. 3): PatchCore (Roth vd., CVPR 2022) esinli yerel k×k komşuluk ortalaması sonrası
    maksimum; 1 piksellik nicemleme/gürültü sıçramalarını bastırır, bölgesel kusurları korur.
    """
    if havuz <= 1:
        return float(harita.max())
    h, w = harita.shape
    if h < havuz or w < havuz:
        return float(harita.max())
    # Saf NumPy 2B k×k kayan ortalama (<0,05 ms)
    satir = np.zeros((h - havuz + 1, w), dtype=np.float32)
    for dy in range(havuz):
        satir += harita[dy:dy + h - havuz + 1, :]
    kutu = np.zeros((h - havuz + 1, w - havuz + 1), dtype=np.float32)
    for dx in range(havuz):
        kutu += satir[:, dx:dx + w - havuz + 1]
    return float(kutu.max() / (havuz * havuz))


def tam_boy_harita(harita: np.ndarray, boyut: int) -> np.ndarray:
    """56×56 haritayı kenar dolgusuyla 64×64 yapıp boyut×boyut'a bilineer büyütür (yalnızca görselleştirme)."""
    dolgulu = np.pad(harita.astype(np.float32), HARITA_KENAR, mode="constant", constant_values=float(harita.min()))
    if cv2 is not None:
        return cv2.resize(dolgulu, (boyut, boyut), interpolation=cv2.INTER_LINEAR)
    if Image is not None:
        return np.asarray(Image.fromarray(dolgulu, mode="F").resize((boyut, boyut), Image.BILINEAR))
    raise RuntimeError("Büyütme için Pillow ya da OpenCV gerekli")


def kusur_ozeti(harita: np.ndarray, esik: float) -> dict:
    """56×56 normalize anomali haritasından endüstriyel kusur konumu, kutusu ve alan oranı çıkarır.

    Koordinatlar [0, 1] aralığında normalize edilir ve `tam_boy_harita` ile aynı 64×64 kenar
    dolgulu uzayına hizalanır (PLC / kesim / işaretleme entegrasyonu ve demo kutusu için).
    """
    h, w = harita.shape
    tam_h, tam_w = h + 2 * HARITA_KENAR, w + 2 * HARITA_KENAR
    tepe_y, tepe_x = np.unravel_index(int(np.argmax(harita)), harita.shape)
    tepe_xy = (round((tepe_x + HARITA_KENAR + 0.5) / tam_w, 4),
               round((tepe_y + HARITA_KENAR + 0.5) / tam_h, 4))
    maske = harita > esik
    piksel = int(maske.sum())
    alan_yuzde = round(100.0 * piksel / max(harita.size, 1), 2)
    if piksel == 0:
        return {"kusur_pikseli": 0, "alan_yuzde": 0.0, "tepe_xy": tepe_xy, "kutu": None}
    ys, xs = np.where(maske)
    kutu = (
        round((int(xs.min()) + HARITA_KENAR) / tam_w, 4),
        round((int(ys.min()) + HARITA_KENAR) / tam_h, 4),
        round((int(xs.max()) + 1 + HARITA_KENAR) / tam_w, 4),
        round((int(ys.max()) + 1 + HARITA_KENAR) / tam_h, 4),
    )
    return {"kusur_pikseli": piksel, "alan_yuzde": alan_yuzde, "tepe_xy": tepe_xy, "kutu": kutu}


# --------------------------------------------------------------------------- görüntüye göreli CIE-Lab renk kolu

_SRGB_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float32)
# D65 beyaz noktası bölünmüş devrik matris (tek çarpımla normalize XYZ)
_SRGB_XYZ_D65_T = (_SRGB_XYZ * np.array([[1.0 / 0.95047], [1.0], [1.0 / 1.08883]], dtype=np.float32)).T.copy()
# 4×4 blok toplamı [0..4080] → doğrusal sRGB arama tablosu (bit-eşdeğer, sıfır np.power yükü)
_X_LUT = np.arange(4081, dtype=np.float32) * np.float32(1.0 / (16.0 * 255.0))
_SRGB16_LUT = np.where(
    _X_LUT <= np.float32(0.04045),
    _X_LUT * np.float32(1.0 / 12.92),
    np.power((_X_LUT + np.float32(0.055)) * np.float32(1.0 / 1.055), np.float32(2.4)),
).astype(np.float32)


def _kutu_ort_2d(dizi: np.ndarray, k: int) -> np.ndarray:
    """Saf NumPy integral görüntüyle O(1) k×k kutu ortalaması (H, W, C)."""
    r = k // 2
    p = np.pad(dizi, ((r, r), (r, r), (0, 0)), mode="edge")
    cs = np.pad(p, ((1, 0), (1, 0), (0, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    return (cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]) * np.float32(1.0 / float(k * k))


def renk_ozellik_56(rgb256: np.ndarray, ksize_64: int = 7) -> np.ndarray:
    """Küresel ışıktan bağımsız görüntüye göreli CIE-Lab (Lab − ort(Lab)) 56×56 özellik haritası.

    256×256 RGB'yi 4×4 blok toplamıyla 64×64'e indirger (OpenCV gerektirmez), IEC 61966-2-1
    arama tablosuyla CIE-Lab'a çevirir, görüntü ortalamasını çıkarır (küresel parlaklık/renk tonu
    kaymalarına duyarsız), k×k yerel ortalama ile dokuyu yumuşatır ve PDN-S'in 56×56 iç ızgarasıyla
    birebir hizalanan [4:60, 4:60] kesitini döndürür.
    """
    a = rgb256.astype(np.uint16)
    b = a[0::4] + a[1::4] + a[2::4] + a[3::4]
    s = b[:, 0::4] + b[:, 1::4] + b[:, 2::4] + b[:, 3::4]
    xyz = _SRGB16_LUT[s] @ _SRGB_XYZ_D65_T
    eps = np.float32(216.0 / 24389.0)
    kap = np.float32(24389.0 / 27.0)
    f = np.where(xyz > eps, np.cbrt(np.maximum(xyz, np.float32(0.0))),
                 (kap * xyz + np.float32(16.0)) * np.float32(1.0 / 116.0))
    lab = np.empty_like(f)
    lab[..., 0] = np.float32(116.0) * f[..., 1] - np.float32(16.0)
    lab[..., 1] = np.float32(500.0) * (f[..., 0] - f[..., 1])
    lab[..., 2] = np.float32(200.0) * (f[..., 1] - f[..., 2])
    goreli = lab - lab.mean(axis=(0, 1), keepdims=True)
    return _kutu_ort_2d(goreli, ksize_64)[4:60, 4:60]


def renk_sapma_haritasi(rgb256: np.ndarray, inv_cov: np.ndarray, q_bas: float, q_son: float,
                        ksize_64: int = 7) -> np.ndarray:
    """56×56 normalize CIE-Lab Mahalanobis renk/ton sapması haritası (ARM A53'te NPU ile paralel)."""
    oz = renk_ozellik_56(rgb256, ksize_64)
    m2 = np.sum((oz @ inv_cov) * oz, axis=-1, dtype=np.float32)
    return haritayi_normalle(m2, q_bas, q_son)


# --------------------------------------------------------------------------- model

class GemDenetim:
    """Anomali tespit modeli. `mod="tidl"` hızlandırıcıyı, `mod="cpu"` yalnızca ARM çekirdeklerini kullanır.

    Heterojen eş-yürütme (v3): `normalizasyon.json` içinde `renk_kolu` tanımlıysa, C7x+MMA NPU'su
    yüksek frekanslı doku ağını (PDN-S) yürütürken ARM Cortex-A53 eşzamanlı olarak küresel ışıktan
    bağımsız CIE-Lab renk sapması kolunu hesaplar (sıfır ek NPU yükü, gizli gecikme).
    """

    def __init__(self, model_dizini: str | Path = MODEL_DIZINI, mod: str = "tidl",
                 artifacts: str | Path | None = None, ayrinti: bool = True,
                 core_number: int | None = None, renk_kolu: bool = True):
        import onnxruntime as ort

        self.model_dizini = Path(model_dizini)
        ayarlar = json.loads((self.model_dizini / "normalizasyon.json").read_text(encoding="utf-8"))
        self.q_bas = float(ayarlar["q_bas"])
        self.q_son = float(ayarlar["q_son"])
        self.esik = float(ayarlar["esik"])
        self.skor_havuz = int(ayarlar.get("skor_havuz", 1))
        self.cikis_turu = ayarlar.get("cikis", "harita")  # "harita" ya da "fark"
        self.renk_ayari = ayarlar.get("renk_kolu") if renk_kolu else None
        self._renk_inv_cov = (np.asarray(self.renk_ayari["inv_cov"], dtype=np.float32)
                              if self.renk_ayari else None)
        self._renk_havuz = ThreadPoolExecutor(max_workers=1) if self.renk_ayari else None
        if self._renk_havuz is not None:
            weakref.finalize(self, self._renk_havuz.shutdown, wait=False)
        self.onnx_yolu = self.model_dizini / ayarlar.get("onnx", "gemdenetim_s.onnx")
        # TIDL, derlediği grafiğin aynısını ister: 4x4 konvolüsyonları 5x5+kırpmaya çevrilmiş eşdeğer model
        # (training/tidl_uyumlu.py). CPU modu özgün modeli kullanır; iki modelin çıktısı birebir aynıdır.
        self.onnx_tidl_yolu = self.model_dizini / ayarlar.get("onnx_tidl", "gemdenetim_s_tidl.onnx")
        if not self.onnx_tidl_yolu.is_file():
            self.onnx_tidl_yolu = self.onnx_yolu
        self.artifacts = Path(artifacts) if artifacts else self.model_dizini / ayarlar.get("artifacts", "artifacts/int8")
        self.istenen_mod = mod
        self.core_number = core_number
        self.uyari = ""

        secenekler = ort.SessionOptions()
        # TIDL'in derlemede gördüğü grafikle aynı grafiği görmesi için ORT grafik eniyilemeleri kapalı.
        secenekler.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        secenekler.log_severity_level = 3

        baslangic = time.perf_counter()
        self.oturum = None
        if mod == "tidl":
            if "TIDLExecutionProvider" not in ort.get_available_providers():
                self.uyari = "TIDLExecutionProvider yok; CPU kullanılıyor"
            elif not self.artifacts.is_dir():
                self.uyari = f"TIDL derleme çıktıları yok ({self.artifacts}); CPU kullanılıyor"
            else:
                try:
                    tidl_sec = {"artifacts_folder": str(self.artifacts), "debug_level": 0}
                    if core_number is not None:
                        tidl_sec["core_number"] = int(core_number)
                    self.oturum = ort.InferenceSession(
                        str(self.onnx_tidl_yolu),
                        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                        provider_options=[tidl_sec, {}],
                        sess_options=secenekler,
                    )
                except Exception as hata:  # noqa: BLE001 - TIDL hatası CPU'ya düşmeyi gerektirir
                    self.uyari = f"TIDL oturumu açılamadı ({hata}); CPU kullanılıyor"
        if self.oturum is None:
            self.oturum = ort.InferenceSession(str(self.onnx_yolu), providers=["CPUExecutionProvider"],
                                               sess_options=secenekler)
        self.soguk_baslangic_ms = (time.perf_counter() - baslangic) * 1000
        self.saglayici = self.oturum.get_providers()[0]
        self.tidl_kullaniliyor = self.saglayici == "TIDLExecutionProvider"
        self.giris_adi = self.oturum.get_inputs()[0].name
        # TIDL modeli 260x260 girdi bekler (sağ/alt 4 sıfır piksel; çıktıyı etkilemez, tidl_uyumlu.py)
        self.giris_boyutu = self.oturum.get_inputs()[0].shape[2:]
        if ayrinti and self.uyari:
            print(f"UYARI: {self.uyari}", flush=True)

    # -- çekirdek çağrılar -------------------------------------------------------

    def ham_harita(self, tensor: np.ndarray) -> np.ndarray:
        """Hızlandırıcıda (ya da CPU'da) grafiği çalıştırır, (56, 56) ham harita döndürür."""
        ek_h, ek_w = self.giris_boyutu[0] - tensor.shape[2], self.giris_boyutu[1] - tensor.shape[3]
        if ek_h > 0 or ek_w > 0:
            tensor = np.pad(tensor, ((0, 0), (0, 0), (0, ek_h), (0, ek_w)), mode="constant")
        cikti = self.oturum.run(None, {self.giris_adi: tensor})[0]
        if self.cikis_turu == "fark":  # fark² ve kanal ortalaması CPU'da (yedek grafik)
            cikti = np.mean(np.square(cikti, dtype=np.float32), axis=1, keepdims=True)
        return cikti.reshape(cikti.shape[-2], cikti.shape[-1]).astype(np.float32)

    def _renk_hesapla(self, rgb256: np.ndarray) -> np.ndarray:
        ra = self.renk_ayari
        return renk_sapma_haritasi(rgb256, self._renk_inv_cov, float(ra["q_bas"]),
                                   float(ra["q_son"]), int(ra.get("ksize_64", 7)))

    def skorla(self, rgb: np.ndarray) -> tuple[float, np.ndarray, dict]:
        """Ham RGB görüntüyü işler. (skor, normalize harita, aşama süreleri ms) döndürür."""
        t0 = time.perf_counter()
        rgb256 = hazirla(rgb)
        tensor = tensore_cevir(rgb256)
        t1 = time.perf_counter()
        # Heterojen eş-yürütme: C7x+MMA (GIL serbest) çalışırken ARM A53 eşzamanlı CIE-Lab kolunu hesaplar
        renk_gorev = self._renk_havuz.submit(self._renk_hesapla, rgb256) if self._renk_havuz else None
        ham = self.ham_harita(tensor)
        t2 = time.perf_counter()
        harita = haritayi_normalle(ham, self.q_bas, self.q_son)
        if renk_gorev is not None:
            renk_h = renk_gorev.result()
            w = float(self.renk_ayari.get("w", 0.5))
            harita = harita + w * np.maximum(renk_h, 0.0)
        skor = harita_skoru(harita, self.skor_havuz)
        t3 = time.perf_counter()
        sureler = {"onisleme": (t1 - t0) * 1000, "model": (t2 - t1) * 1000, "sonisleme": (t3 - t2) * 1000}
        sureler["toplam"] = sureler["onisleme"] + sureler["model"] + sureler["sonisleme"]
        return skor, harita, sureler

    def karar(self, skor: float) -> bool:
        """True: kusurlu (anomali)."""
        return skor > self.esik

    def kapat(self) -> None:
        """Arka plan renk kolu iş parçacığı havuzunu temiz kapatır."""
        if self._renk_havuz is not None:
            self._renk_havuz.shutdown(wait=False)
            self._renk_havuz = None


class CiftCekirdekGemDenetim:
    """AM67A çift C7x+MMA çekirdeğini (`core_number=1` ve `2`) eşzamanlı kullanan yüksek verimli hat."""

    def __init__(self, model_dizini: str | Path = MODEL_DIZINI, artifacts: str | Path | None = None,
                 cekirdekler: tuple[int, ...] = (1, 2), renk_kolu: bool = True):
        self.modeller = [
            GemDenetim(model_dizini, mod="tidl", artifacts=artifacts, ayrinti=False,
                       core_number=c, renk_kolu=renk_kolu)
            for c in cekirdekler
        ]
        self.esik = self.modeller[0].esik
        self.tidl_kullaniliyor = all(m.tidl_kullaniliyor for m in self.modeller)
        self.saglayici = self.modeller[0].saglayici

    def kapat(self) -> None:
        for m in self.modeller:
            m.kapat()

    def toplu_skorla(self, goruntuler: list[np.ndarray]) -> tuple[list[tuple[float, np.ndarray, dict]], float]:
        """Her C7x çekirdeğine atanmış ayrı iş parçacığıyla (sıfır kilit çekişmesi) paralel skorlar."""
        n = len(self.modeller)
        sonuclar: list[tuple[float, np.ndarray, dict] | None] = [None] * len(goruntuler)

        def cekirdek_isci(k: int) -> None:
            m = self.modeller[k]
            for i in range(k, len(goruntuler), n):
                sonuclar[i] = m.skorla(goruntuler[i])

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n) as havuz:
            gorevler = [havuz.submit(cekirdek_isci, k) for k in range(n)]
            for gv in gorevler:
                gv.result()
        return sonuclar, time.perf_counter() - t0
