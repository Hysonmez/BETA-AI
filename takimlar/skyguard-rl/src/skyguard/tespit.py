"""SkyGuard-RL: İHA ve kuş tespiti için çıkarım çekirdeği.

Model, YOLOv8n mimarisinin tespit başlığından önce kesilmiş halidir (training/onnx_kes.py).
Kesilmiş ONNX 6 çıktı verir: her ölçek (stride 8, 16, 32) için
  - kutu: [1, 64, H, W]  (4 kenar x 16 DFL kutusu, ham logit)
  - sınıf: [1, NC, H, W] (ham logit)
Bu sayede bütün evrişim katmanları TIDL hızlandırıcısında (C7x/MMA) 8 bit çalışır;
kutu ve sınıf skorlarının tek tensörde birleşip birlikte nicemlenmesinden doğan doğruluk
kaybı olmaz. DFL çözümü, sigmoid ve NMS CPU'da NumPy/OpenCV ile yapılır.

Yalnızca numpy, opencv ve onnxruntime kullanır (kartta hazır gelir).
"""

from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

STRIDES = (8, 16, 32)
REG_MAX = 16


@dataclass
class Tespit:
    x1: float
    y1: float
    x2: float
    y2: float
    skor: float
    sinif: int
    olasiliklar: tuple = ()  # her sınıfın olasılığı (takip ve hareket analizi için)


def letterbox(img: np.ndarray, boyut: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Ultralytics ile aynı: oranı koruyarak küçült, ortala, 114 gri ile doldur."""
    h, w = img.shape[:2]
    r = min(boyut / h, boyut / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (boyut - nw) / 2, (boyut - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT,
                             value=(114, 114, 114))
    return img, r, (left, top)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def dfl_coz(kutu_listesi: list[np.ndarray], sinif_listesi: list[np.ndarray],
            boyut: int, esik: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Ölçek başına ham çıktıları (N,4) xyxy kutu ve (N,NC) olasılığa çevirir.

    kutu_listesi[i]: [1, 64, H, W], sinif_listesi[i]: [1, NC, H, W]
    esik verilirse en yüksek sınıf skoru eşiği geçen adaylar döner.
    """
    kutular, skorlar = [], []
    proj = np.arange(REG_MAX, dtype=np.float32)
    for kb, sb in zip(kutu_listesi, sinif_listesi):
        _, _, h, w = kb.shape
        stride = boyut / h
        sinif_skor = _sigmoid(sb.reshape(sb.shape[1], h * w).T.astype(np.float32))
        aday = np.arange(h * w) if esik is None else np.flatnonzero(sinif_skor.max(axis=1) >= esik)
        kb = kb.reshape(4, REG_MAX, h * w).astype(np.float32, copy=False)
        if aday.size != h * w:
            kb = np.take(kb, aday, axis=2)
            sinif_skor = sinif_skor[aday]
        kb = kb - kb.max(axis=1, keepdims=True)
        e = np.exp(kb)
        dist = (e / e.sum(axis=1, keepdims=True) * proj[None, :, None]).sum(axis=1)
        ax = (aday % w).astype(np.float32) + 0.5
        ay = (aday // w).astype(np.float32) + 0.5
        x1 = (ax - dist[0]) * stride
        y1 = (ay - dist[1]) * stride
        x2 = (ax + dist[2]) * stride
        y2 = (ay + dist[3]) * stride
        kutular.append(np.stack([x1, y1, x2, y2], axis=1))
        skorlar.append(sinif_skor)
    return np.concatenate(kutular), np.concatenate(skorlar)


def nms(kutular: np.ndarray, skorlar: np.ndarray, esik: float, iou: float,
        maks: int = 300, sinif_bagimsiz: bool = False) -> list[tuple[int, float, int]]:
    """NMS. Dönüş: (indeks, skor, sınıf) listesi.

    sinif_bagimsiz=True: aynı nesneye hem 'drone' hem 'bird' kutusu çıkmasın diye örtüşen
    kutulardan yalnız en yüksek skorlusu kalır (takip modunda kullanılır).
    """
    sinif = skorlar.argmax(axis=1)
    skor = skorlar[np.arange(len(skorlar)), sinif]
    m = skor >= esik
    if not m.any():
        return []
    idx = np.nonzero(m)[0]
    k, s, c = kutular[idx], skor[idx], sinif[idx]
    # sınıfları ayırmak için kutuları kaydır (Ultralytics'teki gibi)
    ofs = k if sinif_bagimsiz else k + (c.astype(np.float32) * 4096.0)[:, None]
    xywh = np.concatenate([ofs[:, :2], ofs[:, 2:] - ofs[:, :2]], axis=1)
    keep = cv2.dnn.NMSBoxes(xywh.tolist(), s.tolist(), float(esik), float(iou), top_k=maks)
    keep = np.array(keep).reshape(-1)[:maks]
    return [(int(idx[i]), float(s[i]), int(c[i])) for i in keep]


class Dedektor:
    """Kesilmiş YOLOv8n ONNX modelini TIDL (varsa) ya da CPU üzerinde çalıştırır."""

    def __init__(self, model_dizini: str | os.PathLike, tidl: bool = True,
                 artifacts: str | os.PathLike | None = None):
        self.model_dizini = Path(model_dizini)
        meta_yol = self.model_dizini / "model_bilgi.json"
        self.meta = json.loads(meta_yol.read_text(encoding="utf-8")) if meta_yol.exists() else {}
        self.boyut = int(self.meta.get("giris_boyutu", 640))
        self.siniflar = self._siniflari_oku()
        self.onnx_yolu = self.model_dizini / self.meta.get("onnx", "skyguard_yolov8n_kesik.onnx")
        self.artifacts = Path(artifacts) if artifacts else self.model_dizini / "artifacts"
        self.saglayici = "CPUExecutionProvider"
        self.tidl_hata: str | None = None
        self.oturum = self._oturum_ac(tidl)
        self.giris_adi = self.oturum.get_inputs()[0].name
        self._cikti_esle()

    def _siniflari_oku(self) -> list[str]:
        yol = self.model_dizini / "siniflar.txt"
        if yol.exists():
            return [s.strip() for s in yol.read_text(encoding="utf-8").splitlines() if s.strip()]
        return list(self.meta.get("siniflar", ["drone", "bird"]))

    def _tidl_yokla(self, oturum) -> None:
        """TIDL oturumunda bir boş kare çalıştırır; hata ya da sayı olmayan çıktı varsa
        istisna atar, böylece çağıran CPU'ya geçer."""
        giris = oturum.get_inputs()[0]
        x = np.zeros((1, 3, self.boyut, self.boyut), dtype=np.float32)
        for c in oturum.run(None, {giris.name: x}):
            if not np.isfinite(np.asarray(c, dtype=np.float32)).all():
                raise RuntimeError("TIDL yoklama çıktısında sayı olmayan değer var")

    def _oturum_ac(self, tidl: bool):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 3
        mevcut = ort.get_available_providers()
        if tidl and "TIDLExecutionProvider" in mevcut and self.artifacts.is_dir() \
                and any(self.artifacts.iterdir()):
            secenek = {
                "artifacts_folder": str(self.artifacts),
                "debug_level": int(os.environ.get("SKYGUARD_TIDL_DEBUG", "0")),
            }
            # Bilgisayarda (x86) TIDL emülasyonu için araç yolu gerekir; kartta gerekmez.
            if platform.machine() == "x86_64" and os.environ.get("TIDL_TOOLS_PATH"):
                secenek["tidl_tools_path"] = os.environ["TIDL_TOOLS_PATH"]
            # TIDL oturumu ORT graf eniyilemesi kapalı açılmalı: eniyileme düğümleri birleştirip
            # grafı derlemedekinden farklı hale getirince C7x'te düğüm oluşturma başarısız oluyor.
            so_tidl = ort.SessionOptions()
            so_tidl.log_severity_level = 3
            so_tidl.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            try:
                oturum = ort.InferenceSession(
                    str(self.onnx_yolu), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                    provider_options=[secenek, {}], sess_options=so_tidl)
                if "TIDLExecutionProvider" not in oturum.get_providers():
                    raise RuntimeError("oturum TIDLExecutionProvider olmadan açıldı")
                self._tidl_yokla(oturum)
                self.saglayici = "TIDLExecutionProvider"
                return oturum
            except Exception as e:  # ör. root değilken /dev/mem açılamaz ya da C7x ağı reddetti
                self.tidl_hata = str(e)
                print(f"[UYARI] TIDL oturumu açılamadı ({e}); CPU ile çalışılıyor. "
                      "TIDL için root olarak çalıştırın.", flush=True)
                return ort.InferenceSession(str(self.onnx_yolu), providers=["CPUExecutionProvider"],
                                            sess_options=so)
        if tidl:
            neden = ("TIDLExecutionProvider yok" if "TIDLExecutionProvider" not in mevcut
                     else f"derlenmiş TIDL dosyaları yok: {self.artifacts}")
            self.tidl_hata = neden
            print(f"[UYARI] TIDL kullanılamıyor ({neden}); CPU ile çalışılıyor.", flush=True)
        return ort.InferenceSession(str(self.onnx_yolu), providers=["CPUExecutionProvider"],
                                    sess_options=so)

    def _cikti_esle(self) -> None:
        """Çıktıları kanal sayısına (64 = kutu, NC = sınıf) ve ızgara boyutuna göre sırala."""
        cikti = self.oturum.get_outputs()
        self.cikti_adlari = [o.name for o in cikti]
        nc = len(self.siniflar)
        kutu, sinif = {}, {}
        for o in cikti:
            sekil = o.shape
            ch, h = sekil[1], sekil[2]
            if ch == 4 * REG_MAX and nc != 4 * REG_MAX:
                kutu[h] = o.name
            elif ch == nc:
                sinif[h] = o.name
        if len(kutu) != 3 or len(sinif) != 3:
            raise RuntimeError(
                "Beklenmeyen model çıktıları. Model training/onnx_kes.py ile kesilmiş olmalı: "
                + ", ".join(f"{o.name}{o.shape}" for o in cikti))
        olcekler = sorted(kutu.keys(), reverse=True)  # büyük ızgara = stride 8
        self._kutu_h, self._sinif_h = kutu, sinif
        self.kutu_adlari = [kutu[h] for h in olcekler]
        self.sinif_adlari = [sinif[h] for h in olcekler]

    def on_isle(self, bgr: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
        img, r, pad = letterbox(bgr, self.boyut)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = img.transpose(2, 0, 1)[None].astype(np.float32) * (1.0 / 255.0)
        return np.ascontiguousarray(x), r, pad

    def calistir(self, x: np.ndarray) -> dict[str, np.ndarray]:
        cikti = self.oturum.run(None, {self.giris_adi: x})
        # TIDL EP çıktıları kendi alt grafik sırasıyla döndürebiliyor; bu yüzden her dizi
        # adına göre değil gerçek şekline (kanal sayısı ve ızgara boyutu) göre eşlenir.
        nc = len(self.siniflar)
        sonuc = {}
        for a in cikti:
            ch, h = a.shape[1], a.shape[2]
            ad = self._kutu_h.get(h) if ch == 4 * REG_MAX and nc != 4 * REG_MAX else \
                self._sinif_h.get(h) if ch == nc else None
            if ad is None or ad in sonuc:
                raise RuntimeError(f"Beklenmeyen çıktı şekli: {a.shape}")
            sonuc[ad] = a
        return sonuc

    def son_isle(self, cikti: dict[str, np.ndarray], r: float, pad: tuple[int, int],
                 orj_boyut: tuple[int, int], esik: float, iou: float,
                 maks: int = 300, sinif_bagimsiz: bool = False) -> list[Tespit]:
        kutular, skorlar = dfl_coz([cikti[a] for a in self.kutu_adlari],
                                   [cikti[a] for a in self.sinif_adlari], self.boyut, esik=esik)
        secilen = nms(kutular, skorlar, esik, iou, maks, sinif_bagimsiz)
        h, w = orj_boyut
        sonuc = []
        for i, s, c in secilen:
            x1, y1, x2, y2 = kutular[i]
            x1 = float(np.clip((x1 - pad[0]) / r, 0, w))
            x2 = float(np.clip((x2 - pad[0]) / r, 0, w))
            y1 = float(np.clip((y1 - pad[1]) / r, 0, h))
            y2 = float(np.clip((y2 - pad[1]) / r, 0, h))
            if x2 - x1 > 1 and y2 - y1 > 1:
                sonuc.append(Tespit(x1, y1, x2, y2, s, c, tuple(float(v) for v in skorlar[i])))
        return sonuc

    def tespit_et(self, bgr: np.ndarray, esik: float = 0.35, iou: float = 0.5,
                  zamanlar: dict | None = None, sinif_bagimsiz: bool = False) -> list[Tespit]:
        t0 = time.perf_counter()
        x, r, pad = self.on_isle(bgr)
        t1 = time.perf_counter()
        cikti = self.calistir(x)
        t2 = time.perf_counter()
        sonuc = self.son_isle(cikti, r, pad, bgr.shape[:2], esik, iou, sinif_bagimsiz=sinif_bagimsiz)
        t3 = time.perf_counter()
        if zamanlar is not None:
            zamanlar["on_isleme_ms"] = (t1 - t0) * 1000
            zamanlar["model_ms"] = (t2 - t1) * 1000
            zamanlar["son_isleme_ms"] = (t3 - t2) * 1000
            zamanlar["toplam_ms"] = (t3 - t0) * 1000
        return sonuc
