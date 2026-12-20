"""test-seti/ üzerinde EfficientAD-S çıkarımı ve sonuc.json.

test-seti/ segmentasyon biçimi: goruntuler/<kategori>_<no>.jpg, maskeler/<ad>.png (0 normal, 1 kusur, 255 yok say).
Görüntü etiketi maskeden çıkar (maskede 1 varsa kusurlu). Kategori dosya adının ilk parçasıdır (pcb1_006 -> pcb1)
ve her kategori kendi modeliyle çalışır.

    python3 src/cikarim.py --model-dizini model --tur cpu_q8 --test-seti test-seti --sonuc cikti/sonuc.json

Model arama sırası (<tur>, <kat> için), ilk bulunan kullanılır:
    model/<tur>_<kat>/efficientad_s.onnx   (klasör; yanında efficientad_s.json ve tidl/ olabilir)
    model/<tur>_<kat>.onnx                 (yanında <tur>_<kat>.json olabilir)
    model/<tur>/efficientad_s.onnx, model/<tur>.onnx   (tüm kategoriler için tek model)
Klasörde tidl/ varsa TIDLExecutionProvider (C7x/MMA), yoksa CPUExecutionProvider kullanılır.

Model iki biçimde olabilir: (1) çıkışı doğrudan anomali haritası (1x1x64x64), (2) özellik çıkışlı
(öğretmen/öğrenci/otokodlayıcı) + yanında .json sabitleri; (2)'de harita CPU'da numpy ile hesaplanır.

Ana metrik: kategori başına görüntü AUROC'larının ortalaması (VisA/MVTec alışılmış raporlama biçimi).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

import metrikler

GIRIS = 256
UZANTILAR = (".jpg", ".jpeg", ".png")


def model_bul(dizin: Path, tur: str, kat: str):
    """(onnx, yan_json | None, tidl_klasoru | None) ya da None."""
    for klasor in (dizin / f"{tur}_{kat}", dizin / tur):
        onnx = klasor / "efficientad_s.onnx"
        if onnx.is_file():
            yan = klasor / "efficientad_s.json"
            tidl = klasor / "tidl"
            return onnx, (yan if yan.is_file() else None), (tidl if tidl.is_dir() else None)
    for kok in (dizin / f"{tur}_{kat}", dizin / tur):
        onnx = kok.with_suffix(".onnx")
        if onnx.is_file():
            yan = kok.with_suffix(".json")
            return onnx, (yan if yan.is_file() else None), None
    return None


class HibritOturum:
    """İki parça: C7x (TIDL) parçası ara özellikleri, ARM parçası son Conv'ları hesaplar; dışarıdan tek oturum gibi."""

    def __init__(self, c7x, arm, cekirdekler=None):
        self.c7x = c7x if isinstance(c7x, list) else [c7x]  # birden çok C7x parçası ayrı TIDL oturumlarında
        self.arm = arm
        cek = cekirdekler or [1] * len(self.c7x)
        self.gruplar = [[i for i, c in enumerate(cek) if c == k] for k in sorted(set(cek))]  # çekirdek başına sıra
        self.ara = [[o.name for o in p.get_outputs()] for p in self.c7x]

    def get_inputs(self):
        return self.c7x[0].get_inputs()

    def get_outputs(self):
        return self.arm.get_outputs()

    def run(self, cikislar, girdi):
        ara = {}
        sonuc = [None] * len(self.c7x)

        def grup_kos(grup):
            for i in grup:
                sonuc[i] = self.c7x[i].run(None, girdi)
        if len(self.gruplar) > 1:  # farklı C7x çekirdeklerindeki parçalar aynı anda koşar
            if not hasattr(self, "havuz"):
                from concurrent.futures import ThreadPoolExecutor
                self.havuz = ThreadPoolExecutor(len(self.gruplar))
            list(self.havuz.map(grup_kos, self.gruplar))
        else:
            grup_kos(self.gruplar[0])
        for adlar, r in zip(self.ara, sonuc):
            ara.update(zip(adlar, r))
        return self.arm.run(cikislar, ara)


def oturum_ac(onnx: Path, tidl: Path | None, is_parcacigi: int):
    arm = onnx.with_name(onnx.stem + "_arm.onnx")
    if arm.is_file():  # hibrit model: <ad>.onnx C7x parçası, <ad>_arm.onnx CPU parçası
        import onnxruntime as ort
        so = ort.SessionOptions()
        if is_parcacigi > 0:
            so.intra_op_num_threads = is_parcacigi
        c7x, calisma = oturum_ac_tek(onnx, tidl, is_parcacigi)
        parcalar, cekler = [c7x], [1]
        ek = onnx.with_name(onnx.stem + "_parcalar.json")  # [["ogrenci.onnx", "tidl_ogrenci"], ...]
        if ek.is_file():
            for p_onnx, p_tidl, *cek in json.loads(ek.read_text()):  # 3. alan: C7x çekirdeği (1 ya da 2)
                pt = onnx.with_name(p_tidl)
                p, c = oturum_ac_tek(onnx.with_name(p_onnx), pt if pt.is_dir() else None, is_parcacigi,
                                     cek[0] if cek else 1)
                parcalar.append(p); cekler.append(cek[0] if cek else 1)
                if pt.is_dir() and c != calisma:  # C7x için derlenmiş bir parça CPU'ya düştüyse
                    calisma = "TIDL+CPU"
        return HibritOturum(parcalar, ort.InferenceSession(str(arm), so, providers=["CPUExecutionProvider"]), cekler), calisma
    return oturum_ac_tek(onnx, tidl, is_parcacigi)


def oturum_ac_tek(onnx: Path, tidl: Path | None, is_parcacigi: int, cekirdek: int = 1):
    import onnxruntime as ort
    so = ort.SessionOptions()
    if is_parcacigi > 0:
        so.intra_op_num_threads = is_parcacigi
    if tidl is not None:
        secenek = {"artifacts_folder": str(tidl), "debug_level": 0}
        if cekirdek != 1:  # her C7x'in kendi 64 MB DDR yığını var; büyük modeller iki çekirdeğe bölünür
            secenek["core_number"] = cekirdek
        oturum = ort.InferenceSession(str(onnx), so, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                      provider_options=[secenek, {}])
        # TIDL açılamazsa onnxruntime CPU'ya düşebilir; gerçekte kullanılan sağlayıcı yazılır.
        return oturum, ("TIDL" if "TIDLExecutionProvider" in oturum.get_providers() else "CPU")
    return ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"]), "CPU"


def cpu_harita(t, s, a, yan: dict) -> np.ndarray:
    """Özellik çıkışlı modelin son işlemi: 0.5*h_st + 0.5*h_ae (64x64)."""
    k = yan["kanal"]
    if yan.get("cikis_pozneg"):  # TIDL için işaretsiz çıkışlı model: her çıkış [relu(y), relu(-y)] -> y
        t, s, a = (v[:, : v.shape[1] // 2] - v[:, v.shape[1] // 2:] for v in (t, s, a))
    if t.shape[-1] != a.shape[-1]:  # TIDL için son Conv'u pad 1 derlenmiş model: öğretmen/öğrenci 66x66 -> ortadaki 64x64
        o = (t.shape[-1] - a.shape[-1]) // 2; n = a.shape[-1]
        t = t[..., o:o + n, o:o + n]; s = s[..., o:o + n, o:o + n]
    d_st = t[0] - s[0, :k]
    d_ae = a[0] - s[0, k:]
    h_st = np.einsum("chw,chw->hw", d_st, d_st) / k * yan["st_a"] + yan["st_b"]
    h_ae = np.einsum("chw,chw->hw", d_ae, d_ae) / k * yan["ae_a"] + yan["ae_b"]
    h = 0.5 * h_st + 0.5 * h_ae
    b = int(yan.get("kenar_bant", 0))
    if b:  # Pad'siz TIDL modeli: kenar bandı yaklaşık hesaplanır, iç bölgenin kenarından çoğaltılır
        h = np.pad(h[b:-b, b:-b], b, mode="edge")
    return h


def buyut(h: np.ndarray, boyut=GIRIS) -> np.ndarray:
    """Haritayı bilinear ile boyut x boyut'a (align_corners=False, PyTorch ile aynı)."""
    n = h.shape[0]
    k = np.clip((np.arange(boyut) + 0.5) * (n / boyut) - 0.5, 0, n - 1)
    a = np.floor(k).astype(int); b = np.minimum(a + 1, n - 1); w = (k - a).astype(np.float32)
    satir = h[a] * (1 - w)[:, None] + h[b] * w[:, None]
    return satir[:, a] * (1 - w)[None] + satir[:, b] * w[None]


def girdi(yol: Path) -> np.ndarray:
    img = Image.open(yol).convert("RGB").resize((GIRIS, GIRIS), Image.BILINEAR)
    return np.asarray(img, np.float32).transpose(2, 0, 1)[None]


def kategori(ad: str) -> str:
    return ad.split("_", 1)[0]


def sira_no(ad: str) -> int:
    m = re.search(r"(\d+)$", ad)
    return int(m.group(1)) if m else 0


def main():
    baslangic = time.perf_counter()
    p = argparse.ArgumentParser()
    p.add_argument("--model-dizini", type=Path, required=True)
    p.add_argument("--tur", required=True, help="model türü, ör. cpu_q8, cpu_tam, tidl16")
    p.add_argument("--test-seti", type=Path, required=True)
    p.add_argument("--sonuc", type=Path, required=True)
    p.add_argument("--isinma", type=int, default=2, help="her modelin ilk N görüntüsü süre ölçümüne girmez")
    p.add_argument("--is-parcacigi", type=int, default=0, help="CPU iş parçacığı (0 = onnxruntime varsayılanı)")
    p.add_argument("--sure-butcesi", type=float, default=0.0,
                   help="saniye; 0 değilse her kategori bütçenin eşit payını aşınca kalan görüntüleri atlar")
    p.add_argument("--en-cok", type=int, default=0, help="kategori başına en çok bu kadar görüntü (0 = hepsi)")
    p.add_argument("--yokla", action="store_true",
                   help="yalnız ilk kategorinin ilk görüntüsü; TIDL ile ve sonlu çıktı verdiyse çıkış 0, yoksa 3")
    p.add_argument("--yedek-kodu", type=int, default=-1,
                   help="degerlendir.sh yazar: 0 asıl model, >0 yedeğe geçiş nedeni (ek_metrikler.yedek_neden_kodu)")
    p.add_argument("--yedek-nedeni", default="", help="yedeğe geçiş nedeni (sonuc.json, metin)")
    o = p.parse_args()

    tum = [q for q in sorted((o.test_seti / "goruntuler").iterdir()) if q.suffix.lower() in UZANTILAR]
    gruplar: dict[str, list[Path]] = {}
    for q in tum:
        gruplar.setdefault(kategori(q.stem), []).append(q)
    # Test setindeki sıra numarası karışık (tohumlu) olduğundan bu sıra normal/kusurlu görüntüleri harmanlar.
    for k in gruplar:
        gruplar[k].sort(key=lambda q: (sira_no(q.stem), q.stem))
        if o.en_cok:
            gruplar[k] = gruplar[k][:o.en_cok]

    eksik = [k for k in gruplar if model_bul(o.model_dizini, o.tur, k) is None]
    if eksik:
        sys.exit(f"HATA: '{o.tur}' türü için şu kategorilerin modeli yok: {', '.join(eksik)} "
                 f"(aranan: {o.model_dizini}/{o.tur}_<kategori>/efficientad_s.onnx ya da {o.tur}_<kategori>.onnx)")

    if o.yokla:  # degerlendir.sh ön yoklaması: model açılıyor mu, gerçekten TIDL mi, çıktı sonlu mu
        kat = sorted(gruplar)[0]
        onnx, yan_yol, tidl = model_bul(o.model_dizini, o.tur, kat)
        oturum, calisma = oturum_ac(onnx, tidl, o.is_parcacigi)
        c = oturum.run(None, {oturum.get_inputs()[0].name: girdi(gruplar[kat][0])})
        h = cpu_harita(*c, json.loads(yan_yol.read_text())) if yan_yol else c[0][0, 0]
        tamam = calisma == "TIDL" and bool(np.isfinite(h).all())
        print(f"yoklama [{kat}] {onnx.relative_to(o.model_dizini)}: {calisma}, "
              f"{'TAMAM' if tamam else 'BAŞARISIZ'}", flush=True)
        sys.exit(0 if tamam else 3)

    kat_sonuc, calismalar = {}, set()
    skor_h, etiket_h, sure, sure_ag = [], [], [], []
    atlanan = 0
    kalan_kat = len(gruplar)
    for kat in sorted(gruplar):
        onnx, yan_yol, tidl = model_bul(o.model_dizini, o.tur, kat)
        yan = json.loads(yan_yol.read_text()) if yan_yol else None
        oturum, calisma = oturum_ac(onnx, tidl, o.is_parcacigi)
        calismalar.add(calisma)
        giris = oturum.get_inputs()[0].name
        print(f"[{kat}] {onnx.relative_to(o.model_dizini)} ({calisma}), {len(gruplar[kat])} görüntü", flush=True)
        if o.sure_butcesi > 0:
            pay = (o.sure_butcesi - (time.perf_counter() - baslangic)) / kalan_kat
            kat_bitis = time.perf_counter() + pay
        skor, etiket, hrt, msk = [], [], [], []
        for i, yol in enumerate(gruplar[kat]):
            if o.sure_butcesi > 0 and i >= 4 and time.perf_counter() > kat_bitis:
                atlanan += len(gruplar[kat]) - i
                print(f"[{kat}] süre bütçesi doldu, {len(gruplar[kat]) - i} görüntü atlandı", flush=True)
                break
            x = girdi(yol)
            t0 = time.perf_counter()
            c = oturum.run(None, {giris: x})
            t1 = time.perf_counter()
            h = cpu_harita(*c, yan) if yan else c[0][0, 0]
            t2 = time.perf_counter()
            if i >= o.isinma:
                sure.append((t2 - t0) * 1000)  # ağ + (varsa) CPU son işlemi
                sure_ag.append((t1 - t0) * 1000)
            h = buyut(np.asarray(h, np.float32))
            m = np.asarray(Image.open(o.test_seti / "maskeler" / (yol.stem + ".png")).convert("L")
                           .resize((GIRIS, GIRIS), Image.NEAREST))
            skor.append(float(h.max())); etiket.append(int((m == 1).any())); hrt.append(h); msk.append(m)
        del oturum
        kalan_kat -= 1
        kat_sonuc[kat] = metrikler.hepsi(skor, etiket, hrt, msk)
        kat_sonuc[kat]["n"] = len(skor)
        skor_h += skor; etiket_h += etiket
        print(f"[{kat}] görüntü AUROC {kat_sonuc[kat]['goruntu_auroc']:.4f}, "
              f"piksel AUROC {kat_sonuc[kat]['piksel_auroc']:.4f}, n={len(skor)}", flush=True)

    def ort(anahtar):
        d = [v[anahtar] for v in kat_sonuc.values() if np.isfinite(v[anahtar])]
        return round(float(np.mean(d)), 4) if d else 0.0

    sure = np.array(sure) if sure else np.array([float("nan")])
    islenen = len(skor_h)
    ek = {  # yalnız sayı (olcum/calistir.py doğrulaması)
        "goruntu_AUROC_havuz": round(metrikler.goruntu_auroc(skor_h, etiket_h), 4),
        "piksel_AUROC": ort("piksel_auroc"),
        "AUPRO_0.3": ort("aupro_0.3"),
    }
    for kat, v in sorted(kat_sonuc.items()):
        ek[f"goruntu_AUROC_{kat}"] = round(v["goruntu_auroc"], 4)
        ek[f"piksel_AUROC_{kat}"] = round(v["piksel_auroc"], 4)
    ek["kusurlu_oran"] = round(float(np.mean(etiket_h)), 4) if etiket_h else 0.0
    ek["islenen_oran"] = round(islenen / max(1, islenen + atlanan), 4)
    ek["tidl"] = 1 if calismalar == {"TIDL"} else (0.5 if "TIDL" in calismalar else 0)
    if sure_ag:
        ek["ag_gecikme_ort_ms"] = round(float(np.mean(sure_ag)), 2)
    if o.yedek_kodu >= 0:  # 1 = TIDL kullanılamadı, sonuç yedek (CPU) modelden
        ek["yedege_gecildi"] = 1 if o.yedek_kodu > 0 else 0
        ek["yedek_neden_kodu"] = o.yedek_kodu
    ek["toplam_sure_sn"] = round(time.perf_counter() - baslangic, 1)
    ek = {a: (d if np.isfinite(d) else 0.0) for a, d in ek.items()}
    cikti = {
        "metrik_adi": "goruntu_AUROC (kategori ortalamasi)" if len(kat_sonuc) > 1 else "goruntu_AUROC",
        "metrik_degeri": ort("goruntu_auroc"),
        "fps": round(1000.0 / float(sure.mean()), 3) if np.isfinite(sure.mean()) else None,
        "gecikme_ort_ms": round(float(sure.mean()), 2) if np.isfinite(sure.mean()) else None,
        "gecikme_p95_ms": round(float(np.percentile(sure, 95)), 2) if np.isfinite(sure.mean()) else None,
        "ornek_sayisi": islenen,
        "ek_metrikler": ek,
        "model_turu": o.tur,
        "calisma": "+".join(sorted(calismalar)),
    }
    if o.yedek_nedeni:
        cikti["yedek_nedeni"] = o.yedek_nedeni
    cikti = {a: d for a, d in cikti.items() if d is not None}
    o.sonuc.parent.mkdir(parents=True, exist_ok=True)
    o.sonuc.write_text(json.dumps(cikti, indent=2, ensure_ascii=False))
    print(json.dumps(cikti, ensure_ascii=False))


if __name__ == "__main__":
    main()
