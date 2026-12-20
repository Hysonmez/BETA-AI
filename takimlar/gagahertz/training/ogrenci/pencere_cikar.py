#!/usr/bin/env python3
"""Eğitim/doğrulama kayıtlarından 5 sn pencereler keser; her pencere için log-mel (öğrenci girdisi) ve
Perch v2 logitleri (öğretmen, yumuşak etiket) üretir. Yalnız PC.

Pencere seçimi test setiyle aynı kuraldır (training/veri/test_seti_yap.aday_pencereler): kayıt başına en
çok --pencere adet örtüşmeyen, bant enerjisi en yüksek pencere; 5 sn'den kısa kayıt tek pencere olur ve
src/onisleme.sabit_uzunluk ile tamamlanır. Mel src/onisleme.log_mel'dir (kartta da aynı kod).

Çıktı: <veri>/ogrenci/pencereler/parca-NNNNN.npz (her parça --parca kayıt). Var olan parça atlanır:
yarıda kalırsa aynı komutla kaldığı yerden devam eder. Kayıt sırası kayıt kimliğinin özetine göre
karışıktır (deterministik), böylece her parça tüm türlerden örnek içerir.

Parça içeriği (n pencere):
  mel        float16 [n, MEL_SAYISI, KARE_SAYISI]  doğal log mel gücü
  ogretmen   float16 [n, 50]   Perch logitleri, siniflar.txt sırasıyla (kus_yok hariç); sessiz pencere NaN
  kus_disi   float16 [n]       bizim 50 tür dışındaki kuş sınıflarının en yüksek logiti
  insan_sira int16   [n]       en iyi insan sesi sınıfının 14 795 sınıf içindeki sırası
  sinif      int16   [n]       kaydın etiketi (siniflar.txt indeksi)
  kayit      str     [n]       "kaynak:kayit_no";  bolum str [n];  bas int32 [n] (örnek);  enerji_sira int8 [n]

Örnek:
  ~/.cache/gagahertz/venv-egitim/bin/python training/ogrenci/pencere_cikar.py
  ... --sinir 50   # deneme: ilk 50 kayıt
"""
import argparse
import csv
import hashlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

TAKIM = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(TAKIM / "src"), str(TAKIM / "training" / "veri"), str(TAKIM / "training" / "ogretmen")]
from onisleme import PENCERE_ORNEK, log_mel, sabit_uzunluk  # noqa: E402
from ortak import log, veri_dizini  # noqa: E402
from test_seti_yap import INSAN_SESI, KUS_EK, KUS_YOK, aday_pencereler, ses_yukle  # noqa: E402


def siniflar():
    return [s.strip() for s in (TAKIM / "test-seti" / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]


def kayitlar(bolumler):
    v = veri_dizini()
    with open(TAKIM / "training" / "veri" / "bolme.csv", encoding="utf-8") as f:
        satirlar = [r for r in csv.DictReader(f) if r["bolum"] in bolumler]
    for r in satirlar:
        r["yol"] = (v / "ses" / f"XC{r['kayit_no']}.mp3" if r["kaynak"] == "xeno-canto"
                    else v / "inat" / "wav" / f"inat{r['kayit_no']}.wav")
        r["kimlik"] = f"{r['kaynak']}:{r['kayit_no']}"
    return sorted(satirlar, key=lambda r: hashlib.sha1(r["kimlik"].encode()).hexdigest())


def pencereleri_hazirla(r, adet):
    try:
        ses = ses_yukle(r)
    except Exception as hata:  # bozuk/okunamayan dosya: kayıt atlanır ve loglanır
        log(f"  ATLANDI {r['kimlik']} ({r['yol'].name}): {type(hata).__name__}")
        return r, []
    adaylar = aday_pencereler(ses, r["tur"] != KUS_YOK, adet)
    return r, [(b, sabit_uzunluk(ses[b:b + PENCERE_ORNEK])) for b, _ in adaylar]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pencere", type=int, default=8, help="kayıt başına en çok pencere")
    p.add_argument("--parca", type=int, default=64, help="parça başına kayıt")
    p.add_argument("--bolum", default="egitim,dogrulama,test", help="bolme.csv bölümleri (virgüllü)")
    p.add_argument("--sinir", type=int, help="yalnız ilk N kayıt (deneme)")
    p.add_argument("--cikti", help="varsayılan <veri>/ogrenci/pencereler")
    p.add_argument("--model", help="Perch v2 SavedModel dizini")
    p.add_argument("--is-parcacigi", type=int, default=16)
    p.add_argument("--kod-cozucu", type=int, default=6, help="eşzamanlı ffmpeg")
    a = p.parse_args()

    cikti = Path(a.cikti) if a.cikti else veri_dizini() / "ogrenci" / "pencereler"
    cikti.mkdir(parents=True, exist_ok=True)
    hepsi = kayitlar(set(a.bolum.split(",")))[:a.sinir]
    parcalar = [hepsi[i:i + a.parca] for i in range(0, len(hepsi), a.parca)]
    kalan = [(i, pr) for i, pr in enumerate(parcalar) if not (cikti / f"parca-{i:05d}.npz").exists()]
    log(f"{len(hepsi)} kayıt, {len(parcalar)} parça; yapılacak {len(kalan)}")
    if not kalan:
        return

    from modeli_hazirla import VARSAYILAN_MODEL
    from perch import Perch
    model_dizini = Path(a.model).expanduser() if a.model else VARSAYILAN_MODEL
    model = Perch(model_dizini, a.is_parcacigi)
    ad = model.siniflar
    indeks = {s: i for i, s in enumerate(ad)}
    sinif = siniflar()
    sinif_no = {s: i for i, s in enumerate(sinif)}
    bizim = np.array([indeks[s] for s in sinif if s != KUS_YOK])
    with open(model_dizini / "assets" / "perch_v2_ebird_classes.csv", encoding="utf-8") as f:
        ebird = [r[0] for r in csv.reader(f)][1:]
    kus = {i for i, e in enumerate(ebird) if e != "no_ebird_code"} | {indeks[s] for s in KUS_EK}
    kus_disi = np.array(sorted(kus - set(bizim.tolist())))
    insan = np.array([indeks[s] for s in INSAN_SESI])

    havuz = ThreadPoolExecutor(a.kod_cozucu)
    sonraki = [havuz.submit(pencereleri_hazirla, r, a.pencere) for r in kalan[0][1]]
    for n, (no, parca) in enumerate(kalan):
        bas_zaman = time.perf_counter()
        hazir = [f.result() for f in sonraki]
        if n + 1 < len(kalan):  # sonraki parçanın kod çözümü bu parçanın çıkarımıyla örtüşsün
            sonraki = [havuz.submit(pencereleri_hazirla, r, a.pencere) for r in kalan[n + 1][1]]
        pencere = np.stack([s for _, ps in hazir for _, s in ps])
        logit = model.logitler(pencere)
        sessiz = ~np.isfinite(logit).all(axis=1)
        sira = np.argsort(np.argsort(-np.nan_to_num(logit, nan=-1e9), axis=1, kind="stable"), axis=1) + 1
        meta = [(r, b, j) for r, ps in hazir for j, (b, _) in enumerate(ps)]
        np.savez(
            cikti / f"parca-{no:05d}.tmp.npz",
            mel=np.stack([log_mel(s) for s in pencere]).astype(np.float16),
            ogretmen=logit[:, bizim].astype(np.float16),
            kus_disi=np.where(sessiz, np.nan, np.nanmax(logit[:, kus_disi], axis=1)).astype(np.float16)
            if len(logit) else np.zeros(0, np.float16),
            insan_sira=np.where(sessiz, len(ad), sira[:, insan].min(axis=1)).astype(np.int16),
            sinif=np.array([sinif_no[r["tur"]] for r, _, _ in meta], dtype=np.int16),
            kayit=np.array([r["kimlik"] for r, _, _ in meta]),
            bolum=np.array([r["bolum"] for r, _, _ in meta]),
            bas=np.array([b for _, b, _ in meta], dtype=np.int32),
            enerji_sira=np.array([j for _, _, j in meta], dtype=np.int8),
        )
        (cikti / f"parca-{no:05d}.tmp.npz").rename(cikti / f"parca-{no:05d}.npz")
        log(f"  parça {no} ({n + 1}/{len(kalan)}): {len(pencere)} pencere, {time.perf_counter() - bas_zaman:.1f} sn")
    havuz.shutdown()


if __name__ == "__main__":
    main()
