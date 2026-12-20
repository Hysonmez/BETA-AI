"""Canlı demo: kart üstü IMU akışında gerçek zamanlı P/S dalgası yakalama.

    sudo su; source /opt/t3-edgeai-env
    PYTHONPATH=src python3 -m kuzgun_sismo.canli --enjeksiyon 40,75 --sure 95

Demo videosu için hazır betik: src/araclar/demo.sh (aynı programı açıklamalarla çalıştırır).

Ekranda iki şerit vardır:
  [1] CANLI     kartın ICM-20948 akışı, hiçbir değişiklik yapılmadan modele verilir.
  [2] KOPYA     aynı canlı akışın kopyası + belirtilen anlarda eklenen kayıtlı bir deprem (STEAD test olayı).
                Bu şerit açıkça YAPAY VERİ olarak etiketlenir; gerçek P/S anları bilindiği için hata gösterilir.
Uzaktan erişim kartını sallamak mümkün olmadığından deprem anı bu yolla gösterilir (forum, konu 1090).

Her --adim saniyede son 30 s iki şerit için de modelden geçer (C7x/MMA). Olay günlüğü ve adım kayıtları
--kayit dosyasına (CSV) yazılır. Geliştirme için --kaynak kayit.npz ile kaydedilmiş bir akış oynatılabilir.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import shutil
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from . import ayarlar, karar, onislem
from .calistirici import Calistirici, altgraf_sayisi

BLOKLAR = "▁▂▃▄▅▆▇█"
KOK = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- veri kaynakları
def imu_kaynagi(aygit: str):
    from .imu.icm20948 import AkisOkuyucu, ICM20948
    try:
        imu = ICM20948(aygit)
    except FileNotFoundError:
        raise SystemExit(f"IMU aygıtı bulunamadı: {aygit}. Kayıttan oynatmak için: --kaynak test-seti/surekli/imu_b_kesintisiz.npz")
    imu.yapilandir(fifo=True)
    try:
        for zaman, blok, _ in AkisOkuyucu(imu, okuma_araligi_sn=0.05):
            yield zaman, blok
    finally:
        imu.kapat()


def dosya_kaynagi(yol: str, hiz: float = 1.0):
    """imu_kaydet.py kaydını gerçek zamanlı (ya da hiz kat hızlı) oynatır."""
    v = np.load(yol)
    zaman, ivme = v["zaman_sn"].astype(np.float64), v["ivme_mg"].astype(np.float64)
    zaman = zaman - zaman[0]
    bas = time.monotonic()
    i = 0
    while i < len(zaman):
        j = min(len(zaman), i + 5)
        bekle = zaman[j - 1] / hiz - (time.monotonic() - bas)
        if bekle > 0:
            time.sleep(bekle)
        yield zaman[i:j], ivme[i:j]
        i = j


# --------------------------------------------------------------------------- deprem ekleme
@dataclass
class Olay:
    dalga: np.ndarray          # (T, 3) birim tepeli ivme, 100 Hz
    p: int
    s: int
    ad: str


def olaylari_yukle(yol: Path) -> list[Olay]:
    if yol.is_file():
        v = np.load(yol)
        return [Olay(v["dalga"][k].astype(np.float64), int(v["p"][k]), int(v["s"][k]),
                     f"STEAD test olayı #{int(v['satir'][k])}") for k in range(len(v["p"]))]
    # Olay dosyası yoksa sentetik deprem (ekranda SENTETİK yazar)
    sys.path.insert(0, str(KOK / "training"))
    from sentez import sentetik_deprem
    rng = np.random.default_rng(3)
    return [Olay(sentetik_deprem(rng, 6000, 1000, 1700), 1000, 1700, "SENTETİK deprem")]


@dataclass
class Enjeksiyon:
    baslangic: float           # akış zamanı: olayın P'sinin eklendiği an
    olay: Olay
    pga_mg: float
    donus: np.ndarray

    @property
    def p_an(self) -> float:
        return self.baslangic

    @property
    def s_an(self) -> float:
        return self.baslangic + (self.olay.s - self.olay.p) / ayarlar.ORNEKLEME_HZ

    def degeri(self, zaman: np.ndarray) -> np.ndarray:
        t_olay = (zaman - self.baslangic) * ayarlar.ORNEKLEME_HZ + self.olay.p
        sonuc = np.zeros((len(zaman), 3))
        m = (t_olay >= 0) & (t_olay < len(self.olay.dalga) - 1)
        if m.any():
            for k in range(3):
                sonuc[m, k] = np.interp(t_olay[m], np.arange(len(self.olay.dalga)), self.olay.dalga[:, k])
        # P'den önceki kısım istasyonun kendi gürültüsüdür ve depremle birlikte ölçeklenince (ör. %3.5 x 60 mg)
        # kartta birden başlayan bir gürültü artışı gibi görünür. Kartta gerçek bir depremde P'den önce yalnız
        # kartın gürültüsü olur: P'den 0.5 s önce sıfır, 0.1 s önce tam olacak şekilde yumuşakça açılır.
        acilis = np.clip((t_olay - (self.olay.p - 0.5 * ayarlar.ORNEKLEME_HZ)) / (0.4 * ayarlar.ORNEKLEME_HZ), 0.0, 1.0)
        sonuc *= (0.5 - 0.5 * np.cos(np.pi * acilis))[:, None]
        return self.pga_mg * sonuc @ self.donus


# --------------------------------------------------------------------------- algılama durumu
@dataclass
class Serit:
    ad: str
    etiket: str
    olaylar: list = field(default_factory=list)      # [{p, s, algilama, ...}]
    son_olasilik: np.ndarray | None = None
    son_ivme: np.ndarray | None = None

    def guncelle(self, olasilik: np.ndarray, pencere_bas: float, simdi: float, esik_p: float, esik_s: float,
                 gunluk: list, gercek: Enjeksiyon | None):
        self.son_olasilik = olasilik

        def olay_ani(o):
            return o["p"] if o["p"] is not None else o["s"]

        p = karar.en_iyi_secim(olasilik, ayarlar.P_DALGASI, esik_p)
        if p is not None:
            p_an = pencere_bas + p.zaman_sn
            yeni = simdi - p_an < 10.0 and all(abs(p_an - olay_ani(o)) > 10.0 for o in self.olaylar)
            if yeni:
                olay = {"p": p_an, "s": None, "algilama": simdi, "p_olasilik": p.olasilik}
                self.olaylar.append(olay)
                mesaj = f"[{self.ad}] P dalgası algılandı, olasılık {p.olasilik:.2f}, gecikme {simdi - p_an:.1f} s"
                if gercek is not None:
                    mesaj += f", gerçek P'ye göre hata {p_an - gercek.p_an:+.2f} s"
                gunluk.append((simdi, mesaj))
        s = karar.en_iyi_secim(olasilik, ayarlar.S_DALGASI, esik_s)
        if s is None:
            return
        s_an = pencere_bas + s.zaman_sn
        acik = self.olaylar[-1] if self.olaylar and self.olaylar[-1]["s"] is None else None
        son = self.olaylar[-1] if self.olaylar else None
        if acik is not None and s_an > acik["p"] + 0.5:
            acik["s"] = s_an
            acik["s_olasilik"] = s.olasilik
            uyari = s_an - acik["algilama"]
            mesaj = (f"[{self.ad}] S dalgası algılandı, olasılık {s.olasilik:.2f}; "
                     f"P alarmı S'den {uyari:.1f} s önce verildi")
            if gercek is not None:
                mesaj += f" (gerçek S'ye göre hata {s_an - gercek.s_an:+.2f} s)"
            gunluk.append((simdi, mesaj))
        elif (son is not None and son["p"] is not None and son["s"] is not None
              and simdi - son["p"] < ayarlar.PENCERE_SN - 1.0 and s_an > son["p"] + 0.5
              and abs(s_an - son["s"]) > 1.0 and s.olasilik >= son["s_olasilik"] + ayarlar.S_DUZELTME_FARKI):
            # Model P'nin kodasındaki güçlü bir ikincil fazı da S sayabiliyor (~0.6); gerçek S gelince daha yüksek
            # olasılıkla (~0.9) görünür. Pencere bazlı değerlendirmedeki gibi en güçlü S seçilsin diye,
            # P hâlâ penceredeyken belirgin biçimde daha güçlü bir S fazı görülürse S tahmini düzeltilir.
            son["s"] = s_an
            son["s_olasilik"] = s.olasilik
            mesaj = (f"[{self.ad}] S tahmini düzeltildi: daha güçlü S fazı, olasılık {s.olasilik:.2f}; "
                     f"P alarmı S'den {s_an - son['algilama']:.1f} s önce verildi")
            if gercek is not None:
                mesaj += f" (gerçek S'ye göre hata {s_an - gercek.s_an:+.2f} s)"
            gunluk.append((simdi, mesaj))
        elif (acik is None and s.olasilik >= ayarlar.S_YALNIZ_ESIK
              and ayarlar.S_YALNIZ_BAGLAM_SN <= simdi - s_an < 10.0
              and all(abs(s_an - olay_ani(o)) > 15.0 for o in self.olaylar)):
            # P kaçırıldı ama S güçlü: geç de olsa alarm ver (erken uyarıda alarm vermemekten iyidir)
            self.olaylar.append({"p": None, "s": s_an, "algilama": simdi, "p_olasilik": 0.0,
                                 "s_olasilik": s.olasilik})
            mesaj = f"[{self.ad}] S dalgası algılandı (P kaçırıldı), olasılık {s.olasilik:.2f}, gecikme {simdi - s_an:.1f} s"
            if gercek is not None:
                mesaj += f", gerçek S'ye göre hata {s_an - gercek.s_an:+.2f} s"
            gunluk.append((simdi, mesaj))

    def durum(self, simdi: float) -> str:
        if not self.olaylar or simdi - self.olaylar[-1]["algilama"] > 20:
            return "SESSİZ"
        return "S DALGASI" if self.olaylar[-1]["s"] is not None else "P DALGASI ALGILANDI - UYARI"


# --------------------------------------------------------------------------- ekran
def kivilcim(degerler: np.ndarray, genislik: int, ust: float | None = None, log: bool = False) -> str:
    parcalar = np.array_split(np.asarray(degerler, dtype=float), genislik)
    v = np.array([p.max() if len(p) else 0.0 for p in parcalar])
    if log:
        v = np.log10(1 + v)
        ust = np.log10(1 + ust) if ust else None
    ust = ust or max(v.max(), 1e-9)
    idx = np.clip((v / ust * (len(BLOKLAR) - 1)).round().astype(int), 0, len(BLOKLAR) - 1)
    return "".join(BLOKLAR[i] for i in idx)


def ciz(seritler, gunluk, calistirici, model_ms, simdi, bas, enjeksiyonlar, pga_ust):
    # şerit satırı = 19 karakter önek + şerit + 17 karakter sonek; terminalden taşıp kaymasın
    genislik = max(40, min(90, shutil.get_terminal_size((130, 40)).columns - 37))
    saglayici = "C7x/MMA (TIDLExecutionProvider)" if calistirici.tidl_aktif else "CPU (hızlandırıcı yok)"
    satirlar = [
        "\033[H\033[J",
        f"\033[1mKUZGUN-SİSMO\033[0m  T3 Gemstone O1  |  model: {saglayici}  |  çıkarım {model_ms:.2f} ms  |  "
        f"{datetime.now():%H:%M:%S}  |  çalışma {simdi - bas:5.1f} s",
        "-" * (genislik + 36),
    ]
    for serit in seritler:
        durum = serit.durum(simdi)
        renk = "\033[41;97m" if "UYARI" in durum else ("\033[43;30m" if "S " in durum else "\033[42;30m")
        satirlar.append(f"\033[1m{serit.etiket}\033[0m   durum: {renk} {durum} \033[0m")
        if serit.son_ivme is not None:
            hp = np.abs(onislem.yuksek_geciren(serit.son_ivme)).max(axis=1)
            satirlar.append(f"  |ivme| son 30 s  {kivilcim(hp, genislik, pga_ust, log=True)}  tepe {hp.max():7.1f} mg")
        if serit.son_olasilik is not None:
            o = serit.son_olasilik
            satirlar.append(f"  P olasılığı      {kivilcim(o[1], genislik, 1.0)}  maks {o[1].max():.2f}")
            satirlar.append(f"  S olasılığı      {kivilcim(o[2], genislik, 1.0)}  maks {o[2].max():.2f}")
        satirlar.append("")
    planli = ", ".join(f"{e.baslangic - bas:.0f} s ({e.olay.ad}, {e.pga_mg:.0f} mg)" for e in enjeksiyonlar)
    satirlar.append(f"Kopyaya yapay deprem ekleme anları: {planli or 'yok'}")
    satirlar.append("Olay günlüğü:")
    for an, mesaj in gunluk[-8:]:
        satirlar.append(f"  {an - bas:6.1f} s  {mesaj}")
    sys.stdout.write("\n".join(satirlar) + "\n")
    sys.stdout.flush()


def ciz_tampon(calistirici, simdi, bas, son_ornek, ornek_sayisi, enjeksiyonlar, altgraf):
    """İlk 30 s: model penceresi dolarken canlı IMU değerlerini gösterir (ekran boş kalmasın)."""
    saglayici = "C7x/MMA (TIDLExecutionProvider)" if calistirici.tidl_aktif else "CPU (hızlandırıcı yok)"
    if calistirici.tidl_aktif:
        model_satiri = f"Model: SismoNet-Lite, TIDL ile derlenmiş; {altgraf} alt graf, tüm katmanlar C7x/MMA'da."
    else:
        model_satiri = "Model: SismoNet-Lite, CPU'da (TIDL oturumu açılamadı)."
    planli = ", ".join(f"{e.baslangic - bas:.0f}. saniyede {e.olay.ad} ({e.pga_mg:.0f} mg)" for e in enjeksiyonlar)
    gecen = simdi - bas
    dolu = int(40 * min(gecen / ayarlar.PENCERE_SN, 1.0))
    hz = ornek_sayisi / gecen if gecen > 0 else 0.0
    satirlar = [
        "\033[H\033[J",
        f"\033[1mKUZGUN-SİSMO\033[0m  T3 Gemstone O1  |  model: {saglayici}  |  {datetime.now():%H:%M:%S}  |  "
        f"çalışma {gecen:5.1f} s",
        "-" * min(126, shutil.get_terminal_size((130, 40)).columns - 1),
        "Kart üstü ICM-20948 ivmeölçerden canlı akış (değiştirilmemiş):",
        f"  son örnek  ax {son_ornek[0]:8.2f} mg   ay {son_ornek[1]:8.2f} mg   az {son_ornek[2]:8.2f} mg   |  "
        f"{ornek_sayisi} örnek, {hz:.1f} Hz",
        "",
        f"Model penceresi doluyor (30 s): [{'#' * dolu}{'.' * (40 - dolu)}] {min(gecen, ayarlar.PENCERE_SN):4.1f} s",
        "",
        model_satiri,
        "Pencere dolunca her 0.5 s'de son 30 s iki şerit için modelden geçer:",
        "  [1] canlı akışın kendisi (hiç değiştirilmez),",
        "  [2] aynı akışın kopyası; üzerine kayıtlı bir deprem eklenir (YAPAY VERİ).",
        f"Kopyaya ekleme: {planli or 'yok'}",
    ]
    sys.stdout.write("\n".join(satirlar) + "\n")
    sys.stdout.flush()


# --------------------------------------------------------------------------- ana döngü
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kaynak", default="imu", help="'imu' ya da imu_kaydet.py kaydı (.npz)")
    ap.add_argument("--aygit", default=ayarlar.IMU_SPI)
    ap.add_argument("--hiz", type=float, default=1.0, help="dosya oynatma hızı (yalnızca geliştirme)")
    ap.add_argument("--model", default=ayarlar.MODEL_YOLU)
    ap.add_argument("--artifacts", default=ayarlar.ARTIFACT_DIZINI)
    ap.add_argument("--saglayici", choices=("otomatik", "tidl", "cpu"), default="otomatik")
    ap.add_argument("--olaylar", default=str(Path(__file__).with_name("demo_olaylar.npz")))
    ap.add_argument("--enjeksiyon", default="40,75", help="kopyaya deprem eklenecek anlar (s, virgüllü)")
    ap.add_argument("--pga", default="60,150", help="eklenen depremlerin tepe ivmesi (mg, virgüllü)")
    ap.add_argument("--olay", default="", help="eklenecek olayların --olaylar içindeki sırası (virgüllü; boş: sırayla)")
    ap.add_argument("--adim", type=float, default=0.5, help="çıkarım aralığı (s)")
    ap.add_argument("--sure", type=float, default=95.0, help="toplam süre (s); 0 = sınırsız")
    # repo dışına: çalıştırma takım klasöründe izlenmeyen dosya bırakmasın (ölçüm aracı bunu commit dışı değişiklik sayar).
    # Varsayılan ad her çalıştırmada yeni: /tmp'de başka kullanıcının (sudo'suz prova) bıraktığı aynı adlı dosyaya
    # root yazamaz (fs.protected_regular).
    ap.add_argument("--kayit", help="adım günlüğü (CSV); varsayılan: /tmp/kuzgun_canli_<zaman>_<pid>.csv")
    ap.add_argument("--ekransiz", action="store_true", help="ekran yerine yalnız günlük satırları yaz")
    ap.add_argument("--ozet-json", help="kaynak kullanımı özeti (A53 CPU yükü, model ve adım süreleri) JSON dosyası")
    args = ap.parse_args(argv)
    if not args.kayit:
        args.kayit = f"/tmp/kuzgun_canli_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}.csv"

    calistirici = Calistirici(args.model, args.artifacts, saglayici=args.saglayici)
    olaylar = olaylari_yukle(Path(args.olaylar))
    rng = np.random.default_rng(5)
    anlar = [float(v) for v in args.enjeksiyon.split(",") if v.strip()]
    pgalar = [float(v) for v in args.pga.split(",") if v.strip()]
    siralar = [int(v) for v in args.olay.split(",") if v.strip()] or list(range(len(olaylar)))

    kaynak = imu_kaynagi(args.aygit) if args.kaynak == "imu" else dosya_kaynagi(args.kaynak, args.hiz)
    tampon_t: deque = deque()
    tampon_x: deque = deque()
    canli = Serit("1", "[1] CANLI IMU AKIŞI (değiştirilmemiş, gerçek ortam)")
    kopya = Serit("2", "[2] KOPYA + YAPAY DEPREM (kayıtlı STEAD olayı eklenmiş YAPAY VERİ)")
    gunluk: list = []
    enjeksiyonlar: list[Enjeksiyon] = []
    bas = None
    sonraki = None
    sonraki_tampon = 0.0
    model_ms = 0.0
    pga_ust = max(pgalar) if pgalar else 100.0
    # Kaynak kullanımı: oturum açılışı dışarıda kalsın diye akış başından ölçülür. getrusage tüm iş
    # parçacıklarının (ORT'nin TIDL ve CPU iş parçacıkları dahil) A53 CPU süresini verir.
    model_sureleri: list[float] = []
    canli_p_maks: list[float] = []
    adim_sureleri: list[float] = []
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    duvar0 = time.monotonic()

    with open(args.kayit, "w", newline="", encoding="utf-8") as f:
        yaz = csv.writer(f)
        yaz.writerow(["akis_zamani_s", "serit", "p_maks", "s_maks", "model_ms", "olay"])
        try:
            for zaman, blok in kaynak:
                if bas is None:
                    bas = float(zaman[0])
                    sonraki = bas + ayarlar.PENCERE_SN
                    for k, an in enumerate(anlar):
                        enjeksiyonlar.append(Enjeksiyon(bas + an, olaylar[siralar[k % len(siralar)] % len(olaylar)],
                                                        pgalar[k % len(pgalar)] if pgalar else 80.0,
                                                        np.linalg.qr(rng.normal(size=(3, 3)))[0]))
                tampon_t.extend(zaman.tolist())
                tampon_x.extend(blok.tolist())
                simdi = float(zaman[-1])
                while tampon_t and tampon_t[0] < simdi - ayarlar.PENCERE_SN - 2:
                    tampon_t.popleft()
                    tampon_x.popleft()
                if simdi < sonraki:
                    if not args.ekransiz and simdi - bas < ayarlar.PENCERE_SN and simdi >= sonraki_tampon:
                        ciz_tampon(calistirici, simdi, bas, blok[-1], len(tampon_t), enjeksiyonlar,
                                   altgraf_sayisi(args.artifacts))
                        sonraki_tampon = simdi + args.adim
                    continue
                # Sabit zaman ızgarası: adımlar akış başından itibaren tam 0.5 s aralıklı anlardadır ve pencere
                # o ana kadarki örneklerle kurulur (surekli.kayit_tara ile aynı). Pencere son gelen örneğe
                # hizalansaydı hizalama adımdan adıma kayardı. Model 2 adımlı evrişimler yüzünden bir örneklik
                # kaymaya duyarlı olduğundan, eşiğe yakın gürültü bölgeleri birçok hizalamayla denenir ve yanlış
                # alarm artardı (README, "Adım zamanlamasına duyarlılık"). Geride kalınırsa sonraki bloklarda
                # atlanan adımlar sırayla işlenir.
                adim_an = sonraki
                sonraki = adim_an + args.adim
                adim_bas = time.perf_counter()
                son = int(np.searchsorted(np.fromiter(tampon_t, dtype=np.float64), adim_an, side="right"))
                t = np.fromiter(tampon_t, dtype=np.float64)[:son]
                x = np.array(tampon_x, dtype=np.float64)[:son]
                pencere_bas = adim_an - ayarlar.PENCERE_SN + 1 / ayarlar.ORNEKLEME_HZ
                canli_x = onislem.yeniden_ornekle(t, x, baslangic_sn=pencere_bas, ornek_sayisi=ayarlar.PENCERE_ORNEK)
                ek = sum(e.degeri(t) for e in enjeksiyonlar) if enjeksiyonlar else 0.0
                kopya_x = onislem.yeniden_ornekle(t, x + ek, baslangic_sn=pencere_bas, ornek_sayisi=ayarlar.PENCERE_ORNEK)
                etkin = next((e for e in reversed(enjeksiyonlar) if e.baslangic <= adim_an), None)
                for serit, veri, gercek in ((canli, canli_x, None), (kopya, kopya_x, etkin)):
                    logit, model_ms = calistirici.zamanla(onislem.model_girdisi(veri))
                    model_sureleri.append(model_ms)
                    o = onislem.softmax_siniflar(logit)
                    serit.son_ivme = veri
                    onceki = len(gunluk)
                    serit.guncelle(o, pencere_bas, adim_an, ayarlar.P_ESIK, ayarlar.S_ESIK, gunluk, gercek)
                    yeni = " | ".join(m for _, m in gunluk[onceki:])
                    if serit is canli:
                        canli_p_maks.append(float(o[1].max()))
                    yaz.writerow([round(adim_an - bas, 2), serit.ad, round(float(o[1].max()), 4),
                                  round(float(o[2].max()), 4), round(model_ms, 3), yeni])
                    if args.ekransiz and yeni:
                        print(f"{adim_an - bas:6.1f} s  {yeni}", flush=True)
                adim_sureleri.append((time.perf_counter() - adim_bas) * 1000)
                if not args.ekransiz:
                    ciz((canli, kopya), gunluk, calistirici, model_ms, simdi, bas, enjeksiyonlar, pga_ust)
                if args.sure and simdi - bas >= args.sure:
                    break
        except KeyboardInterrupt:
            pass
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    duvar = time.monotonic() - duvar0
    cpu_s = (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)
    ozet = {
        "saglayici": calistirici.saglayici,
        "kaynak": "imu" if args.kaynak == "imu" else Path(args.kaynak).name,
        "ekransiz": bool(args.ekransiz),
        "sure_s": round(duvar, 1),
        "adim_sayisi": len(adim_sureleri),
        "cekirdek_sayisi": os.cpu_count(),
        # bir çekirdeğin yüzdesi; tüm A53 kümesine oranı için çekirdek sayısına bölünür
        "a53_cpu_yuzde_tek_cekirdek": round(100 * cpu_s / duvar, 1) if duvar > 0 else 0.0,
        "a53_cpu_yuzde_tum_cekirdekler": round(100 * cpu_s / duvar / (os.cpu_count() or 1), 1) if duvar > 0 else 0.0,
        "model_ms_p50": round(float(np.percentile(model_sureleri, 50)), 3) if model_sureleri else None,
        "model_ms_p95": round(float(np.percentile(model_sureleri, 95)), 3) if model_sureleri else None,
        "model_ms_maks": round(float(np.max(model_sureleri)), 3) if model_sureleri else None,
        "adim_ms_p50": round(float(np.percentile(adim_sureleri, 50)), 2) if adim_sureleri else None,
        "adim_ms_p95": round(float(np.percentile(adim_sureleri, 95)), 2) if adim_sureleri else None,
        # [1] canlı şerit (değiştirilmemiş akış): eşiğe ne kadar yaklaşıldı, kaç olay açıldı
        "canli_p_olasiligi_maks": round(max(canli_p_maks), 4) if canli_p_maks else None,
        "canli_p_olasiligi_p99": round(float(np.percentile(canli_p_maks, 99)), 4) if canli_p_maks else None,
        "canli_olay_sayisi": len(canli.olaylar),
        "p_esik": ayarlar.P_ESIK,
    }
    print(f"\nBitti. Adım kayıtları: {args.kayit}")
    if model_sureleri:
        print(f"Kaynak kullanımı ({'C7x' if calistirici.saglayici == 'tidl' else 'CPU'}): A53 CPU yükü "
              f"%{ozet['a53_cpu_yuzde_tum_cekirdekler']} ({ozet['cekirdek_sayisi']} çekirdeğin), model "
              f"p50 {ozet['model_ms_p50']} ms / p95 {ozet['model_ms_p95']} ms, adım (2 şerit) p95 {ozet['adim_ms_p95']} ms")
    if canli_p_maks:
        print(f"[1] canlı şerit: en yüksek P olasılığı {ozet['canli_p_olasiligi_maks']:.2f} (eşik {ayarlar.P_ESIK}), "
              f"açılan olay {ozet['canli_olay_sayisi']}")
    if args.ozet_json:
        Path(args.ozet_json).write_text(json.dumps(ozet, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for an, mesaj in gunluk:
        print(f"  {an - (bas or 0):6.1f} s  {mesaj}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
