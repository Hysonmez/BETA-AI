#!/usr/bin/env python3
"""iNaturalist Türkiye kayıtlarından test seti (en çok 500 adet 5 sn klip) keser. Yalnız PC.

Kaynaklar:
  kuş türleri  inat_kayitlar.csv (seçili 50 tür, docs/veri-atiflari.csv'de kullanim=test)
  kus_yok      inat_kusdisi_kayitlar.csv (Türkiye kuş dışı: böcek, amfibi, memeli, sürüngen).
               Yetmezse Xeno-canto test bölmesindeki kus_yok kayıtları (Türkiye dışı) eklenir.
Hiçbiri eğitime girmez.

Adımlar:
  skorla  Her kayıttan en çok --aday adet ÖRTÜŞMEYEN 5 sn aday pencere: bant enerjisi en yüksek
          olanlar (kuşlarda 1–10 kHz, kus_yok'ta 0,2–14 kHz; tüm bant RMS rüzgâr/tutuş gürültüsüne
          kayar). 5 sn'den kısa kayıt tek pencere olur ve src/onisleme.sabit_uzunluk ile sonuna sıfır
          eklenerek 5 sn'ye tamamlanır. Her pencere Perch v2 (öğretmen) ile skorlanır: insan sesi
          sınıfları, kuş sınıfları ve hedef türün logiti/sırası. Önbellekli, kaldığı yerden devam eder.
  yaz     Eşikleri uygular, seçer ve test-seti/'ni yazar:
          - insan sesi: en iyi insan sesi sınıfının 14 795 sınıf içindeki sırası <= --konusma-sira → elenir;
            sırası <= --konusma-sinirda-sira → SINIRDA: konusma_kontrol.csv'de 'temiz' işaretlenmedikçe
            elenir ve dinlemek için listelenir. (Logit kullanılmaz: Human_voice logiti kuşlu pencerelerde
            de yüksektir, medyan ~2,2; ayırt eden sıradır.)
          - kus_yok: en iyi kuş logiti >= --kus-ust VEYA en iyi kuş bizim türlerimizden biri, sırası
            <= --kus-tur-sira ve logiti >= --kus-tur-logit → elenir. (Perch tanımadığı seste çoğu zaman
            egzotik bir kuşa yüksek sıra verir; yalnız sıra ile elemek kus_yok'un çoğunu atar.)
          - konusma_otomatik.csv'deki klipler (iki bağımsız konuşma algılayıcısı; konusma_tara.py) elenir.
          - Aynı ses birden çok gözleme yüklenmişse: türler farklıysa hepsi elenir (etiket çelişik), aynıysa
            yalnız biri kalır.
          - Hedef tür skoru seçimde KULLANILMAZ (öğretmenin "kolay" bulduğu kliplere kaymasın); yalnız
            kayıt altına alınır.
          - Kayıt başına en çok 2 klip, sınıf başına en çok --sinif-en-cok klip. Gözlemciler arasında
            sırayla: önce her gözlemcinin bir kaydının ilk klibi, sonra diğer kayıtlar, en son ikinci klipler.
Deterministik (rastgelelik yok; sıralama kayıt numarasının özetine göre).

Örnek (eğitim ortamıyla, TensorFlow gerekir):
  ~/.cache/gagahertz/venv-egitim/bin/python training/veri/test_seti_yap.py skorla
  ~/.cache/gagahertz/venv-egitim/bin/python training/veri/test_seti_yap.py yaz
"""
import argparse
import collections
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

from ortak import ATIF, BURADA, TAKIM, kisi_anahtari, log, veri_dizini

sys.path.insert(0, str(TAKIM / "src"))
from onisleme import ORNEKLEME_HIZI, PENCERE_ORNEK, sabit_uzunluk, wav_oku  # noqa: E402

KUS_YOK = "kus_yok"
TEST_DIZINI = TAKIM / "test-seti"
KONUSMA_KONTROL = BURADA / "konusma_kontrol.csv"
SINIRDA_LISTE = BURADA / "konusma_sinirda.csv"
KONUSMA_OTOMATIK = BURADA / "konusma_otomatik.csv"     # konusma_tara.py'nin elediği klipler (dinlenmedi)

# Perch v2 etiketlerinden (FSD50K kökenli) insan sesi sınıfları.
INSAN_SESI = ["Speech", "Speech_synthesizer", "Male_speech_and_man_speaking", "Female_speech_and_woman_speaking",
              "Child_speech_and_kid_speaking", "Conversation", "Human_voice", "Whispering", "Shout", "Yell",
              "Laughter", "Giggle", "Chuckle_and_chortle", "Chatter", "Screaming", "Crying_and_sobbing",
              "Singing", "Male_singing", "Female_singing", "Crowd"]
# Kuş: eBird kodu olan tüm türler + FSD50K'nin kuş sınıfları.
KUS_EK = ["Chirp_and_tweet", "Crow", "Gull_and_seagull", "Fowl", "Chicken_and_rooster"]

HOP = 320          # 10 ms
NFFT = 1024
ADIM = 25          # aday başlangıç adımı: 250 ms
PENCERE_KARE = PENCERE_ORNEK // HOP


def ozet(s):
    return hashlib.sha1(str(s).encode()).hexdigest()


def kayitlari_yukle():
    """[{kaynak, kayit_no, sinif, gozlemci, lisans, url, yol}] — kuş testi, kus_yok TR, kus_yok XC (yedek)."""
    v = veri_dizini()
    with open(ATIF, encoding="utf-8") as f:
        atif = list(csv.DictReader(f))
    with open(BURADA / "inat_kusdisi_kayitlar.csv", encoding="utf-8") as f:
        kusdisi = {r["kayit_no"]: r for r in csv.DictReader(f)}
    with open(BURADA / "inat_kayitlar.csv", encoding="utf-8") as f:
        tarih = {r["kayit_no"]: r["tarih"] for r in csv.DictReader(f)}
    tarih.update({n: r["tarih"] for n, r in kusdisi.items()})
    # kus_yok gözlemcisi eğitimde (iNat komşu ya da Xeno-canto) kaydı olan biriyse alınmaz (kaydeden ayrıklığı).
    with open(BURADA / "inat_egitim_kayitlar.csv", encoding="utf-8") as f:
        egitim_kisi = {kisi_anahtari(r["gozlemci"]) for r in csv.DictReader(f)}
    egitim_kisi |= {kisi_anahtari(r["kaydeden"]) for r in atif if r["kullanim"] in ("egitim", "dogrulama")}
    # Aynı ses dosyası birden çok gözleme (farklı türlere) bağlı olabilir: tek etiket verilemez, alınmaz.
    tur_kumesi = collections.defaultdict(set)
    for r in atif:
        if r["kaynak"] == "inaturalist" and r["kullanim"] == "test":
            tur_kumesi[r["kayit_no"]].add(r["tur"])
    kayitlar, atlanan, gorulen = [], collections.Counter(), set()
    for r in atif:
        if r["kaynak"] == "inaturalist" and r["kullanim"] == "test":
            if len(tur_kumesi[r["kayit_no"]]) > 1:
                atlanan["aynı ses birden çok türe bağlı"] += 1
                continue
            if r["kayit_no"] in gorulen:
                continue
            gorulen.add(r["kayit_no"])
            if r["tur"] == KUS_YOK and kisi_anahtari(r["kaydeden"]) in egitim_kisi:
                atlanan["kus_yok: gözlemci eğitimde"] += 1
                continue
            k = {"kaynak": "inaturalist", "kayit_no": r["kayit_no"], "sinif": r["tur"], "gozlemci": r["kaydeden"],
                 "lisans": r["lisans"], "url": r["url"], "yol": v / "inat" / "wav" / f"inat{r['kayit_no']}.wav",
                 "takson": kusdisi[r["kayit_no"]]["tur"] if r["tur"] == KUS_YOK else r["tur"], "yedek": False,
                 "tarih": tarih.get(r["kayit_no"], "")}
            kayitlar.append(k)
        elif r["kaynak"] == "xeno-canto" and r["kullanim"] == "test" and r["tur"] == KUS_YOK:
            kayitlar.append({"kaynak": "xeno-canto", "kayit_no": r["kayit_no"], "sinif": KUS_YOK,
                             "gozlemci": r["kaydeden"], "lisans": r["lisans"], "url": r["url"],
                             "yol": v / "ses" / f"XC{r['kayit_no']}.mp3", "takson": "", "yedek": True, "tarih": ""})
    if atlanan:
        log(f"Atlanan: {dict(atlanan)}")
    return kayitlar


def ses_yukle(k):
    if k["yol"].suffix == ".wav":
        return wav_oku(k["yol"])
    # Xeno-canto MP3 (yalnız PC): ffmpeg ile 32 kHz mono 16-bit.
    ham = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(k["yol"]), "-ac", "1",
                          "-ar", str(ORNEKLEME_HIZI), "-f", "s16le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(ham, dtype="<i2").astype(np.float32) / 32768.0


def bant_enerjisi(ses, alt_hz, ust_hz):
    """Kare başına (10 ms) alt–üst Hz bandındaki güç."""
    if len(ses) < NFFT:
        ses = np.pad(ses, (0, NFFT - len(ses)))
    n = 1 + (len(ses) - NFFT) // HOP
    kareler = np.lib.stride_tricks.as_strided(ses, (n, NFFT), (ses.strides[0] * HOP, ses.strides[0]))
    spek = np.abs(np.fft.rfft(kareler * np.hanning(NFFT).astype(np.float32), axis=1)) ** 2
    f = np.fft.rfftfreq(NFFT, 1 / ORNEKLEME_HIZI)
    return spek[:, (f >= alt_hz) & (f < ust_hz)].sum(axis=1)


def aday_pencereler(ses, kus, adet):
    """Örtüşmeyen, bant enerjisi en yüksek en çok `adet` pencerenin başlangıcı (örnek) ve enerjisi."""
    if len(ses) <= PENCERE_ORNEK:
        return [(0, 0.0)]
    e = bant_enerjisi(ses, *((1000, 10000) if kus else (200, 14000)))
    son = (len(ses) - PENCERE_ORNEK) // HOP  # son geçerli başlangıç karesi
    toplam = np.concatenate([[0.0], np.cumsum(e)])
    baslar = np.unique(np.r_[np.arange(0, son + 1, ADIM), son])
    baslar = baslar[baslar + PENCERE_KARE <= len(e)] if len(e) >= PENCERE_KARE else np.array([0])
    puan = toplam[np.minimum(baslar + PENCERE_KARE, len(e))] - toplam[baslar]
    secilen = []
    for i in np.argsort(-puan, kind="stable"):
        b = int(baslar[i])
        if all(abs(b - s) >= PENCERE_KARE for s, _ in secilen):
            secilen.append((b, float(puan[i])))
        if len(secilen) == adet:
            break
    return [(b * HOP, p) for b, p in secilen]


def klip_kimligi(k, bas):
    on = "inat" if k["kaynak"] == "inaturalist" else "xc"
    return f"{on}{k['kayit_no']}-{round(bas / ORNEKLEME_HIZI * 10):04d}"


def komut_skorla(a):
    sys.path.insert(0, str(TAKIM / "training" / "ogretmen"))
    from modeli_hazirla import VARSAYILAN_MODEL
    from perch import Perch

    onbellek = veri_dizini() / "test_seti" / "skorlar.jsonl"
    onbellek.parent.mkdir(parents=True, exist_ok=True)
    bitti = set()
    if onbellek.exists():
        bitti = {json.loads(s)["kayit"] for s in onbellek.read_text().splitlines() if s.strip()}
    kayitlar = [k for k in kayitlari_yukle() if f"{k['kaynak']}:{k['kayit_no']}" not in bitti]
    log(f"Skorlanacak kayıt: {len(kayitlar)} (önbellekte {len(bitti)})")
    if not kayitlar:
        return
    model = Perch(Path(a.model) if a.model else VARSAYILAN_MODEL, a.is_parcacigi)
    ad = model.siniflar
    with open(Path(a.model or VARSAYILAN_MODEL).expanduser() / "assets" / "perch_v2_ebird_classes.csv",
              encoding="utf-8") as f:
        ebird = [r[0] for r in csv.reader(f)][1:]
    insan = np.array([ad.index(s) for s in INSAN_SESI])
    kus = np.array([i for i, e in enumerate(ebird) if e != "no_ebird_code"] + [ad.index(s) for s in KUS_EK])
    indeks = {s: i for i, s in enumerate(ad)}

    def grup(l, idx):
        sira = np.empty(len(l), dtype=np.int64)
        sira[np.argsort(-l, kind="stable")] = np.arange(1, len(l) + 1)
        j = idx[np.argmax(l[idx])]
        return ad[j], float(l[j]), int(sira[j]), sira

    tampon = []
    with open(onbellek, "a", encoding="utf-8") as cikti:
        for n, k in enumerate(kayitlar, 1):
            ses = ses_yukle(k)
            adaylar = aday_pencereler(ses, k["sinif"] != KUS_YOK, a.aday)
            tampon.append((k, len(ses), adaylar, [sabit_uzunluk(ses[b:b + PENCERE_ORNEK]) for b, _ in adaylar]))
            if sum(len(t[2]) for t in tampon) < 32 and n < len(kayitlar):
                continue
            logit = model.logitler(np.stack([p for t in tampon for p in t[3]]))
            i = 0
            for k2, uzunluk, ad2, _ in tampon:
                pencereler = []
                for sira_e, (bas, enerji) in enumerate(ad2):
                    l = logit[i]
                    i += 1
                    if not np.isfinite(l).all():
                        pencereler.append({"bas": bas, "enerji_sira": sira_e, "sessiz": True})
                        continue
                    ins = grup(l, insan)
                    ku = grup(l, kus)
                    sira = ku[3]
                    hedef = indeks.get(k2["takson"]) if k2["sinif"] != KUS_YOK else None
                    pencereler.append({
                        "bas": bas, "enerji_sira": sira_e, "enerji": enerji,
                        "ilk3": [[ad[j], round(float(l[j]), 2)] for j in np.argsort(-l)[:3]],
                        "insan": [ins[0], round(ins[1], 2), ins[2]], "kus": [ku[0], round(ku[1], 2), ku[2]],
                        "hedef": [round(float(l[hedef]), 2), int(sira[hedef])] if hedef is not None else None})
                cikti.write(json.dumps({"kayit": f"{k2['kaynak']}:{k2['kayit_no']}", "ornek": uzunluk,
                                        "pencereler": pencereler}, ensure_ascii=False) + "\n")
            cikti.flush()
            tampon = []
            log(f"  {n}/{len(kayitlar)}")


def wav_yaz(yol, ses):
    x = np.clip(np.round(ses * 32768.0), -32768, 32767).astype("<i2")
    with wave.open(str(yol), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(ORNEKLEME_HIZI)
        w.writeframes(x.tobytes())


KARARLAR = ("temiz", "konusma")


def kontrolu_oku(yol):
    """konusma_kontrol.csv → {klip: karar}. Boş karar = dinlenmedi. Bilinmeyen karar hata verir
    (yazım hatası sessizce yok sayılmasın)."""
    if not yol.exists():
        return {}
    kontrol, hatali = {}, []
    with open(yol, encoding="utf-8") as f:
        for n, r in enumerate(csv.DictReader(f), 2):
            karar = (r.get("karar") or "").strip().lower()
            if not karar:
                continue
            if karar not in KARARLAR:
                hatali.append(f"satır {n} {r['klip']}: '{r['karar']}'")
            elif r["klip"] in kontrol and kontrol[r["klip"]] != karar:
                hatali.append(f"satır {n} {r['klip']}: çelişen karar")
            kontrol[r["klip"].strip()] = karar
    if hatali:
        sys.exit(f"{yol.name}: karar yalnız {'/'.join(KARARLAR)} ya da boş olabilir: " + "; ".join(hatali))
    return kontrol


def kontrolu_tamamla(yol, klipler):
    """Dinlenecek her klip için kontrol dosyasında satır olsun (karar boş); var olan satırlar korunur."""
    satirlar = []
    if yol.exists():
        with open(yol, encoding="utf-8") as f:
            satirlar = list(csv.DictReader(f))
    var = {r["klip"] for r in satirlar}
    satirlar += [{"klip": k, "karar": "", "not": ""} for k in klipler if k not in var]
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["klip", "karar", "not"], extrasaction="ignore")
        w.writeheader()
        w.writerows(satirlar)


def komut_yaz(a):
    onbellek = veri_dizini() / "test_seti" / "skorlar.jsonl"
    skor = {}
    for s in onbellek.read_text().splitlines():
        if s.strip():
            d = json.loads(s)
            skor[d["kayit"]] = d
    kontrol_yolu = Path(a.kontrol)
    kontrol = kontrolu_oku(kontrol_yolu)

    kayitlar = kayitlari_yukle()
    eksik = [k["kayit_no"] for k in kayitlar if f"{k['kaynak']}:{k['kayit_no']}" not in skor]
    if eksik:
        sys.exit(f"{len(eksik)} kayıt skorlanmamış; önce 'skorla'.")
    bilinen = {klip_kimligi(k, p["bas"]) for k in kayitlar for p in skor[f"{k['kaynak']}:{k['kayit_no']}"]["pencereler"]}
    yabanci = sorted(set(kontrol) - bilinen)
    if yabanci:
        sys.exit(f"{kontrol_yolu.name}: aday pencerelerde olmayan klip(ler): {yabanci}")

    with open(BURADA / "turler.csv", encoding="utf-8") as f:
        turler = {r["tur"] for r in csv.DictReader(f)}
    neden, sinirda, uygun = collections.Counter(), [], collections.defaultdict(list)
    otomatik = set()
    if KONUSMA_OTOMATIK.exists():
        with open(KONUSMA_OTOMATIK, encoding="utf-8") as f:
            otomatik = {r["klip"] for r in csv.DictReader(f)}
    ayni_ses = collections.defaultdict(list)
    for k in kayitlar:
        ayni_ses[hashlib.sha1(ses_yukle(k).tobytes()).hexdigest()].append(k)
    yinelenen = {}
    for grup in ayni_ses.values():
        if len(grup) > 1:
            grup = sorted(grup, key=lambda k: ozet(k["kayit_no"]))
            celiskili = len({k["sinif"] for k in grup}) > 1
            for k in grup if celiskili else grup[1:]:
                yinelenen[id(k)] = "aynı ses, çelişen tür etiketi" if celiskili else "aynı ses, yinelenen kayıt"
    for k in kayitlar:
        d = skor[f"{k['kaynak']}:{k['kayit_no']}"]
        k["ornek"] = d["ornek"]
        for p in d["pencereler"]:
            kim = klip_kimligi(k, p["bas"])
            p.update(klip=kim, kisa=d["ornek"] < PENCERE_ORNEK)
            if p.get("sessiz"):
                neden["sessiz"] += 1
                continue
            if id(k) in yinelenen:
                neden[yinelenen[id(k)]] += 1
                continue
            if kim in otomatik and kontrol.get(kim) != "temiz":
                neden["konuşma (otomatik, iki algılayıcı)"] += 1
                continue
            isira = p["insan"][2]
            if kontrol.get(kim) == "konusma":
                neden["konuşma (elle)"] += 1
                continue
            if isira <= a.konusma_sira:
                neden["konuşma (Perch)"] += 1
                continue
            if isira <= a.konusma_sinirda_sira and kontrol.get(kim) != "temiz":
                neden["konuşma sınırda (dinlenmedi)"] += 1
                sinirda.append((k, p))
                continue
            ks, kl, kr = p["kus"]
            if k["sinif"] == KUS_YOK and (kl >= a.kus_ust or (ks in turler and kr <= a.kus_tur_sira
                                                               and kl >= a.kus_tur_logit)):
                neden["kus_yok: arka planda kuş"] += 1
                continue
            if len(uygun[id(k)]) < 2:
                uygun[id(k)].append(p)

    # Seçim: sınıf başına, gözlemciler arasında sırayla.
    sinif_kayit = collections.defaultdict(list)
    for k in kayitlar:
        if uygun[id(k)]:
            sinif_kayit[k["sinif"]].append(k)
    secilen = []
    for sinif, ks in sorted(sinif_kayit.items()):
        asil = [k for k in ks if not k["yedek"]]
        gruplar = [asil] + ([[k for k in ks if k["yedek"]]] if sinif == KUS_YOK else [])
        kalan = a.sinif_en_cok
        for grup in gruplar:
            gozlemci = collections.defaultdict(list)
            for k in grup:
                gozlemci[kisi_anahtari(k["gozlemci"])].append(k)
            adaylar = []
            for g, gk in gozlemci.items():
                for j, k in enumerate(sorted(gk, key=lambda k: ozet(k["kayit_no"]))):
                    for c, p in enumerate(uygun[id(k)]):
                        adaylar.append(((c, j, ozet(g)), k, p))
            adaylar.sort(key=lambda t: t[0])
            secilen += [(k, p) for _, k, p in adaylar[:kalan]]
            kalan -= min(kalan, len(adaylar))
            if kalan == 0:
                break
    if len(secilen) > 500:
        sys.exit(f"{len(secilen)} klip > 500; --sinif-en-cok küçültün.")

    # Önceki test setiyle fark (yalnız rapor).
    onceki = {}
    if (TEST_DIZINI / "etiketler.csv").exists():
        with open(TEST_DIZINI / "etiketler.csv", encoding="utf-8") as f:
            onceki = {r["dosya"][:-4]: r["sinif"] for r in csv.DictReader(f)}
    yeni = {p["klip"]: k["sinif"] for k, p in secilen}

    # Yaz.
    girdi = TEST_DIZINI / "girdi"
    if girdi.exists():
        shutil.rmtree(girdi)
    girdi.mkdir(parents=True)
    ses_on = {}
    for k, p in secilen:
        if id(k) not in ses_on:
            ses_on[id(k)] = ses_yukle(k)
        wav_yaz(girdi / f"{p['klip']}.wav", sabit_uzunluk(ses_on[id(k)][p["bas"]:p["bas"] + PENCERE_ORNEK]))
    secilen.sort(key=lambda t: t[1]["klip"])
    siniflar = sorted({r["tur"] for r in csv.DictReader(open(BURADA / "turler.csv", encoding="utf-8"))}) + [KUS_YOK]
    (TEST_DIZINI / "siniflar.txt").write_text("\n".join(siniflar) + "\n", encoding="utf-8")
    with open(TEST_DIZINI / "etiketler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "sinif"])
        w.writerows([[f"{p['klip']}.wav", k["sinif"]] for k, p in secilen])
    with open(TEST_DIZINI / "kaynaklar.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "sinif", "takson", "kaynak", "kayit_no", "baslangic_sn", "doldurulan_sn",
                    "kaydeden", "lisans", "url"])
        for k, p in secilen:
            dolgu = max(0, PENCERE_ORNEK - (k["ornek"] - p["bas"])) / ORNEKLEME_HIZI
            w.writerow([f"{p['klip']}.wav", k["sinif"], k["takson"], k["kaynak"], k["kayit_no"],
                        f"{p['bas'] / ORNEKLEME_HIZI:.2f}", f"{dolgu:.2f}", k["gozlemci"], k["lisans"], k["url"]])
    # Seçim kaydı (Perch skorları; öğretmenin bu kliplerdeki başarısını görmek için).
    with open(BURADA / "test_secim.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["klip", "sinif", "hedef_logit", "hedef_sira", "ilk1", "insan_sinif", "insan_logit",
                    "insan_sira", "kus_sinif", "kus_logit", "kus_sira"])
        for k, p in secilen:
            h = p["hedef"] or ["", ""]
            w.writerow([p["klip"], k["sinif"], *h, p["ilk3"][0][0], *p["insan"], *p["kus"]])
    # Sınırdakiler: dinlemek için WAV'lar önbelleğe, liste repoya.
    dinle = veri_dizini() / "test_seti" / "dinle"
    if dinle.exists():
        shutil.rmtree(dinle)
    dinle.mkdir(parents=True)
    with open(SINIRDA_LISTE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["klip", "sinif", "insan_sinif", "insan_logit", "insan_sira", "ilk1", "url", "baslangic_sn"])
        for k, p in sorted(sinirda, key=lambda t: -t[1]["insan"][1]):
            ses = ses_yukle(k)
            wav_yaz(dinle / f"{p['klip']}.wav", sabit_uzunluk(ses[p["bas"]:p["bas"] + PENCERE_ORNEK]))
            w.writerow([p["klip"], k["sinif"], *p["insan"], p["ilk3"][0][0], k["url"],
                        f"{p['bas'] / ORNEKLEME_HIZI:.2f}"])
    kontrolu_tamamla(kontrol_yolu, [p["klip"] for _, p in sorted(sinirda, key=lambda t: -t[1]["insan"][1])])

    readme_yaz(secilen, neden, len(sinirda), a)
    sayi = collections.Counter(k["sinif"] for k, _ in secilen)
    log(f"Elenen pencereler: {dict(neden)}")
    log(f"Seçilen: {len(secilen)} klip, {len(sayi)} sınıf; sınıf başı min {min(sayi.values())}, "
        f"medyan {int(np.median(list(sayi.values())))}; kus_yok {sayi[KUS_YOK]} "
        f"(yedek XC {sum(k['yedek'] for k, _ in secilen)})")
    log(f"Sınırda (dinlenecek): {len(sinirda)} → {SINIRDA_LISTE.name}, WAV'lar {dinle}")
    cikan = sorted(set(onceki) - set(yeni))
    giren = sorted(set(yeni) - set(onceki))
    log(f"Önceki test setine göre: çıkan {len(cikan)}, giren {len(giren)}")
    for kim in cikan:
        log(f"  - {kim}  {onceki[kim]}" + (f"  (elle: {kontrol[kim]})" if kim in kontrol else ""))
    for kim in giren:
        log(f"  + {kim}  {yeni[kim]}" + (f"  (elle: {kontrol[kim]})" if kim in kontrol else ""))


def lisans_turu_kisa(l):
    return l if l == "CC0" else l.rsplit("-", 1)[0]


def readme_yaz(secilen, neden, sinirda_sayi, a):
    with open(BURADA / "turler.csv", encoding="utf-8") as f:
        ing = {r["tur"]: r["ingilizce_ad"] for r in csv.DictReader(f)}
    kayit = {(k["kaynak"], k["kayit_no"]) for k, _ in secilen}
    kisi = {kisi_anahtari(k["gozlemci"]) for k, _ in secilen}
    lis = collections.Counter(lisans_turu_kisa(k["lisans"]) for k, _ in secilen)
    kaynak = collections.Counter(k["kaynak"] for k, _ in secilen)
    dolgu = sum(1 for k, p in secilen if k["ornek"] - p["bas"] < PENCERE_ORNEK)
    tablo = collections.defaultdict(lambda: [0, set(), set(), collections.Counter()])
    for k, p in secilen:
        t = tablo[k["sinif"]]
        t[0] += 1
        t[1].add(k["kayit_no"])
        t[2].add(kisi_anahtari(k["gozlemci"]))
        t[3][lisans_turu_kisa(k["lisans"])] += 1
    satirlar = []
    for s in sorted(tablo, key=lambda s: (s == KUS_YOK, s)):
        n, ks, gs, ls = tablo[s]
        ad = f"*{s}* ({ing[s]})" if s in ing else "`kus_yok` (kuş yok)"
        satirlar.append(f"| {ad} | {n} | {len(ks)} | {len(gs)} | "
                        + ", ".join(f"{l} {c}" for l, c in sorted(ls.items())) + " |")
    yedek = sum(k["yedek"] for k, _ in secilen)
    yil = collections.Counter(k["tarih"][:4] or "?" for k, _ in secilen)
    takson = collections.Counter(k["takson"] for k, _ in secilen if k["sinif"] == KUS_YOK and not k["yedek"])
    metin = f"""# Test seti

Bu dosya `training/veri/test_seti_yap.py yaz` ile üretilir; elle düzenlemeyin.

## Biçim

- `girdi/*.wav`: 32 kHz, mono, 16-bit PCM, tam 5 saniyelik klipler. Kartta Python'un `wave`
  modülüyle okunur, ek paket gerekmez. Her klip bir değerlendirme örneğidir. Dosya adı
  `<kaynak><kayıt no>-<başlangıç, 0,1 sn>.wav`.
- `etiketler.csv`: UTF-8, başlık `dosya,sinif`. `sinif`, `siniflar.txt`'teki bir satırla birebir aynıdır.
- `siniflar.txt`: satır başına bir sınıf: {len(ing)} bilimsel tür adı + `kus_yok`.
- `kaynaklar.csv`: her klibin kaydı, başlangıç saniyesi, doldurulan süre, kaydedeni, lisansı, adresi.

## İçerik

**{len(secilen)} klip**, {len(tablo)} sınıf, {len(kayit)} kayıt, {len(kisi)} kaydeden/gözlemci.
Kaynak: iNaturalist Türkiye (araştırma düzeyi gözlemler) {kaynak['inaturalist']} klip{
    f", Xeno-canto (Türkiye dışı, yalnız `kus_yok`) {yedek} klip" if yedek else ""}.
Hiçbir kayıt eğitimde ya da doğrulamada yok; gözlemcilerinin Xeno-canto ve komşu ülke iNaturalist
kayıtları da eğitimden çıkarıldı (ad eşleşmesiyle).

**Lisans dağılımı (klip):** {", ".join(f"{l} {c}" for l, c in sorted(lis.items()))}.
Klipler kendi kayıtlarının Creative Commons lisansıyla dağıtılır; ND alınmaz (klip kesmek
türetmedir). NC lisanslı klipler yalnız ticari olmayan amaçla kullanılabilir; bu yarışma ticari
değildir. Atıflar: [kaynaklar.csv](kaynaklar.csv) ve [docs/veri-atiflari.csv](../docs/veri-atiflari.csv).

## Nasıl seçildi

1. **Aday pencereler:** her kayıttan en çok 3 örtüşmeyen 5 sn pencere, bant enerjisi en yüksek
   olanlar (kuş: 1–10 kHz; `kus_yok`: 0,2–14 kHz). 5 sn'den kısa kayıtlar tek pencere olur ve
   `src/onisleme.py`'deki `sabit_uzunluk` ile sonuna sıfır eklenerek 5 sn'ye tamamlanır (eğitimde de
   aynı fonksiyon). Doldurulan klip: {dolgu}.
2. **İnsan konuşması elemesi (Perch v2 öğretmen skorları):** en iyi insan sesi sınıfı (Speech,
   Conversation, Human_voice, ... 20 sınıf) tüm 14 795 sınıf içinde ilk {a.konusma_sira} içindeyse elendi;
   ilk {a.konusma_sinirda_sira} içindeyse **sınırda** sayıldı ve elle dinlenip
   `training/veri/konusma_kontrol.csv`'de `temiz` işaretlenmedikçe alınmadı. Logit değil sıra
   kullanıldı: Perch'ün `Human_voice` logiti kuşlu pencerelerde de yüksek (medyan ~2,2).
   Ayrıca Perch'ten bağımsız iki algılayıcının (Silero VAD ≥ 0,1 sn konuşma **ve** YAMNet insan sesi skoru
   ≥ 0,5) birlikte konuşma bulduğu klipler elendi (`konusma_tara.py`, `konusma_otomatik.csv`).
   Bu eleme otomatiktir; klipler kulakla dinlenmedi.
   Sınırda kalan (dinlenmediği için alınmayan) pencere: {sinirda_sayi}. Perch'ün insan sesi tespiti
   doğrulanmadı; konuşma içeren klip kalmış olabilir.
3. **`kus_yok` arka plan kuş elemesi:** herhangi bir kuş sınıfının logiti ≥ {a.kus_ust} ise ya da en
   iyi kuş bizim {len(ing)} türümüzden biri, ilk {a.kus_tur_sira} içinde ve logiti ≥ {a.kus_tur_logit} ise elendi.
   Yalnız sıraya bakılmadı: Perch tanımadığı seslerde (böcek, kurbağa) çoğunlukla egzotik bir
   kuşu ilk sıraya koyuyor; bu kural kus_yok'un çoğunu atardı.
4. **Hedef türün Perch skoru seçimde kullanılmadı:** öğretmenin "kolay" bulduğu kliplere kayma
   olmasın. Bu yüzden enerjinin en yüksek olduğu pencerede hedef tür değil başka bir ses olabilir
   (etiket gürültüsü); etiket kaydın iNaturalist tür adıdır.
5. **Denge:** kayıt başına en çok 2 klip, sınıf başına en çok {a.sinif_en_cok} klip; gözlemciler arasında sırayla
   (önce her gözlemcinin bir kaydının ilk klibi). Deterministik.

Elenen pencereler: {", ".join(f"{k} {v}" for k, v in sorted(neden.items()))}.

Gözlem yılı (klip): {", ".join(f"{y} {c}" for y, c in sorted(yil.items()))}. Perch v2'nin
sınıf listesi `inat2024_fsd50k` başlıklı: öğretmen iNaturalist 2024 verisiyle eğitildi ve 2024 ve
öncesi kayıtları görmüş olabilir.

`kus_yok` taksonları (iNat Türkiye): {", ".join(f"*{t}* {c}" for t, c in takson.most_common())}.

## Sınırlar

- Az kaydı olan türlerde (3–4 kayıt) en çok 6–8 klip var; bu türlerin metrikleri gürültülüdür.
- iNaturalist kayıtları çoğunlukla telefonla alınmış kısa kayıtlardır; eğitim verisinin çoğu
  Xeno-canto (yönlü mikrofon, Avrupa). Test bu alan kaymasını bilerek içerir.
- Perch v2'nin eğitim verisi iNaturalist'i de içerir: öğretmenin bu test setindeki skoru iyimser
  olabilir (öğrenci için sızıntı değildir; öğrenci bu kayıtları görmedi).

## Tür bazında klip sayısı

| Sınıf | Klip | Kayıt | Gözlemci | Lisans |
| --- | ---: | ---: | ---: | --- |
""" + "\n".join(satirlar) + "\n"
    (TEST_DIZINI / "README.md").write_text(metin, encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    alt = p.add_subparsers(dest="komut", required=True)
    s = alt.add_parser("skorla", help="aday pencereler + Perch skorları (önbellekli)")
    s.add_argument("--aday", type=int, default=3, help="kayıt başına aday pencere (örtüşmeyen)")
    s.add_argument("--model", help="Perch v2 SavedModel dizini")
    s.add_argument("--is-parcacigi", type=int, default=16)
    y = alt.add_parser("yaz", help="eşikler, seçim, test-seti/ dosyaları")
    y.add_argument("--sinif-en-cok", type=int, default=10)
    y.add_argument("--kontrol", default=str(KONUSMA_KONTROL),
                   help="elle dinleme kararları: klip,karar,not (karar: temiz | konusma | boş)")
    y.add_argument("--konusma-sira", type=int, default=5, help="insan sesi sınıfı ilk N'deyse ele")
    y.add_argument("--konusma-sinirda-sira", type=int, default=30, help="insan sesi ilk N'deyse sınırda")
    y.add_argument("--kus-ust", type=float, default=10.0, help="kus_yok: herhangi bir kuş logiti >= ise ele")
    y.add_argument("--kus-tur-sira", type=int, default=3, help="kus_yok: bizim türlerimizden biri ilk N'de ...")
    y.add_argument("--kus-tur-logit", type=float, default=8.0, help="... ve logiti >= ise ele")
    a = p.parse_args()
    {"skorla": komut_skorla, "yaz": komut_yaz}[a.komut](a)


if __name__ == "__main__":
    main()
