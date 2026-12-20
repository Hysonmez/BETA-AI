#!/usr/bin/env python3
"""gamestone_kayit.py v2.1 - GameStone EM kayıt ve kontrol aracı (rtl_power arayüzü).

Yalnızca Python standart kütüphanesi; kart üzerinde ek paket gerekmez.

  python3 gamestone_kayit.py                      # tarayıcıda aç: http://localhost:8080
  python3 gamestone_kayit.py --ag                 # aynı ağdaki telefon/laptoptan da erişim
  python3 gamestone_kayit.py --simulate --hizli   # rtl_power olmadan deneme (SAHTE veri)

Sekmeler
  KAYIT    Keşif    : geniş tarama, (görev x tekrar), ortam her zaman ilk
           Doğrulama: dar bant (10 kHz), bir görev için AÇIK/KAPALI çiftleri
           Tekli    : tek görev / tek frekans; yeni klasöre ya da VAR OLAN oturuma ek kayıt
           Yarım kalan oturumlara "Devam", son kaydı "Yeniden al"
  KONTROL  Her kaydı tek tek aç (ortalama spektrum + min/max bandı, hop kenarları/boşlukları),
           bir frekansı tüm kayıtlarda sorgula, iki grubu (ör. kamera_arka - bosta) karşılaştır
  AYARLAR  ppm, kazanç, kırpma, FFT penceresi, aralıklar, süreler, eşikler, görevler, koşullar
           (gamestone_ayarlar.json'a yazılır, bir sonraki açılışta da geçerli)

Kayıt düzeni: her oturum kendi klasörüne yazılır, hiçbir kayıt silinmez:
  oturumlar/20261217_131500_ucak_kesif/{kesif,dogrula,tekli}/*.csv, defter.csv, plan.json
Yeniden alınan, geçersiz çıkan ya da iptal edilen dosyalar _arsiv/{eski,gecersiz,iptal}/ altına taşınır.
Eski sürümün klasörleri (kayit_ucak/ gibi) çıktı klasöründe durursa KONTROL sekmesinde açılır.
"""
import argparse
import bisect
import collections
import copy
import csv
import io
import json
import math
import os
import platform
import random
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

SURUM = "2.1"
AYAR_DOSYA = "gamestone_ayarlar.json"
KOK_KLASOR = "oturumlar"
ALT_KLASORLER = ("kesif", "dogrula", "tekli")
PENCERELER = ["rectangle", "hamming", "blackman", "blackman-harris", "hann-poisson", "bartlett", "youssef"]
YONETILEN_ARG = {"-f", "-i", "-e", "-g", "-p", "-c", "-d", "-w", "-1"}
DEFTER_ALANLAR = ["tarih", "kosul", "mod", "gorev", "tekrar", "dosya", "ornek_kutu", "tarama", "satir",
                  "durum", "deneme", "not", "etiket", "kutu_khz", "aralik"]
RTL_ALANLARI = ("rtl_power_yolu", "ppm", "gain", "kirp", "cihaz_no", "pencere", "ek_arg")


class Hata(Exception):
    """Kullanıcıya olduğu gibi gösterilen hata."""


# ---------------------------------------------------------------- varsayılan ayarlar
VARSAYILAN_GOREVLER = [
    dict(ad="ortam", baslik="Ortam (telefon yok)",
         yonerge="Telefonu tamamen KAPAT (ya da odadan çıkar). GameStone açık kalsın. Hiçbir şey yapma.",
         acik="", kapali="", kesif=True),
    dict(ad="bosta", baslik="Boşta", yonerge="Telefon açık, ana ekranda, ekran AÇIK. Elleme.",
         acik="", kapali="", kesif=True),
    dict(ad="ekran_kapali", baslik="Ekran kapalı", yonerge="Güç tuşuyla ekranı kapat. Telefona dokunma.",
         acik="Güç tuşuyla ekranı kapat.", kapali="Ekranı aç, ana ekranda bırak.", kesif=True),
    dict(ad="kamera_arka", baslik="Arka kamera açık",
         yonerge="Kamera uygulamasını aç, ARKA kamera vizörü açık kalsın. Çekim yapma.",
         acik="Kamera uygulamasını aç, arka vizör çalışsın.", kapali="Kamera uygulamasını kapat, ana ekrana dön.",
         kesif=True),
    dict(ad="cpu", baslik="CPU yükü", yonerge="Ağır bir oyunu / benchmark uygulamasını başlat ve çalışır bırak.",
         acik="Benchmark / ağır oyunu başlat.", kapali="Benchmark'ı kapat, ana ekrana dön.", kesif=True),
    # Kontrol görevi (keşifte alınmaz): ekran AÇIK ve ekranda hareket var, ama kamera KAPALI.
    # Kamera çizgisi burada da çıkıyorsa çizgi kameraya değil ekrana aittir.
    dict(ad="video_ekran", baslik="Ekran açık + video (kamera yok)",
         yonerge="Galeriden bir video oynat, ekran AÇIK kalsın. Kamera uygulaması KAPALI. Telefona dokunma.",
         acik="Galeriden bir video oynat (kamera uygulaması kapalı).", kapali="Videoyu durdur, ana ekrana dön.",
         kesif=False),
]
VARSAYILAN_KOSULLAR = [
    dict(ad="ucak", baslik="A - Uçak modu (Wi-Fi ve Bluetooth KAPALI)", liste=[
        "Telefon UÇAK MODUNDA; Wi-Fi ve Bluetooth KAPALI",
        "Arka plan uygulamaları kapalı, bildirim ve senkronizasyon yok (Rahatsız Etme açık)",
        "Telefon ve RTL-SDR anteni sabit yerde; tüm kayıtlar boyunca oynatılmayacak",
        "RTL-SDR takılı; SDR#, AirSpy gibi başka programlar KAPALI",
        "Tüm kayıtlar bu oturumda arka arkaya alınacak (ara verilmeyecek)"]),
    dict(ad="wifi", baslik="B - Uçak modu + Wi-Fi AÇIK ve bağlı", liste=[
        "Telefon UÇAK MODUNDA ama Wi-Fi AÇIK ve bir ağa bağlı; Bluetooth KAPALI",
        "Arka planda indirme, video veya senkronizasyon yok (otomatik güncelleme kapalı)",
        "Telefon ve RTL-SDR anteni sabit yerde; tüm kayıtlar boyunca oynatılmayacak",
        "RTL-SDR takılı; SDR#, AirSpy gibi başka programlar KAPALI",
        "Tüm kayıtlar bu oturumda arka arkaya alınacak (ara verilmeyecek)"]),
]
VARSAYILAN = dict(
    rtl_power_yolu="rtl_power", cihaz_no=0, ppm=22, gain="40", kirp=20, pencere="rectangle", ek_arg="",
    kesif_lo=300.0, kesif_hi=450.0, kesif_adim_khz=300.0, tekrar=3, karistir=True,
    dogrula_adim_khz=2.0, dogrula_tekrar=5, dogrula_dinlen=10,
    geri_sayim=5, dinlen=20, sure_modu="otomatik", elle_integ=15, elle_sure=90,
    kat_integ=1.9, kat_sure=8.6, kesif_min_sure=60, dar_kat_sure=11.0, dar_min_sure=15,
    kesif_min_tarama=4, kesif_ornek_min=2, dar_min_tarama=10, dar_ornek_min=1,
    max_deneme=3, ardisik_hata_dur=2,
    gorevler=VARSAYILAN_GOREVLER, kosullar=VARSAYILAN_KOSULLAR,
)
# (grup, [(anahtar, etiket, tür, min | seçenekler, max, açıklama)])
ALANLAR = [
    ("Alıcı (rtl_power)", [
        ("rtl_power_yolu", "rtl_power programı", "yol", None, None, "PATH'te değilse tam yolunu yaz."),
        ("cihaz_no", "Dongle numarası (-d)", "int", 0, 9, "Tek dongle takılıysa 0."),
        ("ppm", "Frekans hatası ppm (-p)", "int", -500, 500,
         "Dongle'ın ölçülmüş hatası. 390 MHz'de 22 ppm ≈ 8.6 kHz kayma; bütün kayıtlarda aynı tut."),
        ("gain", "Kazanç dB (-g)", "gain", 0, 60,
         "Boş = otomatik (önerilmez). Önceki kayıtlar 40 dB. Zincire harici LNA eklersen düşür."),
        ("kirp", "Hop kenarı kırpma % (-c)", "int", 0, 60, "Her hop'un filtre düşen kenarlarını atar. 20 önerilir."),
        ("pencere", "FFT penceresi (-w)", "secim", PENCERELER, None,
         "rectangle = önceki kayıtlarla aynı. Değiştirirsen eski kayıtlarla karşılaştırma bozulur."),
        ("ek_arg", "Ek rtl_power argümanları", "arg", None, None, "Örn. -F 9. -T (Bias-T) güvenlik için engelli."),
    ]),
    ("Keşif (geniş tarama)", [
        ("kesif_lo", "Alt frekans MHz", "float", 24, 1766, ""),
        ("kesif_hi", "Üst frekans MHz", "float", 24, 1766, ""),
        ("kesif_adim_khz", "Adım kHz", "float", 1, 5000,
         "rtl_power FFT boyunu 2'nin kuvvetine yuvarlar: gerçek kutu daha ince çıkabilir."),
        ("tekrar", "Görev başına tekrar", "int", 1, 20, ""),
        ("karistir", "Görev sırasını karıştır", "bool", None, None, "Ortam her zaman ilk alınır."),
    ]),
    ("Doğrulama / tekli (dar bant)", [
        ("dogrula_adim_khz", "Adım kHz", "float", 0.5, 1000, "Birkaç kHz'lik dar hatlar için 2 kHz önerilir (10 kHz hatları sönükleştirir)."),
        ("dogrula_tekrar", "AÇIK/KAPALI çift sayısı", "int", 1, 30, ""),
        ("dogrula_dinlen", "Kayıtlar arası dinlenme sn", "int", 0, 600, ""),
    ]),
    ("Zamanlama", [
        ("geri_sayim", "Kayıt öncesi geri sayım sn", "int", 0, 120, ""),
        ("dinlen", "Keşif kayıtları arası dinlenme sn", "int", 0, 600, ""),
        ("sure_modu", "Süre hesabı", "secim", ["otomatik", "elle"], None,
         "otomatik: ÖN ÖLÇÜM'deki tarama süresi T'den; elle: aşağıdaki sabit -i / -e."),
        ("elle_integ", "Elle: integrasyon -i sn", "int", 1, 3600, ""),
        ("elle_sure", "Elle: kayıt süresi -e sn", "int", 2, 36000, ""),
        ("kat_integ", "Geniş: -i = kat x T", "float", 1, 20, "1.9 → her çıkış bloğu 2 taramanın ortalaması."),
        ("kat_sure", "Geniş: -e = kat x T", "float", 2, 200, "8.6 → en az 4 çıkış bloğu."),
        ("kesif_min_sure", "Geniş: en kısa kayıt sn", "int", 5, 3600, ""),
        ("dar_kat_sure", "Dar: -e = kat x T", "float", 2, 500, "11 → en az 10 tarama."),
        ("dar_min_sure", "Dar: en kısa kayıt sn", "int", 5, 3600, ""),
    ]),
    ("Kayıt kontrolü", [
        ("kesif_min_tarama", "Geniş: en az çıkış bloğu", "int", 1, 1000, ""),
        ("kesif_ornek_min", "Geniş: en az örnek/kutu", "int", 1, 100000, "2'den azsa ortalama alınmamış demektir."),
        ("dar_min_tarama", "Dar: en az tarama", "int", 1, 10000, ""),
        ("dar_ornek_min", "Dar: en az örnek/kutu", "int", 1, 100000, ""),
        ("max_deneme", "Geçersiz kayıtta en çok deneme", "int", 1, 10, ""),
        ("ardisik_hata_dur", "Art arda kaç geçersizde dur", "int", 1, 20, ""),
    ]),
]


# ---------------------------------------------------------------- küçük yardımcılar
def fmt(x):
    return f"{float(x):.6f}".rstrip("0").rstrip(".")


def hz(s):
    """'24M' -> 24e6, '10k' -> 1e4"""
    s = str(s).strip()
    kat = {"k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9}
    return float(s[:-1]) * kat[s[-1]] if s and s[-1] in kat else float(s)


def aralik_yap(lo_mhz, hi_mhz, adim_khz):
    return f"{fmt(lo_mhz)}M:{fmt(hi_mhz)}M:{fmt(adim_khz)}k"


def sayi(v, etiket, mn=None, mx=None, tam=False):
    if v is None or str(v).strip() == "":
        raise Hata(f"{etiket}: boş bırakılamaz.")
    try:
        x = float(str(v).strip().replace(",", "."))
    except ValueError:
        raise Hata(f"{etiket}: sayı değil ({v}).")
    if not math.isfinite(x):
        raise Hata(f"{etiket}: geçersiz sayı.")
    if tam:
        if x != int(x):
            raise Hata(f"{etiket}: tam sayı olmalı.")
        x = int(x)
    if (mn is not None and x < mn) or (mx is not None and x > mx):
        raise Hata(f"{etiket}: {fmt(mn)} ile {fmt(mx)} arasında olmalı.")
    return x


def secimli_sayi(v):
    """Boş ise None, değilse float (MHz alanları için)."""
    if v is None or str(v).strip() == "":
        return None
    return sayi(v, "Frekans")


def json_oku(yol):
    try:
        with open(yol, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def json_yaz(yol, veri):
    gecici = yol + ".tmp"
    with open(gecici, "w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False, indent=2)
    os.replace(gecici, yol)


def ek_arg_dogrula(s):
    try:
        parcalar = shlex.split(s or "")
    except ValueError as e:
        raise Hata(f"Ek argümanlar okunamadı: {e}")
    for p in parcalar:
        if p.startswith("-T"):
            raise Hata("-T (Bias-T) engelli: harici LNA kendi beslemesiyle çalışıyor, dongle'dan voltaj verilmez.")
        if p in YONETILEN_ARG:
            raise Hata(f"{p} bu araç tarafından yönetiliyor; AYARLAR'daki ilgili alanı kullan.")
    return " ".join(shlex.quote(p) for p in parcalar)


# ---------------------------------------------------------------- görev / koşul metinleri
def gorevleri_yaziya(gorevler):
    satirlar = ["# ad | başlık | yönerge | AÇIK yönergesi | KAPALI yönergesi | keşifte (e/h)",
                "# AÇIK ve KAPALI yönergesi olan görevler Doğrulama'da seçilebilir. 'ortam' keşifte hep ilk alınır."]
    for g in gorevler:
        satirlar.append(" | ".join([g["ad"], g["baslik"], g["yonerge"], g.get("acik", ""), g.get("kapali", ""),
                                    "e" if g.get("kesif", True) else "h"]))
    return "\n".join(satirlar)


def gorevleri_coz(metin):
    out, adlar = [], set()
    for no, satir in enumerate(str(metin).splitlines(), 1):
        s = satir.strip()
        if not s or s.startswith("#"):
            continue
        p = [x.strip() for x in s.split("|")]
        if len(p) < 3:
            raise Hata(f"Görevler satır {no}: en az 'ad | başlık | yönerge' gerekli.")
        p += [""] * (6 - len(p))
        ad = p[0]
        if not re.fullmatch(r"[a-z0-9_]{1,40}", ad):
            raise Hata(f"Görevler satır {no}: ad yalnızca küçük harf, rakam ve _ içerebilir ('{ad}').")
        if ad in adlar:
            raise Hata(f"Görevler satır {no}: '{ad}' iki kez yazılmış.")
        adlar.add(ad)
        out.append(dict(ad=ad, baslik=p[1] or ad, yonerge=p[2] or p[1] or ad, acik=p[3], kapali=p[4],
                        kesif=p[5].lower() not in ("h", "hayir", "hayır", "0", "yok", "no", "n")))
    if not out:
        raise Hata("En az bir görev gerekli.")
    return out


def kosullari_yaziya(kosullar):
    bloklar = ["# [ad] başlık   ve altında '- madde' satırları (kontrol listesi)"]
    for k in kosullar:
        bloklar.append("\n".join([f"[{k['ad']}] {k['baslik']}"] + [f"- {m}" for m in k["liste"]]))
    return "\n\n".join(bloklar)


def kosullari_coz(metin):
    out, simdi = [], None
    for no, satir in enumerate(str(metin).splitlines(), 1):
        s = satir.strip()
        if not s or s.startswith("#"):
            continue
        m = re.fullmatch(r"\[([a-z0-9_]{1,30})\]\s*(.*)", s)
        if m:
            if any(k["ad"] == m.group(1) for k in out):
                raise Hata(f"Koşullar satır {no}: '{m.group(1)}' iki kez yazılmış.")
            simdi = dict(ad=m.group(1), baslik=m.group(2).strip() or m.group(1), liste=[])
            out.append(simdi)
        elif s.startswith("-"):
            if simdi is None:
                raise Hata(f"Koşullar satır {no}: madde bir [ad] başlığının altında olmalı.")
            if s[1:].strip():
                simdi["liste"].append(s[1:].strip())
        else:
            raise Hata(f"Koşullar satır {no}: '[ad] başlık' ya da '- madde' bekleniyordu.")
    if not out:
        raise Hata("En az bir koşul gerekli.")
    return out


# ---------------------------------------------------------------- ayarlar
def ayar_dogrula(ham):
    d = {}
    for _, alanlar in ALANLAR:
        for k, et, tur, mn, mx, _y in alanlar:
            v = ham.get(k, VARSAYILAN[k])
            if tur == "int":
                d[k] = sayi(v, et, mn, mx, tam=True)
            elif tur == "float":
                d[k] = sayi(v, et, mn, mx)
            elif tur == "bool":
                d[k] = v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "evet", "on", "e")
            elif tur == "secim":
                if v not in mn:
                    raise Hata(f"{et}: geçersiz seçim ({v}).")
                d[k] = v
            elif tur == "gain":
                s = str(v).strip().lower()
                d[k] = "" if s in ("", "otomatik", "auto") else fmt(sayi(s, et, mn, mx))
            elif tur == "yol":
                d[k] = str(v).strip() or "rtl_power"
            elif tur == "arg":
                d[k] = ek_arg_dogrula(str(v))
    if d["kesif_lo"] >= d["kesif_hi"]:
        raise Hata("Keşif: alt frekans üst frekanstan küçük olmalı.")
    if (d["kesif_hi"] - d["kesif_lo"]) * 1000 / d["kesif_adim_khz"] > 20000:
        raise Hata("Keşif: çok fazla kutu (en çok 20000). Adımı büyüt ya da aralığı daralt.")
    if d["elle_sure"] < d["elle_integ"]:
        raise Hata("Elle kayıt süresi integrasyondan kısa olamaz.")
    gm = ham["gorev_metni"] if "gorev_metni" in ham else gorevleri_yaziya(ham.get("gorevler") or VARSAYILAN_GOREVLER)
    km = ham["kosul_metni"] if "kosul_metni" in ham else kosullari_yaziya(ham.get("kosullar") or VARSAYILAN_KOSULLAR)
    d["gorevler"] = gorevleri_coz(gm)
    d["kosullar"] = kosullari_coz(km)
    return d


def ayar_yukle(yol):
    if os.path.exists(yol):
        try:
            ham = json_oku(yol)
            if not isinstance(ham, dict):
                raise Hata("dosya bozuk")
            return ayar_dogrula(ham), ""
        except Hata as e:
            return ayar_dogrula({}), f"Ayar dosyası okunamadı ({e}); varsayılanlar kullanılıyor. AYARLAR'dan kaydedince düzelir."
    return ayar_dogrula({}), ""


def rtl_komut(a, aralik, ek):
    k = [a["rtl_power_yolu"], "-f", aralik]
    if a["gain"]:
        k += ["-g", a["gain"]]
    k += ["-p", str(a["ppm"]), "-c", f"{a['kirp']}%", "-d", str(a["cihaz_no"])]
    if a["pencere"] != "rectangle":
        k += ["-w", a["pencere"]]
    return k + shlex.split(a["ek_arg"]) + ek


def komut_imzasi(a, aralik):
    return tuple([aralik] + [a[k] for k in RTL_ALANLARI])


def rtl_var_mi(a):
    yol = a["rtl_power_yolu"]
    if not (shutil.which(yol) or os.path.isfile(yol)):
        raise Hata(f"rtl_power bulunamadı ('{yol}'). Linux: sudo apt install rtl-sdr; "
                   "ya da AYARLAR > rtl_power programı alanına tam yolunu yaz.")


def rtl_hata_ozet(metin):
    t = metin or ""
    if "usb_claim_interface" in t or "Device or resource busy" in t:
        return "Dongle başka bir programda açık (SDR#, rtl_tcp, başka bir rtl_power). Onu kapatıp tekrar dene."
    if "No supported devices" in t:
        return "RTL-SDR bulunamadı: USB bağlantısını ve dongle numarasını (-d) kontrol et."
    satirlar = [x.strip() for x in t.strip().splitlines() if x.strip()]
    return (satirlar or ["(çıktı yok)"])[-1][:160]


def sure_hesapla(T, profil, a, hizli=False):
    if a["sure_modu"] == "elle":
        return int(a["elle_integ"]), int(a["elle_sure"])
    if profil == "genis":
        integ = max(2, math.ceil(a["kat_integ"] * T))
        sure = max(10 if hizli else a["kesif_min_sure"], math.ceil(a["kat_sure"] * T))
    else:
        integ = max(1, math.ceil(T))
        sure = max(12 if hizli else a["dar_min_sure"], math.ceil(a["dar_kat_sure"] * max(integ, T)))
    return int(integ), int(sure)


def sim_T(lo_mhz, hi_mhz, hizli):
    return max(1.0, (hi_mhz - lo_mhz) * 1e6 / 676e6 * (4 if hizli else 40))


# ---------------------------------------------------------------- CSV okuma / kontrol
def kontrol_dosya(yol):
    """rtl_power CSV'si: örnek/kutu (en sık), tarama sayısı, satır, kapsanan aralık, gerçek kutu genişliği."""
    ornekler = collections.Counter()
    zamanlar, genislik = set(), []
    satir, lo, hi = 0, None, None
    try:
        f = open(yol, errors="replace")
    except OSError:
        return dict(ornek=0, tarama=0, satir=0, lo=None, hi=None, kutu=0)
    with f:
        for l in f:
            r = l.strip().split(",")
            if len(r) < 7:
                continue
            try:
                a, b, n = float(r[2]), float(r[3]), int(float(r[5]))
            except ValueError:
                continue
            satir += 1
            ornekler[n] += 1
            zamanlar.add((r[0].strip(), r[1].strip()))
            genislik.append((b - a) / max(1, len(r) - 6))
            lo = a if lo is None else min(lo, a)
            hi = b if hi is None else max(hi, b)
    return dict(ornek=ornekler.most_common(1)[0][0] if ornekler else 0, tarama=len(zamanlar), satir=satir,
                lo=lo, hi=hi, kutu=statistics.median(genislik) if genislik else 0)


def degerlendir(k, adim):
    sorun = []
    if k["satir"] == 0:
        sorun.append("dosya boş (rtl_power çalışmadı mı? dongle takılı mı?)")
    else:
        if k["ornek"] < adim["ornek_min"]:
            sorun.append(f"örnek/kutu={k['ornek']}: ortalama alınmamış (tarama süresi > integrasyon)")
        if k["tarama"] < adim["min_tarama"]:
            sorun.append(f"tarama={k['tarama']} < {adim['min_tarama']}")
        tol = min(2e6, 0.1 * (adim["hi_hz"] - adim["lo_hz"]))
        if k["lo"] > adim["lo_hz"] + tol or k["hi"] < adim["hi_hz"] - tol:
            sorun.append(f"aralık eksik ({k['lo'] / 1e6:.3f}-{k['hi'] / 1e6:.3f} MHz)")
    return ("OK" if not sorun else "GECERSIZ"), "; ".join(sorun)


_ONBELLEK = collections.OrderedDict()
_OB_KILIT = threading.Lock()


def spektrum_oku(yol):
    """Kaydın ortalama spektrumu. Kutu merkezi = satır_alt + (i+0.5) * (satır_üst - satır_alt) / değer_sayısı."""
    st = os.stat(yol)
    anahtar = (yol, st.st_mtime_ns, st.st_size)
    with _OB_KILIT:
        if anahtar in _ONBELLEK:
            _ONBELLEK.move_to_end(anahtar)
            return _ONBELLEK[anahtar]
    taramalar = collections.OrderedDict()
    genislik, kenarlar, ornekler = {}, set(), collections.Counter()
    satir = 0
    with open(yol, errors="replace") as f:
        for l in f:
            r = [x.strip() for x in l.split(",")]
            if len(r) < 7:
                continue
            try:
                lo, hi, n = float(r[2]), float(r[3]), int(float(r[5]))
                db = [float(x) for x in r[6:] if x]
            except ValueError:
                continue
            if not db or hi <= lo:
                continue
            satir += 1
            ornekler[n] += 1
            w = (hi - lo) / len(db)
            kenarlar.add((lo, hi))
            d = taramalar.setdefault((r[0], r[1]), {})
            for i, v in enumerate(db):
                if math.isfinite(v):
                    m = round(lo + (i + 0.5) * w)
                    d.setdefault(m, []).append(v)
                    genislik[m] = w
    x = sorted(genislik)
    y, ymin, ymax = [], [], []
    for m in x:
        deg = [sum(t[m]) / len(t[m]) for t in taramalar.values() if m in t]
        y.append(sum(deg) / len(deg))
        ymin.append(min(deg))
        ymax.append(max(deg))
    kenar_listesi = sorted(kenarlar)
    bosluklar, son = [], None
    for lo, hi in kenar_listesi:
        if son is not None and lo > son + 1:
            bosluklar.append((son, lo))
        son = hi if son is None else max(son, hi)
    sp = dict(x=x, w=[genislik[m] for m in x], y=y, ymin=ymin, ymax=ymax, tarama=len(taramalar),
              ornek=ornekler.most_common(1)[0][0] if ornekler else 0, satir=satir, kenarlar=kenar_listesi,
              bosluklar=bosluklar, tek_hop=len(kenar_listesi) == 1,
              kutu=statistics.median(genislik.values()) if genislik else 0)
    with _OB_KILIT:
        _ONBELLEK[anahtar] = sp
        while len(_ONBELLEK) > 80:
            _ONBELLEK.popitem(last=False)
    return sp


def bul(sp, f):
    """f (Hz) frekansını içeren kutu: değer, kutu sınırları, hop kenarına ve hop merkezine (DC) uzaklık."""
    x = sp["x"]
    i = bisect.bisect_left(x, f)
    en = None
    for j in (i - 1, i):
        if 0 <= j < len(x) and abs(f - x[j]) <= sp["w"][j] / 2 + 1:
            if en is None or abs(f - x[j]) < abs(f - x[en]):
                en = j
    if en is None:
        return None
    kenar, dc = None, None
    for lo, hi in sp["kenarlar"]:
        if lo <= f <= hi:
            u = min(f - lo, hi - f)
            if kenar is None or u > kenar:
                kenar = u
                dc = abs(f - (lo + hi) / 2) if sp["tek_hop"] else None
    w = sp["w"][en]
    return dict(deger=sp["y"][en], merkez=x[en], w=w, alt=x[en] - w / 2, ust=x[en] + w / 2, kenar=kenar, dc=dc)


def r2(v):
    return None if v is None else round(v, 2)


# ---------------------------------------------------------------- oturum dosyaları
def defter_son(dizin):
    son = {}
    try:
        with open(os.path.join(dizin, "defter.csv"), newline="", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                son[r.get("dosya", "")] = r
    except OSError:
        pass
    return son


def defter_yaz(ot, adim, k, durum, notu, dosya_rel, sim):
    yol = os.path.join(ot["dizin"], "defter.csv")
    yeni = not os.path.exists(yol)
    with open(yol, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if yeni:
            w.writerow(DEFTER_ALANLAR)
        e = adim.get("etiket", "")
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), ot["kosul"], ot["mod"], adim["gorev"],
                    f"{e}{adim['tekrar']}" if e else adim["tekrar"], dosya_rel, k["ornek"], k["tarama"],
                    k["satir"], durum, adim["deneme"], ("SIM; " if sim else "") + notu, e,
                    fmt(round(k["kutu"] / 1e3, 3)) if k["kutu"] else "", adim["aralik"]])


def arsivle(dizin, rel, tur):
    """Dosyayı silmeden _arsiv/<tur>/ altına taşır; yeni göreli yolu döndürür."""
    kaynak = os.path.join(dizin, rel)
    if not os.path.exists(kaynak):
        return None
    hedef_dizin = os.path.join(dizin, "_arsiv", tur, os.path.dirname(rel))
    os.makedirs(hedef_dizin, exist_ok=True)
    kok = os.path.splitext(os.path.basename(rel))[0] + "_" + time.strftime("%Y%m%d_%H%M%S")
    hedef, n = os.path.join(hedef_dizin, kok + ".csv"), 2
    while os.path.exists(hedef):
        hedef = os.path.join(hedef_dizin, f"{kok}_{n}.csv")
        n += 1
    os.replace(kaynak, hedef)
    return os.path.relpath(hedef, dizin).replace(os.sep, "/")


def dosya_adi_coz(ad, gorev_adlari):
    m = re.match(r"^(.+)_([rt])(\d+)\.csv$", ad)
    if not m:
        return ad[:-4], ""
    kok = m.group(1)
    for e in ("acik", "kapali"):
        if kok.endswith("_" + e) and kok not in gorev_adlari and len(kok) > len(e) + 1:
            return kok[:-len(e) - 1], e
    return kok, ""


def sonraki_no(dizin, alt, ad, etiket, harf, adimlar):
    kalip = re.compile(rf"^{re.escape(ad)}{'_' + etiket if etiket else ''}_{harf}(\d+)\.csv$")
    mx = 0
    adlar = []
    p = os.path.join(dizin, alt)
    if os.path.isdir(p):
        adlar += os.listdir(p)
    adlar += [os.path.basename(s["dosya"]) for s in adimlar if s["dosya"].startswith(alt + "/")]
    for d in adlar:
        m = kalip.match(d)
        if m:
            mx = max(mx, int(m.group(1)))
    return mx + 1


# ---------------------------------------------------------------- sahte rtl_power (yalnızca deneme)
def sahte_db(f, gorev, etiket, rng):
    taban = {"ortam": -29.4, "ekran_kapali": -28.5}.get(gorev, -18.5)
    if gorev == "ekran_kapali" and etiket == "kapali":
        taban = -18.5
    v = taban + rng.gauss(0, 0.3)
    if gorev == "kamera_arka" and etiket != "kapali":
        v += 1.2 + 15 * math.exp(-((f - 424.87e6) / 150e3) ** 2) + 4 * math.exp(-((f - 389.994e6) / 15e3) ** 2)
    if gorev == "cpu" and etiket != "kapali":
        v += 6 * math.exp(-((f - 338.3e6) / 200e3) ** 2)
    return v


class SahteSurec:
    """--simulate: rtl_power gibi CSV yazar. SAHTE veri; klasör adı SIM_ ile başlar."""

    def __init__(self, dosya, adim, bozuk):
        self.stop = threading.Event()
        self.rc = None
        self.t = threading.Thread(target=self._calis, args=(dosya, adim, bozuk), daemon=True)
        self.t.start()

    def _calis(self, dosya, adim, bozuk):
        lo, hi, st = (hz(x) for x in adim["aralik"].split(":"))
        integ, sure = float(adim["integ"]), float(adim["sure"])
        rng = random.Random(f"{dosya}-{adim.get('deneme', 1)}-{time.time()}")
        tarama = 1 if bozuk else max(1, int(sure // integ))
        ornek = 1 if bozuk else 3072
        if self.stop.wait(sure):
            self.rc = -15
            return
        HW, ARA = 2.0989e6, 2.0989e6 + 0.1399e6
        satirlar = [(lo, hi)] if hi - lo <= HW else []
        x = lo
        while hi - lo > HW and x < hi:
            satirlar.append((x, x + HW))
            x += ARA
        t0 = time.time() - sure
        with open(dosya, "w") as f:
            for k in range(tarama):
                z = time.strftime("%Y-%m-%d, %H:%M:%S", time.localtime(t0 + k * integ))
                kayma = rng.gauss(0, 0.4)
                for a, b in satirlar:
                    n = max(1, int(round((b - a) / st)))
                    w = (b - a) / n
                    deg = []
                    for i in range(n):
                        fc = a + (i + 0.5) * w
                        v = sahte_db(fc, adim["gorev"], adim.get("etiket", ""), rng) + kayma
                        if len(satirlar) == 1 and abs(fc - (a + b) / 2) < w:
                            v += 6.0                                   # DC sivrisi
                        deg.append(v)
                    f.write(f"{z}, {a:.0f}, {b:.0f}, {st:.2f}, {ornek}, " + ", ".join(f"{v:.2f}" for v in deg) + "\n")
        self.rc = 0

    def poll(self):
        return None if self.t.is_alive() else (self.rc if self.rc is not None else 0)

    def terminate(self):
        self.stop.set()

    kill = terminate

    def wait(self, timeout=None):
        self.t.join(timeout)
        if self.t.is_alive():
            raise subprocess.TimeoutExpired("sahte", timeout)
        return self.rc


def sureci_durdur(p):
    if p is None or p.poll() is not None:
        return
    p.terminate()
    try:
        p.wait(5)
    except subprocess.TimeoutExpired:
        p.kill()
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            pass


# ---------------------------------------------------------------- motor
class Motor:
    def __init__(self, args):
        self.args = args
        self.kilit = threading.RLock()
        self.cikti = os.path.abspath(args.cikti)
        self.kok = os.path.join(self.cikti, KOK_KLASOR)
        os.makedirs(self.kok, exist_ok=True)
        self.ayar_yolu = os.path.join(self.cikti, AYAR_DOSYA)
        self.ayar, self.ayar_uyari = ayar_yukle(self.ayar_yolu)
        self.olcumler = {}
        self.son_olcum = None
        self.olcum_calisiyor = False
        self.olcum_iptal = False
        self.surec = None
        self.durum_sifirla()

    def durum_sifirla(self):
        with self.kilit:
            self.durum = "bos"           # bos | bekle | geri_sayim | kayit | kontrol | dinlen | bitti | hata
            self.mesaj = ""
            self.kalan = self.toplam = 0.0
            self.komut = None
            self.kuyruk = []
            self.simdi = None
            self.kayitlar = []
            self.n_toplam = 0
            self.tamam_set = set()
            self.son_adim = None
            self.ardisik = 0
            self.eksik = 0
            self.ot = None

    # ---- arayüz durumu
    def snapshot(self):
        with self.kilit:
            s, ot = self.simdi, self.ot
            return dict(
                surum=SURUM, sim=self.args.simulate, durum=self.durum, mesaj=self.mesaj,
                kalan=round(self.kalan, 1), toplam=round(self.toplam, 1),
                adim=None if s is None else dict(
                    id=s["id"], baslik=s["baslik"], yonerge=s["yonerge"], gorev=s["gorev"],
                    etiket=s.get("etiket", ""), deneme=s["deneme"], dosya=s["dosya"],
                    tekrar_kaydi=bool(s.get("tekrar_kaydi")), aralik=s["aralik"], sure=s["sure"]),
                tamam=len(self.tamam_set), n_toplam=self.n_toplam, kuyruk=len(self.kuyruk), eksik=self.eksik,
                kayitlar=list(self.kayitlar), tekrar_alinabilir=self.son_adim is not None,
                oturum=None if ot is None else dict(id=ot["id"], ad=ot["ad"], mod=ot["mod"], kosul=ot["kosul"]),
                olcum=self.son_olcum, olcum_calisiyor=self.olcum_calisiyor, ayar_uyari=self.ayar_uyari)

    # ---- ayarlar
    def ayar_paketi(self):
        with self.kilit:
            a = self.ayar
            return dict(alanlar=ALANLAR, degerler={k: v for k, v in a.items() if k not in ("gorevler", "kosullar")},
                        gorevler=a["gorevler"], kosullar=a["kosullar"], gorev_metni=gorevleri_yaziya(a["gorevler"]),
                        kosul_metni=kosullari_yaziya(a["kosullar"]), dosya=self.ayar_yolu, uyari=self.ayar_uyari)

    def ayar_kaydet(self, g):
        yeni = ayar_dogrula(g)
        with self.kilit:
            json_yaz(self.ayar_yolu, yeni)
            self.ayar = yeni
            self.ayar_uyari = ""
        return self.ayar_paketi()

    def ayar_varsayilan(self):
        return self.ayar_kaydet({})

    # ---- form çözümü (ön ölçüm ve başlatma ortak)
    def plan_hazirla(self, g, a):
        mod = g.get("mod")
        f = dict(mod=mod)
        if mod == "kesif":
            lo = sayi(g.get("kesif_lo"), "Keşif alt MHz", 24, 1766)
            hi = sayi(g.get("kesif_hi"), "Keşif üst MHz", 24, 1766)
            adim = sayi(g.get("kesif_adim"), "Keşif adım kHz", 0.5, 5000)
            f["tekrar"] = sayi(g.get("kesif_tekrar"), "Keşif tekrar", 1, 20, tam=True)
            gorevler = [x for x in a["gorevler"] if x["kesif"]]
            if not gorevler:
                raise Hata("Keşifte alınacak görev yok (AYARLAR > Görevler, son sütun 'e').")
            f["gorevler"] = gorevler
            f["adim_sayisi"] = len(gorevler) * f["tekrar"]
            profil = "genis"
        elif mod == "dogrula":
            ad = g.get("dogrula_gorev")
            gv = next((x for x in a["gorevler"] if x["ad"] == ad), None)
            if gv is None or not (gv["acik"] and gv["kapali"]):
                raise Hata("Doğrulama görevi seç (AÇIK ve KAPALI yönergesi olan görevler).")
            lo = sayi(g.get("dogrula_lo"), "Doğrulama alt MHz", 24, 1766)
            hi = sayi(g.get("dogrula_hi"), "Doğrulama üst MHz", 24, 1766)
            adim = sayi(g.get("dogrula_adim"), "Doğrulama adım kHz", 0.5, 5000)
            f["cift"] = sayi(g.get("dogrula_tekrar"), "AÇIK/KAPALI çift sayısı", 1, 30, tam=True)
            f["gorev"] = gv
            f["adim_sayisi"] = 2 * f["cift"]
            profil = "dar"
        elif mod == "tekli":
            ad = g.get("tekli_gorev")
            yonerge = str(g.get("tekli_yonerge", "")).strip()[:300]
            if ad == "_serbest":
                ad = str(g.get("tekli_serbest", "")).strip()
                if not re.fullmatch(r"[a-z0-9_]{1,40}", ad):
                    raise Hata("Serbest ad: yalnızca küçük harf, rakam ve _ (ör. test_389).")
                gv = dict(ad=ad, baslik=ad, yonerge=yonerge or "Serbest kayıt: istediğin durumu kur ve dokunma.",
                          acik="", kapali="", kesif=False)
            else:
                gv = next((x for x in a["gorevler"] if x["ad"] == ad), None)
                if gv is None:
                    raise Hata("Tekli kayıt için görev seç.")
            etiket = g.get("tekli_etiket", "")
            if etiket not in ("", "acik", "kapali", "cift"):
                raise Hata("Durum seçimi geçersiz.")
            lo = sayi(g.get("tekli_lo"), "Tekli alt MHz", 24, 1766)
            hi = sayi(g.get("tekli_hi"), "Tekli üst MHz", 24, 1766)
            adim = sayi(g.get("tekli_adim"), "Tekli adım kHz", 0.5, 5000)
            f["tekrar"] = sayi(g.get("tekli_tekrar"), "Tekli tekrar", 1, 50, tam=True)
            f.update(gorev=gv, etiket=etiket, yonerge=yonerge, oturum=str(g.get("tekli_oturum", "")))
            f["adim_sayisi"] = f["tekrar"] * (2 if etiket == "cift" else 1)
            profil = "genis" if hi - lo > 2.0 else "dar"
        else:
            raise Hata("Mod seçilmedi.")
        if not lo < hi:
            raise Hata("Alt frekans üst frekanstan küçük olmalı.")
        if (hi - lo) * 1000 / adim > 20000:
            raise Hata("Çok fazla kutu (en çok 20000): adımı büyüt ya da aralığı daralt.")
        f.update(lo=lo, hi=hi, adim=adim, profil=profil, aralik=aralik_yap(lo, hi, adim))
        f["gecikme"] = (1 if self.args.hizli else a["geri_sayim"]) + \
            (1 if self.args.hizli else (a["dinlen"] if mod == "kesif" else a["dogrula_dinlen"]))
        return f

    # ---- ön ölçüm
    def olc(self, g):
        with self.kilit:
            if self.durum != "bos":
                raise Hata("Kayıt sürerken ölçülemez.")
            if self.olcum_calisiyor:
                raise Hata("Ön ölçüm zaten sürüyor.")
            a = copy.deepcopy(self.ayar)
            f = self.plan_hazirla(g, a)
            if not self.args.simulate:
                rtl_var_mi(a)
            self.olcum_calisiyor, self.olcum_iptal, self.son_olcum = True, False, None
        threading.Thread(target=self._olc_is, args=(a, f), daemon=True).start()
        return dict(ok=True)

    def olcum_durdur(self):
        with self.kilit:
            if not self.olcum_calisiyor:
                raise Hata("Süren ölçüm yok.")
            self.olcum_iptal = True
            p = self.surec
        sureci_durdur(p)
        return dict(ok=True)

    def _olc_is(self, a, f):
        imza = komut_imzasi(a, f["aralik"])
        try:
            if self.args.simulate:
                T = sim_T(f["lo"], f["hi"], self.args.hizli)
                time.sleep(min(2.0, T / 5))
            else:
                tmp = os.path.join(self.cikti, f"_olcum_{os.getpid()}.csv")
                cmd = rtl_komut(a, f["aralik"], ["-1", tmp])
                t0 = time.time()
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                with self.kilit:
                    self.surec = p
                try:
                    _, err = p.communicate(timeout=600)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.communicate()
                    raise Hata("Tek tarama 10 dakikayı aştı: aralığı daralt ya da adımı büyüt.")
                T = time.time() - t0
                satir = kontrol_dosya(tmp)["satir"]
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                if self.olcum_iptal:
                    raise Hata("Ölçüm durduruldu.")
                if p.returncode != 0 or satir == 0:
                    raise Hata(f"rtl_power çalışmadı (kod {p.returncode}): "
                               + rtl_hata_ozet(err.decode(errors="replace")))
            integ, sure = sure_hesapla(T, f["profil"], a, self.args.hizli)
            sonuc = dict(ok=True, mod=f["mod"], aralik=f["aralik"], profil=f["profil"], T=round(T, 1),
                         integ=integ, sure=sure, adim=f["adim_sayisi"],
                         toplam_dk=round(f["adim_sayisi"] * (sure + f["gecikme"]) / 60.0, 1))
            with self.kilit:
                self.olcumler[imza] = T
        except Exception as e:
            sonuc = dict(ok=False, mod=f["mod"], aralik=f["aralik"],
                         hata=str(e) if isinstance(e, Hata) else f"{type(e).__name__}: {e}")
        with self.kilit:
            self.son_olcum = sonuc
            self.olcum_calisiyor = False
            self.surec = None

    # ---- oturum açma / oluşturma
    def oturum_ac(self, oid):
        b = self.oturum_bul(oid)
        plan = json_oku(os.path.join(b["dizin"], "plan.json"))
        if not isinstance(plan, dict) or "adimlar" not in plan:
            raise Hata("Bu klasör eski sürümle alınmış; yalnızca KONTROL sekmesinde incelenebilir.")
        if bool(plan.get("simulate")) != bool(self.args.simulate):
            raise Hata("Simülasyon oturumu gerçek modda (ya da tersi) kullanılamaz.")
        try:
            ayar = ayar_dogrula(plan.get("ayar") or {})
        except Hata:
            ayar = copy.deepcopy(self.ayar)
        return dict(id=b["id"], ad=b["ad"], dizin=b["dizin"], mod=plan.get("mod", ""), kosul=plan.get("kosul", ""),
                    cihaz=plan.get("cihaz", ""), ayar=ayar, plan=plan, mevcut=True)

    def bekleyenler(self, ot):
        son = defter_son(ot["dizin"])
        out = []
        for s in ot["plan"]["adimlar"]:
            r = son.get(s["dosya"])
            if not (r and r.get("durum") == "OK" and os.path.exists(os.path.join(ot["dizin"], s["dosya"]))):
                out.append(s)
        return out

    def adimlari_kur(self, f, a, ot, integ, sure):
        rtl = {k: a[k] for k in RTL_ALANLARI}

        def yap(id_, gorev, etiket, tekrar, dosya, baslik, yonerge):
            genis = f["profil"] == "genis"
            return dict(id=id_, gorev=gorev, etiket=etiket, tekrar=tekrar, dosya=dosya, baslik=baslik,
                        yonerge=yonerge, aralik=f["aralik"], integ=integ, sure=sure,
                        dinlen=a["dinlen"] if f["mod"] == "kesif" else a["dogrula_dinlen"],
                        min_tarama=a["kesif_min_tarama"] if genis else a["dar_min_tarama"],
                        ornek_min=a["kesif_ornek_min"] if genis else a["dar_ornek_min"],
                        lo_hz=f["lo"] * 1e6, hi_hz=f["hi"] * 1e6, deneme=1, rtl=rtl)

        adimlar = []
        if f["mod"] == "kesif":
            liste = [(g, r) for g in f["gorevler"] for r in range(1, f["tekrar"] + 1)]
            if a["karistir"]:
                random.Random(ot["ad"]).shuffle(liste)
            liste.sort(key=lambda x: x[0]["ad"] != "ortam")
            for g, r in liste:
                adimlar.append(yap(f"{g['ad']}_r{r}", g["ad"], "", r, f"kesif/{g['ad']}_r{r}.csv",
                                   g["baslik"], g["yonerge"]))
        elif f["mod"] == "dogrula":
            g = f["gorev"]
            for r in range(1, f["cift"] + 1):
                cift = [("acik", g["acik"]), ("kapali", g["kapali"])]
                if a["karistir"]:                       # ısınma/kayma hep AÇIK'a eklenmesin
                    random.Random(f"{ot['ad']}-{g['ad']}-{r}").shuffle(cift)
                for e, yon in cift:
                    adimlar.append(yap(f"{g['ad']}_{e}_r{r:02d}", g["ad"], e, r, f"dogrula/{g['ad']}_{e}_r{r:02d}.csv",
                                       f"{g['baslik']} - {e.upper()}", yon))
        else:
            g, plan = f["gorev"], ot["plan"]
            ana = ot.get("mevcut") and plan.get("aralik") == f["aralik"] and plan.get("mod") in ("kesif", "dogrula")
            etiketler = ["acik", "kapali"] if f["etiket"] == "cift" else [f["etiket"]]
            for _ in range(f["tekrar"]):
                for e in etiketler:
                    if ana and plan["mod"] == "kesif" and not e:
                        alt, harf, gen = "kesif", "r", 0
                    elif ana and plan["mod"] == "dogrula" and e:
                        alt, harf, gen = "dogrula", "r", 2
                    else:
                        alt, harf, gen = "tekli", "t", 2
                    n = sonraki_no(ot["dizin"], alt, g["ad"], e, harf, plan["adimlar"] + adimlar)
                    kok = f"{g['ad']}{'_' + e if e else ''}_{harf}{n:0{gen}d}" if gen else f"{g['ad']}_{harf}{n}"
                    if f["yonerge"]:
                        yon = f["yonerge"] + (f" [{e.upper()}]" if e else "")
                    elif e == "acik":
                        yon = g["acik"] or f"{g['baslik']}: durumu AÇIK yap."
                    elif e == "kapali":
                        yon = g["kapali"] or f"{g['baslik']}: durumu KAPALI yap."
                    else:
                        yon = g["yonerge"]
                    adimlar.append(yap(kok, g["ad"], e, n, f"{alt}/{kok}.csv",
                                       g["baslik"] + (f" - {e.upper()}" if e else ""), yon))
        return adimlar

    def baslat(self, g):
        with self.kilit:
            if self.durum != "bos":
                raise Hata("Bir oturum zaten çalışıyor.")
            if self.olcum_calisiyor:
                raise Hata("Ön ölçüm sürüyor, bitmesini bekle.")
            a = copy.deepcopy(self.ayar)
            f = self.plan_hazirla(g, a)
            if not g.get("liste_tamam"):
                raise Hata("Kontrol listesindeki her maddeyi işaretle.")
            cihaz = str(g.get("cihaz", "")).strip()[:80]
            if a["sure_modu"] == "otomatik":
                T = self.olcumler.get(komut_imzasi(a, f["aralik"]))
                if T is None:
                    if not self.args.simulate:
                        raise Hata("Önce ÖN ÖLÇÜM'e bas: bu aralık ve alıcı ayarlarıyla tarama süresi ölçülmedi.")
                    T = sim_T(f["lo"], f["hi"], self.args.hizli)
            else:
                T = 1.0
            if not self.args.simulate:
                rtl_var_mi(a)
            integ, sure = sure_hesapla(T, f["profil"], a, self.args.hizli)
            uyari = ""
            if f["mod"] == "tekli" and f["oturum"]:
                ot = self.oturum_ac(f["oturum"])
                eski_rtl = {k: ot["ayar"].get(k) for k in RTL_ALANLARI}
                fark = [k for k in RTL_ALANLARI if eski_rtl[k] != a[k]]
                if fark:
                    uyari = ("Dikkat: alıcı ayarları oturumdakinden farklı (" + ", ".join(fark) +
                             "); ek kayıtlar eskileriyle birebir karşılaştırılamayabilir.")
                ot["ayar"] = a
                cihaz = cihaz or ot["cihaz"]
            else:
                kosul = g.get("kosul")
                if kosul not in [k["ad"] for k in a["kosullar"]]:
                    raise Hata("Koşul seç.")
                if not cihaz:
                    raise Hata("Telefon modelini yaz (makale için gerekli).")
                ad = ("SIM_" if self.args.simulate else "") + time.strftime("%Y%m%d_%H%M%S") + f"_{kosul}_{f['mod']}"
                n = 2
                while os.path.exists(os.path.join(self.kok, ad)):
                    ad = ad.rsplit("~", 1)[0] + f"~{n}"
                    n += 1
                kb = next(k for k in a["kosullar"] if k["ad"] == kosul)
                plan = dict(surum=SURUM, olusturma=time.strftime("%Y-%m-%d %H:%M:%S"), simulate=self.args.simulate,
                            kosul=kosul, kosul_baslik=kb["baslik"], kosul_listesi=kb["liste"], cihaz=cihaz,
                            mod=f["mod"], aralik=f["aralik"], ayar=a, bilgisayar=platform.node(),
                            python=sys.version.split()[0], adimlar=[])
                ot = dict(id=f"{KOK_KLASOR}/{ad}", ad=ad, dizin=os.path.join(self.kok, ad), mod=f["mod"],
                          kosul=kosul, cihaz=cihaz, ayar=a, plan=plan, mevcut=False)
            adimlar = self.adimlari_kur(f, a, ot, integ, sure)
            os.makedirs(ot["dizin"], exist_ok=True)
            for s in adimlar:
                os.makedirs(os.path.join(ot["dizin"], os.path.dirname(s["dosya"])), exist_ok=True)
            ot["plan"]["adimlar"].extend(adimlar)
            json_yaz(os.path.join(ot["dizin"], "plan.json"), ot["plan"])
            if not ot["mevcut"] and f["mod"] in ("kesif", "dogrula"):     # eski analiz betikleri için
                json_yaz(os.path.join(ot["dizin"], f"meta_{f['mod']}.json"), dict(
                    surum=SURUM, zaman=ot["plan"]["olusturma"], kosul=ot["kosul"], mod=f["mod"], cihaz=cihaz,
                    simulate=self.args.simulate, ppm=a["ppm"], gain=a["gain"], aralik=f["aralik"],
                    integrasyon=integ, sure_sn=sure, bilgisayar=platform.node(), python=sys.version.split()[0]))
            self._calistir(ot, adimlar, uyari)
            return dict(ok=True, oturum=ot["id"])

    def devam(self, g):
        with self.kilit:
            if self.durum != "bos" or self.olcum_calisiyor:
                raise Hata("Önce süren işin bitmesini bekle.")
            ot = self.oturum_ac(str(g.get("oturum", "")))
            bekleyen = self.bekleyenler(ot)
            if not bekleyen:
                raise Hata("Bu oturumda eksik kayıt yok.")
            if not self.args.simulate:
                rtl_var_mi({**ot["ayar"], **bekleyen[0].get("rtl", {})})
            self._calistir(ot, [dict(s, deneme=1, tekrar_kaydi=False) for s in bekleyen],
                           f"{len(bekleyen)} eksik kayıt sıraya alındı.")
            return dict(ok=True, oturum=ot["id"])

    def _calistir(self, ot, adimlar, mesaj):
        self.ot = ot
        self.kuyruk = list(adimlar)
        self.n_toplam = len({s["dosya"] for s in adimlar})
        self.kayitlar, self.tamam_set, self.son_adim, self.ardisik, self.eksik = [], set(), None, 0, 0
        self.durum, self.mesaj, self.komut, self.simdi = "bekle", mesaj, None, None
        threading.Thread(target=self._dongu, daemon=True).start()

    def komut_ver(self, k):
        with self.kilit:
            if k == "yeni":
                if self.durum in ("bitti", "hata"):
                    self.durum_sifirla()
                    return dict(ok=True)
                raise Hata("Önce oturum bitmeli.")
            if self.durum in ("bos", "bitti", "hata"):
                raise Hata("Çalışan oturum yok.")
            if k == "tekrar_al" and (self.durum != "bekle" or self.son_adim is None):
                raise Hata("Yeniden alınacak kayıt yok (yalnızca bir kayıt bittikten sonra, 'Hazır' beklerken).")
            self.komut = k
            return dict(ok=True)

    # ---- zamanlayıcılar
    def _say(self, sn, durum, erken=None):
        with self.kilit:
            self.durum, self.toplam = durum, float(sn)
        bitis = time.time() + sn
        while True:
            kalan = bitis - time.time()
            with self.kilit:
                self.kalan = max(0.0, kalan)
                k = self.komut
                if k in ("atla", "bitir"):
                    self.komut = None
                    return k
                if k is not None:
                    self.komut = None
            if erken is not None and erken():
                return "erken"
            if kalan <= 0:
                return None
            time.sleep(0.1)

    def _komut_bekle(self, izinli):
        while True:
            with self.kilit:
                k = self.komut
                if k in izinli or k == "bitir":
                    self.komut = None
                    return k
                if k is not None:
                    self.komut = None
            time.sleep(0.1)

    # ---- ana döngü
    def _dongu(self):
        ot = self.ot
        a = ot["ayar"]
        hizli = self.args.hizli
        geri = 1 if hizli else a["geri_sayim"]
        ayar_sorunu = False
        try:
            while True:
                with self.kilit:
                    if not self.kuyruk:
                        break
                    adim = self.kuyruk.pop(0)
                    self.simdi = adim
                    self.durum = "bekle"
                    self.kalan = self.toplam = 0.0
                k = self._komut_bekle(("hazir", "atla", "tekrar_al"))
                if k == "bitir":
                    with self.kilit:
                        self.kuyruk.insert(0, adim)
                    break
                if k == "atla":
                    self._sona_ekle(adim, "ATLANDI")
                    continue
                if k == "tekrar_al":
                    with self.kilit:
                        son = self.son_adim
                        self.kuyruk.insert(0, adim)
                        if son is not None:
                            self.kuyruk.insert(0, dict(son, deneme=son["deneme"] + 1, tekrar_kaydi=True))
                            self.son_adim = None
                            self.mesaj = f"{son['id']} yeniden alınacak; önceki dosyası _arsiv/eski/ altına taşınacak."
                    continue
                r = self._say(geri, "geri_sayim")
                if r == "bitir":
                    break
                if r == "atla":
                    self._sona_ekle(adim, "ATLANDI")
                    continue
                sonuc = self._kaydet(adim)
                if sonuc == "bitir":
                    break
                if sonuc == "atla":
                    self._sona_ekle(adim, "ATLANDI")
                    continue
                with self.kilit:
                    self.durum = "kontrol"
                kd = kontrol_dosya(os.path.join(ot["dizin"], adim["dosya"]))
                durum, notu = degerlendir(kd, adim)
                if durum == "GECERSIZ" and kd["satir"] == 0 and not self.args.simulate:
                    notu += " | rtl_power: " + self._log_son_satir()
                dosya_rel = adim["dosya"]
                if durum == "GECERSIZ":
                    dosya_rel = arsivle(ot["dizin"], adim["dosya"], "gecersiz") or dosya_rel
                if adim.get("tekrar_kaydi"):
                    notu = "yeniden alındı" + ("; " + notu if notu else "")
                defter_yaz(ot, adim, kd, durum, notu, dosya_rel, self.args.simulate)
                with self.kilit:
                    self.kayitlar.append(dict(
                        id=adim["id"] + (f" (deneme {adim['deneme']})" if adim["deneme"] > 1 else ""),
                        durum=durum, ornek=kd["ornek"], tarama=kd["tarama"],
                        kutu=fmt(round(kd["kutu"] / 1e3, 1)) if kd["kutu"] else "", not_=notu))
                    if durum == "OK":
                        self.tamam_set.add(adim["dosya"])
                        self.son_adim = adim
                        self.ardisik = 0
                        self.mesaj = ""
                    else:
                        self.son_adim = None
                        self.ardisik += 1
                        if self.ardisik >= a["ardisik_hata_dur"]:
                            self.mesaj = (f"AYAR SORUNU: art arda {self.ardisik} kayıt geçersiz ({notu}). Oturum durduruldu. "
                                          "ÖN ÖLÇÜM'ü yeniden yap ya da aralığı daralt; sonra 'Devam' ile kalanları al.")
                            self.durum = "hata"
                            ayar_sorunu = True
                        elif adim["deneme"] < a["max_deneme"]:
                            self.kuyruk.append(dict(adim, deneme=adim["deneme"] + 1, tekrar_kaydi=False))
                            self.mesaj = f"{adim['id']} geçersiz: {notu}. Sona eklendi."
                        else:
                            self.mesaj = f"{adim['id']} {a['max_deneme']} denemede de geçersiz: {notu}."
                if ayar_sorunu:
                    break
                with self.kilit:
                    kaldi = bool(self.kuyruk)
                if kaldi and self._say(1 if hizli else adim["dinlen"], "dinlen") == "bitir":
                    break
            with self.kilit:
                self.simdi = None
                if not ayar_sorunu:
                    self.durum = "bitti"
                self.kalan = 0.0
                self.eksik = len(self.bekleyenler(ot))
        except Exception as e:
            with self.kilit:
                self.durum = "hata"
                self.simdi = None
                self.mesaj = f"Beklenmeyen hata: {type(e).__name__}: {e}"
                try:
                    self.eksik = len(self.bekleyenler(ot))
                except Exception:
                    pass

    def _log_son_satir(self):
        try:
            with open(os.path.join(self.ot["dizin"], "rtl_power.log"), "rb") as f:
                satirlar = [x.decode(errors="replace").strip() for x in f.readlines() if x.strip()]
            return rtl_hata_ozet("\n".join(x for x in satirlar if not x.startswith(("#", "$"))))[:120]
        except OSError:
            return "(log yok)"

    def _sona_ekle(self, adim, neden):
        with self.kilit:
            self.kayitlar.append(dict(id=adim["id"], durum=neden, ornek="", tarama="", kutu="", not_="sona eklendi"))
            self.kuyruk.append(adim)
            self.mesaj = f"{adim['id']} {neden.lower()}; sona eklendi."

    def _kaydet(self, adim):
        ot = self.ot
        a = {**ot["ayar"], **adim.get("rtl", {})}
        yol = os.path.join(ot["dizin"], adim["dosya"])
        os.makedirs(os.path.dirname(yol), exist_ok=True)
        if os.path.exists(yol):
            arsivle(ot["dizin"], adim["dosya"], "eski")
        log = None
        if self.args.simulate:
            bozuk = self.args.sim_bozuk > 0 and adim["deneme"] == 1 and \
                (sum(map(ord, adim["id"])) % 3 == 0 or self.args.sim_bozuk >= 99)
            surec = SahteSurec(yol, adim, bozuk)
        else:
            cmd = rtl_komut(a, adim["aralik"], ["-i", str(adim["integ"]), "-e", str(adim["sure"]), yol])
            log = open(os.path.join(ot["dizin"], "rtl_power.log"), "ab")
            log.write(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} {adim['id']}\n$ {shlex.join(cmd)}\n".encode())
            log.flush()
            try:
                surec = subprocess.Popen(cmd, stdout=log, stderr=log)
            except OSError as e:
                log.close()
                with self.kilit:
                    self.mesaj = f"rtl_power başlatılamadı: {e}"
                return None
        with self.kilit:
            self.surec = surec
        try:
            r = self._say(adim["sure"] + 1, "kayit", erken=lambda: surec.poll() is not None)
            if r in ("atla", "bitir"):
                sureci_durdur(surec)
                arsivle(ot["dizin"], adim["dosya"], "iptal")
                return r
            try:
                surec.wait(20)                        # -e süresini rtl_power kendisi bitirir
            except subprocess.TimeoutExpired:
                sureci_durdur(surec)
            rc = surec.poll()
            if rc not in (0, None):
                with self.kilit:
                    self.mesaj = f"rtl_power hata kodu {rc} (oturum klasöründeki rtl_power.log'a bak)"
            return None
        finally:
            with self.kilit:
                self.surec = None
            if log:
                log.close()

    def kapat(self):
        with self.kilit:
            p = self.surec
        sureci_durdur(p)

    # ---- KONTROL: oturumlar ve kayıtlar
    def _adaylar(self):
        out = []
        if os.path.isdir(self.kok):
            for d in sorted(os.listdir(self.kok), reverse=True):
                p = os.path.join(self.kok, d)
                if os.path.isdir(p):
                    out.append((f"{KOK_KLASOR}/{d}", d, p))
        for d in sorted(os.listdir(self.cikti)):
            p = os.path.join(self.cikti, d)
            if d == KOK_KLASOR or d.startswith((".", "_")) or not os.path.isdir(p):
                continue
            if any(os.path.exists(os.path.join(p, x)) for x in ("defter.csv",) + ALT_KLASORLER):
                out.append((d, d, p))
        return out

    def oturum_bul(self, oid):
        for i, ad, p in self._adaylar():
            if i == oid:
                return dict(id=i, ad=ad, dizin=p)
        raise Hata("Oturum bulunamadı (silinmiş ya da taşınmış olabilir). Listeyi yenile.")

    def _kayitlar(self, dizin):
        son = defter_son(dizin)
        adlar = {g["ad"] for g in self.ayar["gorevler"]}
        out = []
        for alt in ALT_KLASORLER:
            p = os.path.join(dizin, alt)
            if not os.path.isdir(p):
                continue
            for ad in sorted(os.listdir(p)):
                if not ad.endswith(".csv"):
                    continue
                rel = f"{alt}/{ad}"
                g, e = dosya_adi_coz(ad, adlar)
                r = son.get(rel)
                if r:
                    g = r.get("gorev") or g
                    if "etiket" in r and r.get("etiket") is not None:
                        e = r["etiket"]
                    else:
                        m = re.match(r"^(acik|kapali)\d+$", r.get("tekrar", ""))
                        e = m.group(1) if m else e
                out.append(dict(dosya=rel, alt=alt, gorev=g, etiket=e, grup=f"{alt}/{g}" + (f":{e}" if e else ""),
                                durum=r.get("durum", "?") if r else "?", ornek=r.get("ornek_kutu", "") if r else "",
                                tarama=r.get("tarama", "") if r else "", kutu_khz=r.get("kutu_khz", "") if r else "",
                                aralik=r.get("aralik", "") if r else ""))
        return out

    def oturumlari_listele(self):
        out = []
        for oid, ad, p in self._adaylar():
            plan = json_oku(os.path.join(p, "plan.json"))
            kayitlar = self._kayitlar(p)
            bilgi = dict(id=oid, ad=ad, v2=isinstance(plan, dict) and "adimlar" in plan,
                         n_kayit=len(kayitlar), n_ok=sum(1 for k in kayitlar if k["durum"] == "OK"), eksik=0)
            if bilgi["v2"]:
                ot = dict(dizin=p, plan=plan)
                bilgi.update(mod=plan.get("mod", ""), kosul=plan.get("kosul", ""), cihaz=plan.get("cihaz", ""),
                             zaman=plan.get("olusturma", ""), aralik=plan.get("aralik", ""),
                             sim=bool(plan.get("simulate")), eksik=len(self.bekleyenler(ot)),
                             liste=plan.get("kosul_listesi", []))
            else:
                meta = next((json_oku(os.path.join(p, m)) for m in sorted(os.listdir(p))
                             if m.startswith("meta_") and m.endswith(".json")), None) or {}
                bilgi.update(mod=meta.get("mod", "eski"), kosul=meta.get("kosul", ""), cihaz=meta.get("cihaz", ""),
                             zaman=meta.get("zaman", ""), aralik=meta.get("aralik") or "",
                             sim=bool(meta.get("simulate")), liste=[])
            out.append(bilgi)
        return out

    def oturum_detay(self, oid):
        b = self.oturum_bul(oid)
        return dict(id=b["id"], ad=b["ad"], kayitlar=self._kayitlar(b["dizin"]))

    def _kayit_yolu(self, oid, dosya):
        b = self.oturum_bul(oid)
        kayitlar = self._kayitlar(b["dizin"])
        k = next((x for x in kayitlar if x["dosya"] == dosya), None)
        if k is None:
            raise Hata("Kayıt bulunamadı.")
        return os.path.join(b["dizin"], dosya), k

    def kayit_spektrum(self, oid, dosya):
        yol, k = self._kayit_yolu(oid, dosya)
        sp = spektrum_oku(yol)
        return dict(dosya=dosya, grup=k["grup"], durum=k["durum"],
                    x=[round(v / 1e6, 6) for v in sp["x"]], y=[r2(v) for v in sp["y"]],
                    ymin=[r2(v) for v in sp["ymin"]], ymax=[r2(v) for v in sp["ymax"]],
                    tarama=sp["tarama"], ornek=sp["ornek"], kutu_khz=round(sp["kutu"] / 1e3, 2),
                    hop=len(sp["kenarlar"]), tek_hop=sp["tek_hop"],
                    merkez=round((sp["kenarlar"][0][0] + sp["kenarlar"][0][1]) / 2e6, 4) if sp["tek_hop"] else None,
                    bosluklar=[[round(a / 1e6, 4), round(b / 1e6, 4)] for a, b in sp["bosluklar"]])

    def frekans_sorgu(self, oid, mhz):
        f = sayi(mhz, "Frekans MHz", 24, 1766) * 1e6
        b = self.oturum_bul(oid)
        satirlar, gruplar = [], collections.OrderedDict()
        for k in self._kayitlar(b["dizin"]):
            sp = spektrum_oku(os.path.join(b["dizin"], k["dosya"]))
            r = bul(sp, f)
            notlar = []
            if r is None:
                notlar.append("ölçülmemiş (hop boşluğu ya da aralık dışı)")
            else:
                if r["kenar"] is not None and r["kenar"] < 2 * r["w"]:
                    notlar.append(f"hop kenarına {r['kenar'] / 1e3:.0f} kHz")
                if r["dc"] is not None and r["dc"] < 2 * r["w"]:
                    notlar.append("DC sivrisi bölgesi")
                if k["durum"] != "GECERSIZ":
                    gruplar.setdefault(k["grup"], []).append(r["deger"])
            satirlar.append(dict(dosya=k["dosya"], grup=k["grup"], durum=k["durum"],
                                 deger=r2(r["deger"]) if r else None,
                                 kutu=f"{r['alt'] / 1e6:.4f}-{r['ust'] / 1e6:.4f}" if r else "",
                                 kutu_khz=round(r["w"] / 1e3, 1) if r else None, not_="; ".join(notlar)))
        return dict(mhz=round(f / 1e6, 6), kayitlar=satirlar,
                    gruplar=[dict(grup=g, n=len(v), ort=r2(sum(v) / len(v)), min=r2(min(v)), max=r2(max(v)))
                             for g, v in gruplar.items()])

    def karsilastir(self, g):
        oid = str(g.get("oturum", ""))
        b = self.oturum_bul(oid)
        a_key, b_key = str(g.get("a", "")), str(g.get("b", ""))
        if not a_key or not b_key or a_key == b_key:
            raise Hata("İki farklı grup seç.")
        kayitlar = self._kayitlar(b["dizin"])
        ka = [k for k in kayitlar if k["grup"] == a_key and k["durum"] != "GECERSIZ"]
        kb = [k for k in kayitlar if k["grup"] == b_key and k["durum"] != "GECERSIZ"]
        if not ka or not kb:
            raise Hata("Seçilen gruplardan birinde geçerli kayıt yok.")
        spa = [spektrum_oku(os.path.join(b["dizin"], k["dosya"])) for k in ka]
        spb = [spektrum_oku(os.path.join(b["dizin"], k["dosya"])) for k in kb]
        lo, hi, hedef = secimli_sayi(g.get("lo")), secimli_sayi(g.get("hi")), secimli_sayi(g.get("hedef"))
        ref = max(spa, key=lambda s: len(s["x"]))
        xs = [x for x in ref["x"] if (lo is None or x >= lo * 1e6) and (hi is None or x <= hi * 1e6)]
        if not xs:
            raise Hata("Seçilen pencerede veri yok.")
        ya, yb, fs, ds, gecerli = [], [], [], [], []
        for f in xs:
            va = [r["deger"] for r in (bul(s, f) for s in spa) if r]
            vb = [r["deger"] for r in (bul(s, f) for s in spb) if r]
            ya.append(r2(sum(va) / len(va)) if va else None)
            yb.append(r2(sum(vb) / len(vb)) if vb else None)
            if va and vb:
                d = sum(va) / len(va) - sum(vb) / len(vb)
                ayr = (min(va) - max(vb)) if d >= 0 else (max(va) - min(vb))
                fs.append(f)
                ds.append(d)
                gecerli.append((f, d, ayr))
        if not gecerli:
            raise Hata("İki grubun ortak ölçülmüş frekansı yok (aralıklar örtüşmüyor).")
        taban, i0, i1 = [], 0, 0
        for f in fs:
            while fs[i0] < f - 10e6:
                i0 += 1
            while i1 < len(fs) and fs[i1] <= f + 10e6:
                i1 += 1
            taban.append(statistics.median(ds[i0:i1]))
        liste = []
        for (f, d, ayr), t in zip(gecerli, taban):
            liste.append(dict(mhz=round(f / 1e6, 4), fark=r2(d), net=r2(d - t), ayrisma=r2(ayr),
                              ayrisiyor=(d >= 0 and ayr > 0) or (d < 0 and ayr < 0)))
        artis = sorted([x for x in liste if x["ayrisiyor"] and x["net"] > 0], key=lambda x: -x["net"])[:12]
        azalis = sorted([x for x in liste if x["ayrisiyor"] and x["net"] < 0], key=lambda x: x["net"])[:12]
        sonuc = dict(a=a_key, b=b_key, n_a=len(ka), n_b=len(kb), x=[round(f / 1e6, 6) for f in xs], ya=ya, yb=yb,
                     medyan=r2(statistics.median(ds)), artis=artis, azalis=azalis, hedef=None)
        if hedef is not None:
            sonuc["hedef"] = self._hedef_analiz(hedef * 1e6, ka, kb, spa, spb, fs, ds)
        return sonuc

    @staticmethod
    def _hedef_analiz(f, ka, kb, spa, spb, fs, ds):
        ra = [(k, bul(s, f)) for k, s in zip(ka, spa)]
        rb = [(k, bul(s, f)) for k, s in zip(kb, spb)]
        va = [r["deger"] for _, r in ra if r]
        vb = [r["deger"] for _, r in rb if r]
        tum = [r for _, r in ra + rb if r]
        kayit = [dict(grup=gr, dosya=k["dosya"], deger=r2(r["deger"]) if r else None,
                      kutu=f"{r['alt'] / 1e6:.4f}-{r['ust'] / 1e6:.4f}" if r else "")
                 for gr, lst in (("A", ra), ("B", rb)) for k, r in lst]
        if not va or not vb:
            return dict(mhz=round(f / 1e6, 4), karar="Bu frekans seçilen kayıtlarda ölçülmemiş "
                        "(hop boşluğu ya da aralık dışı). Tekli kayıtla bu frekansı içeren dar bir aralık al.",
                        sinif="yok", uyarilar=[], kayitlar=kayit)
        ma, mb = sum(va) / len(va), sum(vb) / len(vb)
        d = ma - mb
        ayr = (min(va) - max(vb)) if d >= 0 else (max(va) - min(vb))
        yakin = [dd for ff, dd in zip(fs, ds) if abs(ff - f) <= 10e6]
        t = statistics.median(yakin) if yakin else 0.0
        net = d - t
        ayrisiyor = (d >= 0 and ayr > 0) or (d < 0 and ayr < 0)
        if ayrisiyor and abs(net) >= 1.0:
            karar, sinif = (f"BELİRGİN {'ARTIŞ' if d > 0 else 'AZALIŞ'}: A, B'den net {net:+.2f} dB farklı "
                            "ve bütün tekrarlar ayrışıyor."), "var"
        elif ayrisiyor:
            karar, sinif = ("Tekrarlar ayrışıyor ama farkın çoğu bandın genel kayması "
                            f"(taban farkı {t:+.2f} dB); bu frekansa özgü değil."), "orta"
        else:
            karar, sinif = "Belirgin fark yok: tekrarlar örtüşüyor.", "yok"
        uyarilar = []
        w = tum[0]["w"]
        if w > 50e3:
            uyarilar.append(f"Kutu {w / 1e3:.0f} kHz genişliğinde: dar bir hat bu genişlikte sönükleşir. "
                            "10 kHz adımla Tekli ya da Doğrulama kaydı al.")
        kenar = [r["kenar"] for r in tum if r["kenar"] is not None]
        if kenar and min(kenar) < 2 * w:
            uyarilar.append(f"Hop kenarına {min(kenar) / 1e3:.0f} kHz: alıcı filtresinin düştüğü bölge, değer düşük çıkabilir.")
        dc = [r["dc"] for r in tum if r["dc"] is not None]
        if dc and min(dc) < 2 * w:
            uyarilar.append("DC sivrisi bölgesi (tek hop merkezi): değer yapay olarak yüksek olabilir; aralığı kaydır.")
        if len(va) < 2 or len(vb) < 2:
            uyarilar.append("Grup başına 2'den az kayıt: ayrışma kararı güvenilmez.")
        if len(va) < len(ka) or len(vb) < len(kb):
            uyarilar.append("Bazı kayıtlarda bu frekans ölçülmemiş.")
        return dict(mhz=round(f / 1e6, 4), ma=r2(ma), mb=r2(mb), fark=r2(d), taban=r2(t), net=r2(net),
                    ayrisma=r2(ayr), karar=karar, sinif=sinif, uyarilar=uyarilar, kayitlar=kayit,
                    kutu_khz=round(w / 1e3, 1))

    def zip_bayt(self, oid):
        b = self.oturum_bul(oid)
        tampon = io.BytesIO()
        with zipfile.ZipFile(tampon, "w", zipfile.ZIP_DEFLATED) as z:
            for kok, _, dosyalar in os.walk(b["dizin"]):
                for d in sorted(dosyalar):
                    p = os.path.join(kok, d)
                    z.write(p, os.path.join(b["ad"], os.path.relpath(p, b["dizin"])))
        return tampon.getvalue(), re.sub(r"[^A-Za-z0-9_.~-]", "_", b["ad"]) + ".zip"


# ---------------------------------------------------------------- web arayüzü
SAYFA = r"""<!doctype html>
<html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GameStone EM Kayıt Aracı</title>
<style>
 body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:0;background:#f4f5f7;color:#1c1f24}
 header{background:#1f2933;color:#fff;padding:10px 16px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px}
 header b{font-size:18px} .sim{background:#b45309;color:#fff;padding:2px 8px;border-radius:4px;font-size:13px;margin-left:8px}
 nav{display:flex;gap:4px;padding:8px 12px 0;max-width:1000px;margin:0 auto}
 nav button{background:#d5d9df;color:#1c1f24;border-radius:8px 8px 0 0;margin:0;font-size:16px;padding:10px 18px}
 nav button.aktif{background:#fff;border:1px solid #d5d9df;border-bottom:none}
 main{max-width:1000px;margin:0 auto;padding:0 12px 24px}
 .kart{background:#fff;border:1px solid #d5d9df;border-radius:8px;padding:14px;margin:10px 0}
 h2{margin:0 0 8px;font-size:18px} h3{margin:14px 0 6px;font-size:16px} label{display:block;margin:6px 0}
 label.radyo{display:inline-block;margin:4px 14px 4px 0}
 input,select,textarea{font-size:16px;padding:6px;margin:2px 4px 2px 0;border:1px solid #b8c0cc;border-radius:5px;max-width:100%;box-sizing:border-box}
 input.s{width:6.5em} textarea{width:100%;min-height:150px;font-family:ui-monospace,Consolas,monospace;font-size:14px}
 button{font-size:17px;padding:11px 18px;border:0;border-radius:8px;cursor:pointer;background:#2563eb;color:#fff;margin:4px 6px 4px 0}
 button:disabled{background:#9aa5b1;cursor:not-allowed} button.ikinci{background:#52606d} button.tehlike{background:#b91c1c}
 button.kucuk{font-size:14px;padding:6px 10px}
 .alan{background:#f8fafc;border:1px solid #e4e7eb;border-radius:6px;padding:8px;margin:8px 0;line-height:2.2}
 .buyuk{font-size:26px;font-weight:700;margin:4px 0} .yonerge{font-size:22px;margin:8px 0;padding:10px;background:#eef2ff;border-radius:6px}
 .sayac{font-size:60px;font-weight:700;text-align:center;margin:6px 0} .durumetiket{font-size:20px;text-align:center;font-weight:600}
 .cubuk{height:14px;background:#e4e7eb;border-radius:7px;overflow:hidden} .cubuk>div{height:100%;background:#2563eb;width:0}
 .tablo{overflow-x:auto} table{border-collapse:collapse;width:100%;font-size:14px} th,td{border-bottom:1px solid #e4e7eb;padding:5px 6px;text-align:left;white-space:nowrap}
 .OK{color:#166534;font-weight:700} .GECERSIZ{color:#b91c1c;font-weight:700} .ATLANDI{color:#52606d;font-weight:700}
 .hata{background:#fee2e2;border:1px solid #fca5a5;color:#7f1d1d;padding:8px;border-radius:6px;margin:8px 0}
 .uyari{background:#fef3c7;border:1px solid #fcd34d;color:#78350f;padding:8px;border-radius:6px;margin:8px 0}
 .bilgi{color:#334e68;font-size:14px;display:block;line-height:1.4}
 .gizli{display:none!important} small{color:#52606d}
 canvas{width:100%;height:340px;display:block;background:#fff;border:1px solid #e4e7eb;border-radius:6px;touch-action:pan-y}
 .okuma{font-family:ui-monospace,Consolas,monospace;font-size:13px;min-height:1.4em;margin:4px 0;white-space:pre-wrap}
 .karar{padding:10px;border-radius:6px;margin:6px 0;font-size:17px}
 .karar.var{background:#dcfce7;border:1px solid #86efac} .karar.orta{background:#fef3c7;border:1px solid #fcd34d} .karar.yok{background:#f1f5f9;border:1px solid #cbd5e1}
 a.mhz{color:#2563eb;cursor:pointer;text-decoration:underline}
 .izgara{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:4px 16px}
 label.ayar span{display:block;font-weight:600;font-size:14px} label.ayar small{display:block;font-size:12px}
</style></head><body>
<header><div><b>GameStone EM Kayıt Aracı</b><span id="simRozet" class="sim gizli">SİMÜLASYON - sahte veri</span></div><div id="bag">v-</div></header>
<nav><button data-s="kayit" class="aktif">KAYIT</button><button data-s="kontrol">KONTROL</button><button data-s="ayarlar">AYARLAR</button></nav>
<main>
<div id="hata" class="hata gizli"></div>
<div id="uyari" class="uyari gizli"></div>

<section id="s_kayit">
 <div id="hazirlik" class="kart gizli">
  <h2>Yeni kayıt</h2>
  <div><b>Mod</b><br>
   <label class="radyo"><input type="radio" name="mod" value="kesif" checked> Keşif (geniş tarama)</label>
   <label class="radyo"><input type="radio" name="mod" value="dogrula"> Doğrulama (dar bant AÇIK/KAPALI)</label>
   <label class="radyo"><input type="radio" name="mod" value="tekli"> Tekli / ek kayıt</label></div>
  <div id="f_kesif" class="alan">
   Alt MHz <input class="s" id="k_lo" inputmode="decimal"> Üst MHz <input class="s" id="k_hi" inputmode="decimal">
   Adım kHz <input class="s" id="k_adim" inputmode="decimal"> Tekrar <input class="s" id="k_tekrar" inputmode="numeric">
   <span class="bilgi" id="k_bilgi"></span></div>
  <div id="f_dogrula" class="alan gizli">
   Görev <select id="d_gorev"></select> Çift sayısı <input class="s" id="d_tekrar" inputmode="numeric"><br>
   Alt MHz <input class="s" id="d_lo" inputmode="decimal"> Üst MHz <input class="s" id="d_hi" inputmode="decimal">
   Adım kHz <input class="s" id="d_adim" inputmode="decimal"><br>
   Hedef MHz <input class="s" id="d_hedef" inputmode="decimal"> <button class="kucuk ikinci" id="d_hedefle">Aralığı hedefe göre kur</button>
   <span class="bilgi" id="d_bilgi"></span></div>
  <div id="f_tekli" class="alan gizli">
   Klasör <select id="t_oturum"></select><br>
   Görev <select id="t_gorev"></select> <span id="t_serbestK" class="gizli">Ad <input class="s" id="t_serbest" placeholder="test_389"></span>
   Durum <select id="t_etiket"><option value="">yok</option><option value="acik">AÇIK</option><option value="kapali">KAPALI</option><option value="cift">AÇIK + KAPALI (çift)</option></select>
   Tekrar <input class="s" id="t_tekrar" inputmode="numeric"><br>
   Alt MHz <input class="s" id="t_lo" inputmode="decimal"> Üst MHz <input class="s" id="t_hi" inputmode="decimal">
   Adım kHz <input class="s" id="t_adim" inputmode="decimal"><br>
   Hedef MHz <input class="s" id="t_hedef" inputmode="decimal"> <button class="kucuk ikinci" id="t_hedefle">Aralığı hedefe göre kur</button><br>
   Yönerge (boşsa görevinki) <input id="t_yonerge" style="width:min(100%,30em)">
   <span class="bilgi" id="t_bilgi"></span></div>
  <div id="kosulK"><b>Koşul</b><div id="kosullar"></div></div>
  <label><b>Telefon modeli</b> <input id="cihaz" placeholder="örn. SM-J730F"></label>
  <b>Kontrol listesi</b> <small>(hepsi işaretlenmeden başlamaz)</small><div id="liste"></div>
  <div style="margin:8px 0"><button id="btnOlc" class="ikinci">ÖN ÖLÇÜM (tarama süresini ölç)</button>
   <button id="btnOlcDur" class="kucuk tehlike gizli">Ölçümü durdur</button><div id="olcumSonuc" class="bilgi"></div></div>
  <button id="btnBaslat">KAYDI BAŞLAT</button>
 </div>
 <div id="yarimK" class="kart gizli"><h2>Yarım kalan oturumlar</h2><div class="tablo"><table><tbody id="yarim"></tbody></table></div></div>
 <div id="calisma" class="kart gizli">
  <div id="ilerleme"></div>
  <div class="cubuk"><div id="genel"></div></div>
  <div class="buyuk" id="baslik"></div>
  <div class="yonerge" id="yonerge"></div>
  <div class="durumetiket" id="etiket"></div>
  <div class="sayac" id="sayac"></div>
  <div class="cubuk"><div id="cubuk"></div></div>
  <div style="margin-top:10px">
   <button id="btnHazir">HAZIRIM - KAYDI BAŞLAT</button>
   <button id="btnTekrar" class="ikinci">Önceki kaydı yeniden al</button>
   <button id="btnAtla" class="ikinci">Atla / sona ekle</button>
   <button id="btnBitir" class="tehlike">Oturumu bitir</button></div>
  <small id="adimBilgi"></small>
 </div>
 <div id="bitti" class="kart gizli">
  <h2>Oturum bitti</h2><div id="ozet"></div>
  <p><a id="zipLink" href="#"><button>ZIP'i indir</button></a>
   <button id="btnKontrolAc" class="ikinci">KONTROL'de aç</button>
   <button id="btnYeni" class="ikinci">Tamam / yeni kayıt</button></p>
 </div>
 <div id="kayitKart" class="kart gizli"><h2>Bu çalıştırmadaki kayıtlar</h2>
  <div class="tablo"><table><thead><tr><th>Kayıt</th><th>Durum</th><th>örnek/kutu</th><th>tarama</th><th>kutu kHz</th><th>not</th></tr></thead><tbody id="tbody"></tbody></table></div></div>
</section>

<section id="s_kontrol" class="gizli">
 <div class="kart"><h2>Oturum</h2>
  <select id="o_sec" style="width:min(100%,40em)"></select> <button class="kucuk ikinci" id="o_yenile">Yenile</button>
  <a id="o_zip" href="#"><button class="kucuk">ZIP indir</button></a>
  <div id="o_ozet" class="bilgi"></div>
  <div class="tablo"><table><thead><tr><th>Dosya</th><th>Grup</th><th>Durum</th><th>örnek/kutu</th><th>tarama</th><th>kutu kHz</th><th></th></tr></thead><tbody id="o_kayitlar"></tbody></table></div>
 </div>
 <div class="kart"><h2>Grafik</h2><div id="g_baslik" class="bilgi"></div>
  <canvas id="grafik"></canvas><div id="g_okuma" class="okuma">Grafiğe dokun/tıkla: o frekans sorgu alanlarına yazılır.</div>
  Görünüm: alt MHz <input class="s" id="g_lo" inputmode="decimal"> üst MHz <input class="s" id="g_hi" inputmode="decimal">
  <button class="kucuk" id="g_uygula">Uygula</button> <button class="kucuk ikinci" id="g_isaret">İşaret ±1 MHz</button> <button class="kucuk ikinci" id="g_tum">Tümü</button>
  <div id="g_meta" class="bilgi"></div>
 </div>
 <div class="kart"><h2>Frekans sorgula (her kayıt tek tek)</h2>
  MHz <input class="s" id="q_mhz" inputmode="decimal"> <button id="q_btn">Sorgula</button><div id="q_sonuc"></div></div>
 <div class="kart"><h2>İki grubu karşılaştır</h2>
  A <select id="c_a"></select> B <select id="c_b"></select><br>
  Hedef MHz <input class="s" id="c_hedef" inputmode="decimal"> Pencere alt <input class="s" id="c_lo" inputmode="decimal"> üst <input class="s" id="c_hi" inputmode="decimal">
  <button id="c_btn">Karşılaştır</button><div id="c_sonuc"></div></div>
</section>

<section id="s_ayarlar" class="gizli">
 <div class="kart"><h2>Ayarlar</h2><small id="ayarDosya"></small>
  <div id="ayarForm"></div>
  <h3>Görevler</h3><small>Her satır: ad | başlık | yönerge | AÇIK yönergesi | KAPALI yönergesi | keşifte (e/h). # ile başlayan satır açıklamadır.</small>
  <textarea id="gorevMetni"></textarea>
  <h3>Koşullar</h3><small>[ad] başlık, altında '- madde' satırları (başlatmadan önce işaretlenecek kontrol listesi).</small>
  <textarea id="kosulMetni"></textarea>
  <p><button id="ayarKaydet">AYARLARI KAYDET</button> <button class="ikinci" id="ayarVarsayilan">Varsayılanlara dön</button></p>
  <div id="ayarDurum" class="bilgi"></div>
  <small>Kaydedilen ayarlar yeni oturumlarda geçerli olur. Süren ya da yarım kalan oturum kendi ayarlarıyla devam eder.</small>
 </div>
</section>
</main>
<script>
const $=id=>document.getElementById(id);
let S=null,AY=null,OT=[],sekme='kayit',sonDurum=null,kontrolHedef='',KO={kayitlar:[]};
let G={seriler:[],isaret:null,gor:null,baslik:''};
const CALISIR=['bekle','geri_sayim','kayit','kontrol','dinlen'];
const ETIKET={bekle:"Hazır olunca butona bas",geri_sayim:"Başlıyor - hazırlan",kayit:"KAYIT - görevi sürdür, dokunma",kontrol:"Kayıt kontrol ediliyor...",dinlen:"Dinlen - bir sonraki adıma hazırlan"};
function esc(s){return String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function ls(k,v){try{if(v===undefined)return localStorage.getItem(k);localStorage.setItem(k,v);}catch(e){return null;}return null;}
function hataGoster(m){const e=$('hata');e.textContent=m||'';e.classList.toggle('gizli',!m);if(m)e.scrollIntoView({block:'nearest'});}
function goster(id,v){$(id).classList.toggle('gizli',!v);}
function deger(id){return $(id).value.trim().replace(',','.');}
async function getJ(u){try{const r=await fetch(u,{cache:'no-store'});const j=await r.json();if(j.hata)hataGoster(j.hata);return j;}catch(e){return {hata:'Sunucuya ulaşılamadı.'};}}
async function post(u,b){let j;try{const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json','X-GS':'1'},body:JSON.stringify(b||{})});j=await r.json();}catch(e){j={hata:'Sunucuya ulaşılamadı.'};}hataGoster(j.hata||'');return j;}

// ---------------- sekmeler
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>sekmeAc(b.dataset.s));
function sekmeAc(s){sekme=s;document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('aktif',b.dataset.s===s));
 ['kayit','kontrol','ayarlar'].forEach(x=>goster('s_'+x,x===s));
 if(s==='kontrol')oturumlariYukle(); if(s==='ayarlar')ayarFormKur();}

// ---------------- KAYIT formu
function mod(){const r=document.querySelector('input[name=mod]:checked');return r?r.value:'kesif';}
function seciliOturum(){return OT.find(x=>x.id===$('t_oturum').value);}
function aktifKosul(){if(mod()==='tekli'&&$('t_oturum').value){const o=seciliOturum();return o?o.kosul:'';}
 const r=document.querySelector('input[name=kosul]:checked');return r?r.value:'';}
function listeKur(){const d=$('liste');d.innerHTML='';let liste=[];
 if(mod()==='tekli'&&$('t_oturum').value){const o=seciliOturum();liste=o?o.liste:[];}
 else{const k=AY.kosullar.find(x=>x.ad===aktifKosul());liste=k?k.liste:[];}
 liste.forEach(m=>{d.insertAdjacentHTML('beforeend',`<label><input type="checkbox" class="kl"> ${esc(m)}</label>`);});
 goster('kosulK',!(mod()==='tekli'&&$('t_oturum').value));}
function kayitFormKur(){const a=AY.degerler;
 const k=$('kosullar');k.innerHTML='';
 AY.kosullar.forEach((x,i)=>k.insertAdjacentHTML('beforeend',`<label class="radyo"><input type="radio" name="kosul" value="${esc(x.ad)}" ${i===0?'checked':''}> ${esc(x.baslik)}</label>`));
 document.querySelectorAll('input[name=kosul]').forEach(r=>r.onchange=listeKur);
 $('k_lo').value=a.kesif_lo;$('k_hi').value=a.kesif_hi;$('k_adim').value=a.kesif_adim_khz;$('k_tekrar').value=a.tekrar;
 const dg=$('d_gorev'),eskiD=dg.value;dg.innerHTML='';
 AY.gorevler.filter(g=>g.acik&&g.kapali).forEach(g=>dg.insertAdjacentHTML('beforeend',`<option value="${esc(g.ad)}">${esc(g.baslik)} (${esc(g.ad)})</option>`));
 dg.value=eskiD||'kamera_arka'; if(!dg.value&&dg.options.length)dg.selectedIndex=0;
 const tg=$('t_gorev'),eskiT=tg.value;tg.innerHTML='';
 AY.gorevler.forEach(g=>tg.insertAdjacentHTML('beforeend',`<option value="${esc(g.ad)}">${esc(g.baslik)} (${esc(g.ad)})</option>`));
 tg.insertAdjacentHTML('beforeend','<option value="_serbest">serbest (yeni ad yaz)</option>');
 tg.value=eskiT||'kamera_arka'; if(!tg.value)tg.selectedIndex=0;
 if(!$('d_lo').value){$('d_lo').value='424.0';$('d_hi').value='425.2';$('d_hedef').value='424.780';}
 if(!$('t_lo').value){$('t_lo').value='424.0';$('t_hi').value='425.2';$('t_hedef').value='424.780';$('t_tekrar').value='1';}
 $('d_adim').value=a.dogrula_adim_khz;$('d_tekrar').value=a.dogrula_tekrar;
 if(!$('t_adim').value)$('t_adim').value=a.dogrula_adim_khz;
 if(!$('cihaz').value)$('cihaz').value=ls('gs_cihaz')||'';
 listeKur();modDegisti();}
function modDegisti(){const m=mod();goster('f_kesif',m==='kesif');goster('f_dogrula',m==='dogrula');goster('f_tekli',m==='tekli');
 goster('t_serbestK',$('t_gorev').value==='_serbest');listeKur();bilgiGuncelle();}
document.querySelectorAll('input[name=mod]').forEach(r=>r.onchange=modDegisti);
$('t_gorev').onchange=modDegisti;
$('t_oturum').onchange=()=>{const o=seciliOturum();
 if(o&&o.aralik){const m=o.aralik.match(/^([\d.]+)M:([\d.]+)M:([\d.]+)([kM])$/);
  if(m){$('t_lo').value=m[1];$('t_hi').value=m[2];$('t_adim').value=m[4]==='M'?parseFloat(m[3])*1000:m[3];}}
 listeKur();bilgiGuncelle();};
['k_lo','k_hi','k_adim','d_lo','d_hi','d_adim','d_hedef','t_lo','t_hi','t_adim','t_hedef'].forEach(i=>$(i).addEventListener('input',bilgiGuncelle));
$('cihaz').addEventListener('change',()=>ls('gs_cihaz',$('cihaz').value));
function dcMetni(lo,hi,adim,hedef){lo=parseFloat(lo);hi=parseFloat(hi);adim=parseFloat(adim);hedef=parseFloat(hedef);
 if(!(hi>lo)||!(adim>0))return 'Aralık geçersiz.';
 let t=`${Math.round((hi-lo)*1000/adim)} kutu (istenen adım ${adim} kHz; rtl_power daha ince seçebilir).`;
 if(hi-lo<=2.0){const c=(lo+hi)/2;t+=` Tek hop: merkez ${c.toFixed(3)} MHz, RTL-SDR'nin DC sivrisi burada çıkar.`;
  if(hedef>0){if(hedef<lo||hedef>hi)t+=' ⚠ Hedef aralığın dışında.';
   else{const d=Math.abs(hedef-c)*1000;t+=d<Math.max(40,4*adim)?` ⚠ Hedef merkeze ${d.toFixed(0)} kHz: DC sivrisine çok yakın, "Aralığı hedefe göre kur"a bas.`:` Hedef merkezden ${d.toFixed(0)} kHz uzakta ✓`;}}}
 else t+=" Çok hop'lu tarama: hop kenarları ve boşluklar KONTROL sekmesinde görünür.";
 return t;}
function bilgiGuncelle(){$('k_bilgi').textContent=dcMetni(deger('k_lo'),deger('k_hi'),deger('k_adim'),NaN);
 $('d_bilgi').textContent=dcMetni(deger('d_lo'),deger('d_hi'),deger('d_adim'),deger('d_hedef'));
 let t=dcMetni(deger('t_lo'),deger('t_hi'),deger('t_adim'),deger('t_hedef'));const o=seciliOturum();
 if(o){t+=(o.aralik===`${deger('t_lo')}M:${deger('t_hi')}M:${deger('t_adim')}k`&&(o.mod==='kesif'||o.mod==='dogrula'))
  ?' Aralık oturumunkiyle aynı: kayıtlar oturumun ana grubuna yeni tekrar numarasıyla eklenir.'
  :' Aralık oturumunkinden farklı: kayıtlar o oturumun tekli/ klasörüne eklenir.';}
 $('t_bilgi').textContent=t;}
function hedefle(p){const h=parseFloat(deger(p+'_hedef'));if(!(h>24)){hataGoster('Önce hedef MHz yaz.');return;}
 $(p+'_lo').value=(h-0.5).toFixed(3);$(p+'_hi').value=(h+0.8).toFixed(3);hataGoster('');bilgiGuncelle();}
$('d_hedefle').onclick=()=>hedefle('d');$('t_hedefle').onclick=()=>hedefle('t');
function formVerisi(){const hepsi=[...document.querySelectorAll('.kl')].every(c=>c.checked);
 return {mod:mod(),kosul:aktifKosul(),cihaz:$('cihaz').value,liste_tamam:hepsi,
  kesif_lo:deger('k_lo'),kesif_hi:deger('k_hi'),kesif_adim:deger('k_adim'),kesif_tekrar:deger('k_tekrar'),
  dogrula_gorev:$('d_gorev').value,dogrula_lo:deger('d_lo'),dogrula_hi:deger('d_hi'),dogrula_adim:deger('d_adim'),dogrula_tekrar:deger('d_tekrar'),
  tekli_oturum:$('t_oturum').value,tekli_gorev:$('t_gorev').value,tekli_serbest:$('t_serbest').value.trim(),tekli_etiket:$('t_etiket').value,
  tekli_lo:deger('t_lo'),tekli_hi:deger('t_hi'),tekli_adim:deger('t_adim'),tekli_tekrar:deger('t_tekrar'),tekli_yonerge:$('t_yonerge').value};}
$('btnOlc').onclick=()=>post('/api/olc',formVerisi()).then(yenile);
$('btnOlcDur').onclick=()=>post('/api/olc_durdur').then(yenile);
$('btnBaslat').onclick=async()=>{ls('gs_cihaz',$('cihaz').value);const j=await post('/api/baslat',formVerisi());if(j.ok){window.scrollTo(0,0);}yenile();};
$('btnHazir').onclick=()=>post('/api/komut',{komut:'hazir'}).then(yenile);
$('btnTekrar').onclick=()=>post('/api/komut',{komut:'tekrar_al'}).then(yenile);
$('btnAtla').onclick=()=>post('/api/komut',{komut:'atla'}).then(yenile);
$('btnBitir').onclick=()=>{if(confirm('Oturum bitirilsin mi? Kalan adımlar sonra "Devam" ile alınabilir.'))post('/api/komut',{komut:'bitir'}).then(yenile);};
$('btnYeni').onclick=()=>post('/api/komut',{komut:'yeni'}).then(()=>{oturumlariYukle();yenile();});
$('btnKontrolAc').onclick=()=>{if(S&&S.oturum)kontrolHedef=S.oturum.id;sekmeAc('kontrol');};
function olcumCiz(){const o=S.olcum,e=$('olcumSonuc');$('btnOlc').disabled=!!S.olcum_calisiyor||S.durum!=='bos';goster('btnOlcDur',!!S.olcum_calisiyor);
 if(S.olcum_calisiyor){e.textContent='Ölçülüyor... (geniş aralıkta 1-2 dk sürebilir, telefona dokunma)';return;}
 if(!o){e.textContent=AY&&AY.degerler.sure_modu==='elle'?'Süre hesabı ELLE: ön ölçüm zorunlu değil.':'Henüz ölçülmedi. Başlamadan önce ölçmek zorunlu.';return;}
 if(!o.ok){e.textContent='Ölçüm başarısız: '+o.hata;return;}
 e.textContent=`Tarama süresi T = ${o.T} sn → -i ${o.integ} sn, kayıt ${o.sure} sn; ${o.adim} kayıt, toplam yaklaşık ${o.toplam_dk} dk. (${o.mod}, ${o.aralik})`;}
function yarimCiz(){const y=OT.filter(o=>o.v2&&o.eksik>0&&o.sim===(S?S.sim:false));const tb=$('yarim');tb.innerHTML='';
 y.forEach(o=>{const tr=document.createElement('tr');tr.innerHTML=`<td>${esc(o.ad)}</td><td>${esc(o.mod)}</td><td>${o.n_ok} OK, ${o.eksik} eksik</td><td></td>`;
  const b=document.createElement('button');b.className='kucuk';b.textContent='Devam';
  b.onclick=()=>{if(confirm(o.ad+' oturumunda '+o.eksik+' eksik kayıt alınsın mı? Koşullar ilk kayıttaki gibi olmalı.'))post('/api/devam',{oturum:o.id}).then(yenile);};
  tr.lastChild.appendChild(b);tb.appendChild(tr);});
 return y.length>0;}
function tabloCiz(){const tb=$('tbody');tb.innerHTML='';
 S.kayitlar.forEach(k=>{const tr=document.createElement('tr');[k.id,k.durum,k.ornek,k.tarama,k.kutu,k.not_].forEach((v,i)=>{const td=document.createElement('td');td.textContent=v==null?'':v;if(i===1)td.className=k.durum;tr.appendChild(td);});tb.appendChild(tr);});}
function durumCiz(){if(!S)return;$('bag').textContent='v'+S.surum;goster('simRozet',S.sim);
 const d=S.durum,calis=CALISIR.includes(d);
 goster('hazirlik',d==='bos');goster('calisma',calis);goster('bitti',d==='bitti'||d==='hata');
 goster('yarimK',d==='bos'&&yarimCiz());olcumCiz();
 const u=$('uyari'),m=(d==='hata'?'':S.mesaj)||S.ayar_uyari;u.textContent=m||'';u.classList.toggle('gizli',!m);
 goster('kayitKart',S.kayitlar.length>0&&d!=='bos');tabloCiz();
 if(S.adim&&calis){$('ilerleme').textContent=`${S.oturum?S.oturum.ad:''} | tamamlanan ${S.tamam}/${S.n_toplam} (kuyrukta ${S.kuyruk}) | ${S.adim.id}`+(S.adim.deneme>1?` | deneme ${S.adim.deneme}`:'')+(S.adim.tekrar_kaydi?' | YENİDEN ALINIYOR':'');
  $('genel').style.width=(S.n_toplam?100*S.tamam/S.n_toplam:0)+'%';
  $('baslik').textContent=S.adim.baslik;$('yonerge').textContent=S.adim.yonerge;$('etiket').textContent=ETIKET[d]||'';
  $('sayac').textContent=(d==='bekle'||d==='kontrol')?'':Math.ceil(S.kalan)+' sn';
  $('cubuk').style.width=(S.toplam>0?100*(1-S.kalan/S.toplam):0)+'%';
  $('btnHazir').disabled=d!=='bekle';$('btnTekrar').disabled=!(d==='bekle'&&S.tekrar_alinabilir);
  $('btnAtla').disabled=!['bekle','kayit','geri_sayim','dinlen'].includes(d);
  $('adimBilgi').textContent=`Dosya: ${S.adim.dosya} | aralık ${S.adim.aralik} | kayıt ${S.adim.sure} sn. Kayıt sırasında telefona ve antene dokunma.`;}
 if(d==='bitti'||d==='hata'){const ot=S.oturum||{};
  $('ozet').innerHTML=(d==='hata'?`<div class="hata">${esc(S.mesaj)}</div>`:'')+`<p>Oturum: <b>${esc(ot.ad||'')}</b><br>Bu çalıştırmada geçerli: ${S.tamam}/${S.n_toplam}. `+
   (S.eksik>0?`Oturumda <b>${S.eksik} eksik</b> kayıt var: KAYIT sekmesindeki "Yarım kalan oturumlar"dan Devam ile tamamla.`:'Oturumda eksik yok.')+`</p>`;
  $('zipLink').href='/api/indir?oturum='+encodeURIComponent(ot.id||'');}
 if(sonDurum!==null&&sonDurum!==d&&(d==='bitti'||d==='hata'||d==='bos'))oturumlariYukle();sonDurum=d;}
async function yenile(){try{const r=await fetch('/api/durum',{cache:'no-store'});S=await r.json();durumCiz();}catch(e){$('bag').textContent='bağlantı yok';}}

// ---------------- KONTROL
async function oturumlariYukle(){const j=await getJ('/api/oturumlar');if(!j.oturumlar)return;OT=j.oturumlar;
 const os=$('o_sec'),eski=kontrolHedef||os.value;os.innerHTML='';
 OT.forEach(o=>os.insertAdjacentHTML('beforeend',`<option value="${esc(o.id)}">${esc(o.ad)}  [${esc(o.mod)}${o.v2?'':', eski sürüm'}] ${o.n_ok}/${o.n_kayit} OK${o.eksik?', '+o.eksik+' eksik':''}</option>`));
 if(eski&&OT.some(o=>o.id===eski))os.value=eski;kontrolHedef='';
 const ts=$('t_oturum'),eskiT=ts.value;ts.innerHTML='<option value="">Yeni klasör (yeni oturum)</option>';
 OT.filter(o=>o.v2&&o.sim===(S?S.sim:false)).forEach(o=>ts.insertAdjacentHTML('beforeend',`<option value="${esc(o.id)}">${esc(o.ad)} (${esc(o.aralik)})</option>`));
 if(OT.some(o=>o.id===eskiT))ts.value=eskiT;
 if(S)durumCiz();if(AY)listeKur();bilgiGuncelle();if(sekme==='kontrol')kontrolOturum();}
$('o_yenile').onclick=oturumlariYukle;$('o_sec').onchange=kontrolOturum;
async function kontrolOturum(){const id=$('o_sec').value;if(!id){$('o_kayitlar').innerHTML='';$('o_ozet').textContent='Henüz oturum yok.';return;}
 const j=await getJ('/api/oturum?id='+encodeURIComponent(id));if(j.hata)return;KO=j;
 const o=OT.find(x=>x.id===id)||{};$('o_zip').href='/api/indir?oturum='+encodeURIComponent(id);
 $('o_ozet').textContent=`${o.zaman||''} | koşul ${o.kosul||'-'} | cihaz ${o.cihaz||'-'} | ana aralık ${o.aralik||'-'} | ${j.kayitlar.length} kayıt`;
 const tb=$('o_kayitlar');tb.innerHTML='';
 j.kayitlar.forEach(k=>{const tr=document.createElement('tr');
  tr.innerHTML=`<td>${esc(k.dosya)}</td><td>${esc(k.grup)}</td><td class="${esc(k.durum)}">${esc(k.durum)}</td><td>${esc(k.ornek)}</td><td>${esc(k.tarama)}</td><td>${esc(k.kutu_khz)}</td><td></td>`;
  const b=document.createElement('button');b.className='kucuk';b.textContent='Göster';b.onclick=()=>kayitGoster(k.dosya);tr.lastChild.appendChild(b);tb.appendChild(tr);});
 const gruplar=[...new Set(j.kayitlar.filter(k=>k.durum!=='GECERSIZ').map(k=>k.grup))];
 ['c_a','c_b'].forEach(s=>{const e=$(s),v=e.value;e.innerHTML='';gruplar.forEach(g=>e.insertAdjacentHTML('beforeend',`<option>${esc(g)}</option>`));if(gruplar.includes(v))e.value=v;});
 if(!gruplar.includes($('c_a').dataset.secildi||'')){const ka=gruplar.find(g=>g.includes('kamera')&&!g.includes(':kapali'));const kb=gruplar.find(g=>g.endsWith('/bosta'))||gruplar.find(g=>g.includes(':kapali'));
  if(ka)$('c_a').value=ka;if(kb)$('c_b').value=kb;}}
$('c_a').onchange=()=>{$('c_a').dataset.secildi=$('c_a').value;};
async function kayitGoster(dosya){const j=await getJ(`/api/kayit?oturum=${encodeURIComponent($('o_sec').value)}&dosya=${encodeURIComponent(dosya)}`);if(j.hata)return;
 G.seriler=[{ad:dosya,renk:'#2563eb',x:j.x,y:j.y,lo:j.ymin,hi:j.ymax}];G.baslik=`${dosya} (${j.grup}, ${j.durum}): ortalama ve tarama min/max bandı`;
 $('g_meta').textContent=`${j.tarama} tarama/blok, örnek/kutu ${j.ornek}, gerçek kutu ${j.kutu_khz} kHz, ${j.hop} hop`+(j.tek_hop?`, tek hop merkezi (DC) ${j.merkez} MHz`:'')+
  (j.bosluklar.length?`. Ölçülmeyen hop boşlukları: `+j.bosluklar.slice(0,12).map(b=>`${b[0]}-${b[1]}`).join(', ')+(j.bosluklar.length>12?' ...':''):'. Hop boşluğu yok.');
 grafikCiz();$('grafik').scrollIntoView({block:'nearest'});}
function niceAdim(r,n){const h=r/n,u=Math.pow(10,Math.floor(Math.log10(h))),k=h/u;return(k<1.5?1:k<3.5?2:k<7.5?5:10)*u;}
function parcala(s,x0,x1){const st=[];for(let i=1;i<s.x.length;i++)st.push(s.x[i]-s.x[i-1]);st.sort((a,b)=>a-b);const med=st.length?st[Math.floor(st.length/2)]:0;
 const out=[];let cur=[],prev=-1;
 for(let i=0;i<s.x.length;i++){const v=s.y[i];if(s.x[i]<x0||s.x[i]>x1||v==null){if(cur.length)out.push(cur);cur=[];prev=-1;continue;}
  if(prev>=0&&med>0&&s.x[i]-s.x[prev]>2.5*med){out.push(cur);cur=[];}cur.push(i);prev=i;}
 if(cur.length)out.push(cur);return out;}
function grafikCiz(){const cv=$('grafik');if(!cv||cv.offsetParent===null)return;
 const dpr=window.devicePixelRatio||1,W=cv.clientWidth,H=cv.clientHeight;cv.width=Math.round(W*dpr);cv.height=Math.round(H*dpr);
 const c=cv.getContext('2d');c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,W,H);c.font='12px system-ui,sans-serif';
 $('g_baslik').textContent=G.baslik||'';const ser=G.seriler;cv._m=null;
 if(!ser.length){c.fillStyle='#52606d';c.fillText('Tablodan bir kaydı "Göster" ile aç ya da iki grubu karşılaştır.',14,24);return;}
 let x0=Infinity,x1=-Infinity;ser.forEach(s=>s.x.forEach(v=>{if(v<x0)x0=v;if(v>x1)x1=v;}));
 if(G.gor){x0=G.gor[0];x1=G.gor[1];}if(!(x1>x0))x1=x0+0.001;
 let y0=Infinity,y1=-Infinity;ser.forEach(s=>s.x.forEach((v,i)=>{if(v<x0||v>x1)return;const q=[s.y[i]];if(s.lo)q.push(s.lo[i],s.hi[i]);q.forEach(z=>{if(z!=null){if(z<y0)y0=z;if(z>y1)y1=z;}});}));
 if(!isFinite(y0)){c.fillStyle='#52606d';c.fillText('Bu görünümde veri yok.',14,24);return;}
 const pad=Math.max(0.5,(y1-y0)*0.08);y0-=pad;y1+=pad;
 const L=54,R=12,T=22,B=30,pw=W-L-R,ph=H-T-B,X=v=>L+(v-x0)/(x1-x0)*pw,Y=v=>T+(y1-v)/(y1-y0)*ph;
 c.strokeStyle='#e4e7eb';c.fillStyle='#52606d';c.lineWidth=1;
 const dx=niceAdim(x1-x0,6),dec=dx>=1?0:dx>=0.1?1:dx>=0.01?2:3;
 for(let v=Math.ceil(x0/dx)*dx;v<=x1+1e-9;v+=dx){const p=X(v);c.beginPath();c.moveTo(p,T);c.lineTo(p,T+ph);c.stroke();const t=v.toFixed(dec);c.fillText(t,p-c.measureText(t).width/2,H-10);}
 const dy=niceAdim(y1-y0,5);for(let v=Math.ceil(y0/dy)*dy;v<=y1;v+=dy){const p=Y(v);c.beginPath();c.moveTo(L,p);c.lineTo(L+pw,p);c.stroke();c.fillText(v.toFixed(dy>=1?0:1),6,p+4);}
 c.fillText('dB',6,14);c.fillText('MHz',W-36,H-10);
 c.save();c.beginPath();c.rect(L,T,pw,ph);c.clip();
 ser.forEach(s=>{const ps=parcala(s,x0,x1);
  if(s.lo){c.fillStyle=s.renk+'2e';ps.forEach(p=>{if(p.length<2)return;c.beginPath();p.forEach((i,k)=>{k?c.lineTo(X(s.x[i]),Y(s.hi[i])):c.moveTo(X(s.x[i]),Y(s.hi[i]));});
   for(let k=p.length-1;k>=0;k--){const i=p[k];c.lineTo(X(s.x[i]),Y(s.lo[i]));}c.closePath();c.fill();});}
  c.strokeStyle=s.renk;c.fillStyle=s.renk;c.lineWidth=1.6;
  ps.forEach(p=>{if(p.length===1){c.beginPath();c.arc(X(s.x[p[0]]),Y(s.y[p[0]]),2,0,7);c.fill();return;}
   c.beginPath();p.forEach((i,k)=>{k?c.lineTo(X(s.x[i]),Y(s.y[i])):c.moveTo(X(s.x[i]),Y(s.y[i]));});c.stroke();});});
 if(G.isaret!=null&&G.isaret>=x0&&G.isaret<=x1){c.strokeStyle='#b91c1c';c.setLineDash([5,4]);c.beginPath();c.moveTo(X(G.isaret),T);c.lineTo(X(G.isaret),T+ph);c.stroke();c.setLineDash([]);}
 c.restore();
 let lx=L+4;ser.forEach(s=>{c.fillStyle=s.renk;c.fillRect(lx,8,14,3);c.fillStyle='#1c1f24';const t=s.ad.length>48?s.ad.slice(0,46)+'…':s.ad;c.fillText(t,lx+18,13);lx+=c.measureText(t).width+30;});
 cv._m={x0,x1,L,pw};}
function yakin(a,f){if(!a.length)return -1;let lo=0,hi=a.length-1;while(hi-lo>1){const m=(lo+hi)>>1;if(a[m]<f)lo=m;else hi=m;}return Math.abs(a[lo]-f)<=Math.abs(a[hi]-f)?lo:hi;}
function grafikFrek(e){const cv=$('grafik'),m=cv._m;if(!m)return null;const r=cv.getBoundingClientRect();const f=m.x0+(e.clientX-r.left-m.L)/m.pw*(m.x1-m.x0);return(f<m.x0||f>m.x1)?null:f;}
$('grafik').addEventListener('pointermove',e=>{const f=grafikFrek(e);if(f==null)return;
 $('g_okuma').textContent=`${f.toFixed(4)} MHz   `+G.seriler.map(s=>{const i=yakin(s.x,f);return i<0?'':`${s.ad.split('/').pop()}: ${s.y[i]==null?'—':s.y[i].toFixed(2)+' dB'} @${s.x[i].toFixed(4)}`;}).join('   ');});
$('grafik').addEventListener('pointerdown',e=>{const f=grafikFrek(e);if(f==null)return;const v=f.toFixed(3);$('q_mhz').value=v;$('c_hedef').value=v;G.isaret=f;grafikCiz();});
window.addEventListener('resize',grafikCiz);
$('g_uygula').onclick=()=>{const a=parseFloat(deger('g_lo')),b=parseFloat(deger('g_hi'));if(b>a){G.gor=[a,b];grafikCiz();}else hataGoster('Görünüm: alt < üst olmalı.');};
$('g_tum').onclick=()=>{G.gor=null;grafikCiz();};
$('g_isaret').onclick=()=>{if(G.isaret!=null){G.gor=[G.isaret-1,G.isaret+1];$('g_lo').value=G.gor[0].toFixed(3);$('g_hi').value=G.gor[1].toFixed(3);grafikCiz();}};
$('q_btn').onclick=async()=>{const id=$('o_sec').value,m=deger('q_mhz');if(!id||!m){hataGoster('Oturum ve MHz seç.');return;}
 const j=await getJ(`/api/frekans?oturum=${encodeURIComponent(id)}&mhz=${encodeURIComponent(m)}`);if(j.hata)return;
 G.isaret=j.mhz;grafikCiz();
 let h=`<h3>${j.mhz} MHz: grup özetleri (geçersizler hariç)</h3><div class="tablo"><table><thead><tr><th>Grup</th><th>n</th><th>ort dB</th><th>min</th><th>max</th></tr></thead><tbody>`+
  j.gruplar.map(g=>`<tr><td>${esc(g.grup)}</td><td>${g.n}</td><td><b>${g.ort}</b></td><td>${g.min}</td><td>${g.max}</td></tr>`).join('')+'</tbody></table></div>';
 h+=`<h3>Kayıt kayıt</h3><div class="tablo"><table><thead><tr><th>Dosya</th><th>Grup</th><th>Durum</th><th>dB</th><th>kutu MHz</th><th>kutu kHz</th><th>not</th></tr></thead><tbody>`+
  j.kayitlar.map(k=>`<tr><td>${esc(k.dosya)}</td><td>${esc(k.grup)}</td><td class="${esc(k.durum)}">${esc(k.durum)}</td><td>${k.deger==null?'—':k.deger}</td><td>${esc(k.kutu)}</td><td>${k.kutu_khz==null?'':k.kutu_khz}</td><td>${esc(k.not_)}</td></tr>`).join('')+'</tbody></table></div>';
 $('q_sonuc').innerHTML=h;};
async function karsilastir(){const id=$('o_sec').value;if(!id){hataGoster('Oturum seç.');return;}
 const j=await post('/api/karsilastir',{oturum:id,a:$('c_a').value,b:$('c_b').value,hedef:deger('c_hedef'),lo:deger('c_lo'),hi:deger('c_hi')});if(j.hata)return;
 G.seriler=[{ad:'A '+j.a+' ('+j.n_a+')',renk:'#ea580c',x:j.x,y:j.ya},{ad:'B '+j.b+' ('+j.n_b+')',renk:'#2563eb',x:j.x,y:j.yb}];
 G.baslik=`Grup ortalamaları: A ${j.a} - B ${j.b}`;$('g_meta').textContent='';
 let h='';if(j.hedef){const t=j.hedef;G.isaret=t.mhz;G.gor=[t.mhz-1,t.mhz+1];
  h+=`<div class="karar ${t.sinif}"><b>${t.mhz} MHz: ${esc(t.karar)}</b></div>`;
  if(t.ma!=null)h+=`<p>A ort ${t.ma} dB, B ort ${t.mb} dB → fark ${t.fark} dB. Yerel taban farkı (±10 MHz medyan) ${t.taban} dB → bu frekansa özgü net fark <b>${t.net} dB</b>. En kötü ayrışma ${t.ayrisma} dB (pozitif artışta / negatif azalışta ayrışıyor demek). Kutu ${t.kutu_khz} kHz.</p>`;
  t.uyarilar.forEach(u=>h+=`<div class="uyari">${esc(u)}</div>`);
  h+='<div class="tablo"><table><thead><tr><th>Grup</th><th>Dosya</th><th>dB</th><th>kutu MHz</th></tr></thead><tbody>'+t.kayitlar.map(k=>`<tr><td>${k.grup}</td><td>${esc(k.dosya)}</td><td>${k.deger==null?'—':k.deger}</td><td>${esc(k.kutu)}</td></tr>`).join('')+'</tbody></table></div>';}
 else G.gor=null;
 h+=`<p>Pencerenin tamamında medyan fark ${j.medyan} dB (A: ${j.n_a} kayıt, B: ${j.n_b} kayıt). Net fark = fark − ±10 MHz yerel medyan; yalnızca bütün tekrarları ayrışan kutular listelenir. Frekansa tıkla: hedef olur.</p>`;
 const lst=(b,l)=>`<h3>${b}</h3>`+(l.length?'<div class="tablo"><table><thead><tr><th>MHz</th><th>fark dB</th><th>net dB</th><th>en kötü ayrışma</th></tr></thead><tbody>'+l.map(x=>`<tr><td><a class="mhz" data-mhz="${x.mhz}">${x.mhz}</a></td><td>${x.fark}</td><td><b>${x.net}</b></td><td>${x.ayrisma}</td></tr>`).join('')+'</tbody></table></div>':'<small>yok</small>');
 h+=lst('En büyük artışlar (A > B)',j.artis)+lst('En büyük azalışlar (A < B)',j.azalis);
 $('c_sonuc').innerHTML=h;document.querySelectorAll('#c_sonuc a.mhz').forEach(a=>a.onclick=()=>{$('c_hedef').value=a.dataset.mhz;$('q_mhz').value=a.dataset.mhz;karsilastir();});
 grafikCiz();}
$('c_btn').onclick=karsilastir;

// ---------------- AYARLAR
function ayarFormKur(){if(!AY)return;const f=$('ayarForm');f.innerHTML='';$('ayarDosya').textContent='Dosya: '+AY.dosya;
 AY.alanlar.forEach(([grup,alanlar])=>{let h=`<h3>${esc(grup)}</h3><div class="izgara">`;
  alanlar.forEach(([k,et,tur,mn,mx,yard])=>{const v=AY.degerler[k];let inp;
   if(tur==='bool')inp=`<input type="checkbox" id="a_${k}" ${v?'checked':''}>`;
   else if(tur==='secim')inp=`<select id="a_${k}">${mn.map(o=>`<option ${o===v?'selected':''}>${esc(o)}</option>`).join('')}</select>`;
   else inp=`<input id="a_${k}" value="${esc(v)}" style="width:${tur==='yol'||tur==='arg'?'16em':'7em'}">`;
   h+=`<label class="ayar"><span>${esc(et)}</span>${inp}<small>${esc(yard)}${mn!=null&&tur!=='secim'?` (${mn}–${mx})`:''}</small></label>`;});
  f.insertAdjacentHTML('beforeend',h+'</div>');});
 $('gorevMetni').value=AY.gorev_metni;$('kosulMetni').value=AY.kosul_metni;}
$('ayarKaydet').onclick=async()=>{const g={gorev_metni:$('gorevMetni').value,kosul_metni:$('kosulMetni').value};
 AY.alanlar.forEach(([_,al])=>al.forEach(([k,et,tur])=>{const e=$('a_'+k);g[k]=tur==='bool'?e.checked:e.value;}));
 const j=await post('/api/ayarlar',g);if(j.hata){$('ayarDurum').textContent='Kaydedilmedi: '+j.hata;return;}
 AY=j;ayarFormKur();kayitFormKur();$('ayarDurum').textContent='Kaydedildi ('+new Date().toLocaleTimeString()+'). Ön ölçümü yeniden yap: alıcı ayarı değiştiyse eski ölçüm geçmez.';};
$('ayarVarsayilan').onclick=async()=>{if(!confirm('Bütün ayarlar, görevler ve koşullar varsayılana dönsün mü?'))return;
 const j=await post('/api/ayarlar_varsayilan');if(!j.hata){AY=j;ayarFormKur();kayitFormKur();$('ayarDurum').textContent='Varsayılanlar yüklendi ve kaydedildi.';}};

(async()=>{AY=await getJ('/api/ayarlar');await yenile();await oturumlariYukle();kayitFormKur();setInterval(yenile,1000);})();
</script></body></html>
"""


class Isleyici(BaseHTTPRequestHandler):
    motor = None
    ag = False

    def log_message(self, *a):
        pass

    def _gonder(self, kod, tur, veri, ek=None):
        self.send_response(kod)
        self.send_header("Content-Type", tur)
        self.send_header("Content-Length", str(len(veri)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (ek or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(veri)

    def _json(self, obj, kod=200):
        self._gonder(kod, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode())

    def _host_ok(self):
        if self.ag:
            return True
        h = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        return h in ("localhost", "127.0.0.1", "[::1]")

    def _calistir(self, is_):
        try:
            sonuc = is_()
            if isinstance(sonuc, tuple):
                veri, ad = sonuc
                return self._gonder(200, "application/zip", veri,
                                    {"Content-Disposition": f'attachment; filename="{ad}"'})
            return self._json(sonuc)
        except Hata as e:
            return self._json(dict(hata=str(e)), 400)
        except Exception as e:
            return self._json(dict(hata=f"Beklenmeyen hata: {type(e).__name__}: {e}"), 500)

    def do_GET(self):
        if not self._host_ok():
            return self._json(dict(hata="host"), 403)
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        m = self.motor
        if u.path in ("/", "/index.html"):
            return self._gonder(200, "text/html; charset=utf-8", SAYFA.encode())
        yollar = {
            "/api/durum": m.snapshot,
            "/api/ayarlar": m.ayar_paketi,
            "/api/oturumlar": lambda: dict(oturumlar=m.oturumlari_listele()),
            "/api/oturum": lambda: m.oturum_detay(q.get("id", "")),
            "/api/kayit": lambda: m.kayit_spektrum(q.get("oturum", ""), q.get("dosya", "")),
            "/api/frekans": lambda: m.frekans_sorgu(q.get("oturum", ""), q.get("mhz", "")),
            "/api/indir": lambda: m.zip_bayt(q.get("oturum", "")),
        }
        if u.path in yollar:
            return self._calistir(yollar[u.path])
        self._json(dict(hata="yok"), 404)

    def do_POST(self):
        if not self._host_ok() or self.headers.get("X-GS") != "1":
            return self._json(dict(hata="yetkisiz istek"), 403)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            g = json.loads(self.rfile.read(min(n, 500000)) or b"{}")
            if not isinstance(g, dict):
                raise ValueError
        except (ValueError, json.JSONDecodeError):
            return self._json(dict(hata="geçersiz istek"), 400)
        m = self.motor
        yollar = {
            "/api/olc": lambda: m.olc(g),
            "/api/olc_durdur": m.olcum_durdur,
            "/api/baslat": lambda: m.baslat(g),
            "/api/devam": lambda: m.devam(g),
            "/api/karsilastir": lambda: m.karsilastir(g),
            "/api/ayarlar": lambda: m.ayar_kaydet(g),
            "/api/ayarlar_varsayilan": m.ayar_varsayilan,
        }
        if self.path == "/api/komut":
            k = g.get("komut")
            if k not in ("hazir", "atla", "bitir", "yeni", "tekrar_al"):
                return self._json(dict(hata="bilinmeyen komut"), 400)
            return self._calistir(lambda: m.komut_ver(k))
        if self.path in yollar:
            return self._calistir(yollar[self.path])
        self._json(dict(hata="yok"), 404)


def main():
    p = argparse.ArgumentParser(description="GameStone EM kayıt ve kontrol aracı (ayarlar arayüzdeki AYARLAR sekmesinde)")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--ag", action="store_true", help="aynı ağdaki diğer cihazlardan da erişime aç")
    p.add_argument("--ac", action="store_true", help="tarayıcıyı otomatik aç")
    p.add_argument("--cikti", default=".", help="oturumlar/ klasörünün ve ayar dosyasının yeri")
    p.add_argument("--simulate", action="store_true", help="rtl_power yerine SAHTE veri (yalnızca deneme)")
    p.add_argument("--hizli", action="store_true", help="--simulate ile süreleri kısalt")
    p.add_argument("--sim-bozuk", dest="sim_bozuk", type=int, default=0,
                   help="--simulate: >0 ise bazı ilk denemeler geçersiz üretilir (99: hepsi)")
    a = p.parse_args()
    if a.hizli and not a.simulate:
        p.error("--hizli yalnızca --simulate ile kullanılır")
    os.makedirs(a.cikti, exist_ok=True)
    motor = Motor(a)
    Isleyici.motor = motor
    Isleyici.ag = a.ag
    try:
        sunucu = ThreadingHTTPServer(("0.0.0.0" if a.ag else "127.0.0.1", a.port), Isleyici)
    except OSError as e:
        raise SystemExit(f"Port {a.port} açılamadı ({e}). Başka bir kopya çalışıyor olabilir; --port 8081 dene.")
    adres = f"http://localhost:{a.port}"
    print(f"GameStone EM Kayıt Aracı v{SURUM} {'[SİMÜLASYON - sahte veri]' if a.simulate else ''}")
    print(f"Tarayıcıda aç: {adres}")
    print(f"Kayıtlar: {motor.kok}")
    print(f"Ayarlar : {motor.ayar_yolu}")
    if motor.ayar_uyari:
        print("UYARI:", motor.ayar_uyari)
    if not a.simulate and not (shutil.which(motor.ayar["rtl_power_yolu"]) or os.path.isfile(motor.ayar["rtl_power_yolu"])):
        print("UYARI: rtl_power bulunamadı. Kurulum: sudo apt install rtl-sdr (ya da AYARLAR'da yolunu yaz).")
    if a.ag:
        print("Ağdan erişim AÇIK: aynı ağdaki herkes bu sayfaya girebilir; yalnızca güvendiğin ağda kullan.")
    print("Durdurmak için Ctrl+C.")
    if a.ac:
        import webbrowser
        webbrowser.open(adres)
    try:
        sunucu.serve_forever()
    except KeyboardInterrupt:
        print("\nKapatılıyor...")
    finally:
        motor.kapat()
        sunucu.server_close()


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as hata:
        import traceback
        traceback.print_exc()
        print(f"\nBeklenmeyen hata: {hata}")
        if os.name == "nt":
            input("Kapatmak için Enter'a bas...")
        sys.exit(1)
