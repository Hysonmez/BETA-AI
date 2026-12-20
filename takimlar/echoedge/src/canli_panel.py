"""T3-GEM-O1 SSH Canlı Ses V2 + IMU Eşzamanlı Çift Aşamalı Doğrulama Paneli.

Sıfır harici paketle SSH terminalinde (`sudo python3 src/canli_panel.py`) çalışır:
- 8 sınıflı V2 Ses modeli (`gemstone_audio_v2.onnx`, 3 sn pencere),
- 2 sınıflı IMU modeli (`SeismicNetTiny`, 225 Hz, 2 sn pencere),
- Eşzamanlı + paralel yürütme (`EszamanliMotor`),
- Aşama 1A (Ses V2) + Aşama 1B (IMU) -> Aşama 2 (Çift Aşamalı Doğrulama) görünümü.
"""

from __future__ import annotations

import argparse
import os
import re
import select
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.donanim import SIM_SENARYOLAR
from src.es_zamanli_motor import EszamanliMotor
from src.ses_onuc import hesapla_v2_insan_skoru

try:
    import termios
    import tty
except ImportError:  # Windows
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]


ANSI_RESET = "\033[0m"
ANSI_BOLD = "\033[1m"
ANSI_DIM = "\033[2m"
ANSI_RED = "\033[91m"
ANSI_GREEN = "\033[92m"
ANSI_YELLOW = "\033[93m"
ANSI_BLUE = "\033[94m"
ANSI_MAGENTA = "\033[95m"
ANSI_CYAN = "\033[96m"
ANSI_BG_RED = "\033[41;97m"
ANSI_BG_YELLOW = "\033[43;30m"
ANSI_BG_GREEN = "\033[42;30m"
ANSI_BG_CYAN = "\033[46;30m"

_ANSI_RE = re.compile(r"\033\[[0-9;]*m")
_BLOKLAR = " ▁▂▃▄▅▆▇█"


def _gorunen_uzunluk(metin: str) -> int:
    return len(_ANSI_RE.sub("", metin))


def _pad_satir(metin: str, genislik: int) -> str:
    vis = _gorunen_uzunluk(metin)
    if vis < genislik:
        return metin + " " * (genislik - vis)
    return metin


def _yatay_bar(oran: float, genislik: int = 20, renk: str = ANSI_GREEN) -> str:
    r = max(0.0, min(1.0, float(oran)))
    dolu = int(round(r * genislik))
    bos = max(0, genislik - dolu)
    return f"{renk}{'█' * dolu}{ANSI_DIM}{'░' * bos}{ANSI_RESET}"


def _cok_satirli_grafik(
    degerler: List[float],
    sutun: int,
    satir: int,
    olcek_max: float,
    renk: str,
) -> List[str]:
    """Son `sutun` değeri `satir` yüksekliğinde Unicode blok grafik olarak çizer."""
    if sutun <= 0 or satir <= 0:
        return []
    seri = list(degerler[-sutun:])
    if len(seri) < sutun:
        seri = [0.0] * (sutun - len(seri)) + seri
    tepe = max(float(olcek_max), 1e-6)
    normlar = [max(0.0, min(1.0, float(v) / tepe)) for v in seri]

    cikti: List[str] = []
    for r in range(satir - 1, -1, -1):
        alt = r / float(satir)
        ust = (r + 1) / float(satir)
        parca: List[str] = []
        for v in normlar:
            if v >= ust:
                parca.append("█")
            elif v <= alt:
                parca.append(" ")
            else:
                kismi = (v - alt) / (ust - alt)
                idx = max(1, min(8, int(round(kismi * 8))))
                parca.append(_BLOKLAR[idx])
        cikti.append(f"{renk}{''.join(parca)}{ANSI_RESET}")
    return cikti


def _alarm_renk(oncelik: str) -> str:
    if oncelik == "KRITIK":
        return ANSI_BG_RED
    if oncelik == "YUKSEK":
        return ANSI_BG_YELLOW
    if oncelik == "ORTA":
        return ANSI_BG_CYAN
    return ANSI_BG_GREEN


def _asama_rozet(durum_str: str) -> str:
    if durum_str == "ONAYLANDI":
        return f"{ANSI_GREEN}{ANSI_BOLD}ONAYLANDI{ANSI_RESET}"
    if durum_str == "ADAY":
        return f"{ANSI_YELLOW}ADAY{ANSI_RESET}"
    if durum_str == "HAREKET_BLOK":
        return f"{ANSI_RED}HAREKET BLOK{ANSI_RESET}"
    if durum_str == "GURULTU_ELENDI":
        return f"{ANSI_CYAN}GÜRÜLTÜ ELENDİ{ANSI_RESET}"
    if durum_str == "SESSIZ":
        return f"{ANSI_DIM}SESSİZ{ANSI_RESET}"
    return f"{ANSI_DIM}YOK{ANSI_RESET}"


def panel_metni_olustur(durum: Dict[str, Any], genislik: int = 80, yukseklik: int = 24) -> str:
    """Tüm SSH TUI ekranını tek bir ANSI string olarak üretir (Saf V2 + Çift Aşamalı Doğrulama)."""
    w = max(76, int(genislik))
    ic_w = w - 4
    grafik_w = max(24, min(58, ic_w - 20))
    grafik_h = 3 if yukseklik < 30 else 4
    bar_w = max(10, min(22, ic_w - 48))

    def _prov_kisa(p: str) -> str:
        if "TIDL" in p:
            return "C7x"
        if "DEMO" in p:
            return "DEMO"
        return "CPU"

    ses_prov = _prov_kisa(str(durum.get("ses_provider", "")))
    imu_prov = _prov_kisa(str(durum.get("imu_provider", "")))
    kayit_etiket = f"{ANSI_RED}● KAYIT{ANSI_RESET}" if durum.get("kayit_acik") else f"{ANSI_DIM}○ KAYIT{ANSI_RESET}"
    senkron_ms = float(durum.get("senkron_fark_ms", 0.0))
    paralel_ms = float(durum.get("paralel_dongu_ms", 0.0))

    cizgi = "─" * (w - 2)
    satirlar: List[str] = []

    baslik = (
        f"{ANSI_BOLD}{ANSI_CYAN}T3-GEM-O1 ENKAZ DİNLEME DÜĞÜMÜ{ANSI_RESET}  "
        f"{durum.get('calisma_sn', 0.0):5.1f}s  "
        f"Δt:{senkron_ms:4.1f}ms  Par:{paralel_ms:4.1f}ms  "
        f"SES:{ses_prov}  IMU:{imu_prov}  {kayit_etiket}"
    )
    satirlar.append(f"┌{cizgi}┐")
    satirlar.append(_pad_satir(f"│ {baslik}", w - 1) + "│")
    satirlar.append(f"├{cizgi}┤")

    # 1. SES KANALI V2 (8 Sınıf)
    ses_ms = float(durum.get("ses_toplam_ms", 0.0))
    ses_rms_seri = list(durum.get("ses_rms_seri", []))
    ses_peak = max([0.05] + ses_rms_seri)
    kapi_durum = durum.get("kapi", {})
    ses_kapi_acik = bool(kapi_durum.get("ses_aktif", True))
    kalib_kalan = float(durum.get("kalib_kalan_sn", 0.0))
    if kalib_kalan > 0.0:
        ses_kapi_str = f"{ANSI_YELLOW}KALİBRE({kalib_kalan:.1f}s){ANSI_RESET}"
    elif ses_kapi_acik:
        ses_kapi_str = f"{ANSI_GREEN}AÇIK{ANSI_RESET}"
    else:
        ses_kapi_str = f"{ANSI_DIM}SESSİZ(>{float(kapi_durum.get('ses_esik_tepe', 0.0)):.3f}){ANSI_RESET}"

    ses_baslik = (
        f"{ANSI_BOLD}{ANSI_BLUE}[1] SES KANALI V2 (8 Sınıf · 16 kHz · 3sn){ANSI_RESET}  "
        f"{ses_ms:4.1f}ms ({ses_prov}:{durum.get('ses_model_ms', 0.0):4.1f}ms)  Kapı: {ses_kapi_str}"
    )
    satirlar.append(_pad_satir(f"│ {ses_baslik}", w - 1) + "│")

    ses_grafik = _cok_satirli_grafik(ses_rms_seri, sutun=grafik_w, satir=grafik_h, olcek_max=ses_peak, renk=ANSI_CYAN)
    for i, g_satir in enumerate(ses_grafik):
        etiket = f"Dalga  │{g_satir}│" if i == 0 else f"       │{g_satir}│"
        satirlar.append(_pad_satir(f"│ {etiket}", w - 1) + "│")

    ses_probs = list(durum.get("ses_ema_probs", [0.0] * 7 + [1.0]))
    if len(ses_probs) != 8:
        ses_probs = [0.0] * 7 + [1.0]
    ses_ham = list(durum.get("ses_ham_probs", ses_probs))
    if len(ses_ham) != 8:
        ses_ham = ses_probs

    v2_ema = hesapla_v2_insan_skoru(ses_probs)
    v2_ham = hesapla_v2_insan_skoru(ses_ham)
    p_insan_ema = float(durum.get("ses_insan_skoru", v2_ema["insan_skoru"]))
    p_insan_ham = float(v2_ham["insan_skoru"])
    ses_hits = durum.get("ses_ardisik_isabet", {})
    hit_n = int(ses_hits.get("insan_sesi", 0))
    hit_str = f" [{hit_n}x]" if hit_n > 0 else ""
    bg_eleme = f" {ANSI_CYAN}[BG BLOK]{ANSI_RESET}" if durum.get("ses_arkaplan_baskin", v2_ema["arkaplan_baskin"]) else ""
    ins_bar = _yatay_bar(p_insan_ema, genislik=bar_w, renk=ANSI_MAGENTA if p_insan_ema >= 0.58 else ANSI_GREEN)
    satirlar.append(
        _pad_satir(
            f"│   {ANSI_BOLD}INSAN_SKORU{ANSI_RESET} {ins_bar} EMA %{p_insan_ema*100:5.1f} (anlık %{p_insan_ham*100:4.1f}){hit_str}{bg_eleme}",
            w - 1,
        )
        + "│"
    )

    kisa_adlar = (
        ("help_sp", ANSI_MAGENTA),
        ("weak_voc", ANSI_MAGENTA),
        ("groaning", ANSI_YELLOW),
        ("screaming", ANSI_RED),
        ("crying", ANSI_YELLOW),
        ("breathing", ANSI_CYAN),
        ("non_help", ANSI_DIM),
        ("env_noise", ANSI_GREEN),
    )
    mini_w = max(6, min(11, (ic_w - 48) // 2))
    for r_i in range(4):
        i1, i2 = r_i * 2, r_i * 2 + 1
        a1, c1 = kisa_adlar[i1]
        a2, c2 = kisa_adlar[i2]
        b1 = _yatay_bar(float(ses_probs[i1]), genislik=mini_w, renk=c1)
        b2 = _yatay_bar(float(ses_probs[i2]), genislik=mini_w, renk=c2)
        sat = f"  {a1:9s} {b1} %{float(ses_probs[i1])*100:4.1f} │ {a2:9s} {b2} %{float(ses_probs[i2])*100:4.1f}"
        satirlar.append(_pad_satir(f"│ {sat}", w - 1) + "│")

    satirlar.append(f"├{cizgi}┤")

    # 2. IMU KANALI
    imu_ms = float(durum.get("imu_toplam_ms", 0.0))
    imu_seri = list(durum.get("imu_enerji_seri", []))
    imu_peak = max([0.02] + imu_seri)
    gercek_fs = float(durum.get("imu_gercek_fs", 225.0))
    imu_kapi_acik = bool(kapi_durum.get("imu_aktif", True))
    if kalib_kalan > 0.0:
        imu_kapi_str = f"{ANSI_YELLOW}KALİBRE({kalib_kalan:.1f}s){ANSI_RESET}"
    elif imu_kapi_acik:
        imu_kapi_str = f"{ANSI_GREEN}AÇIK{ANSI_RESET}"
    else:
        imu_kapi_str = f"{ANSI_DIM}SESSİZ(>{float(kapi_durum.get('imu_esik_tepe', 0.0)):.3f}g){ANSI_RESET}"
    imu_baslik = (
        f"{ANSI_BOLD}{ANSI_YELLOW}[2] IMU / SİSMİK KANAL (ICM-20948 · {gercek_fs:5.1f} Hz){ANSI_RESET}  "
        f"{imu_ms:4.1f}ms  Kapı: {imu_kapi_str}"
    )
    satirlar.append(_pad_satir(f"│ {imu_baslik}", w - 1) + "│")

    imu_grafik = _cok_satirli_grafik(imu_seri, sutun=grafik_w, satir=grafik_h, olcek_max=imu_peak, renk=ANSI_YELLOW)
    for i, g_satir in enumerate(imu_grafik):
        etiket = f"Titreş │{g_satir}│" if i == 0 else f"       │{g_satir}│"
        satirlar.append(_pad_satir(f"│ {etiket}", w - 1) + "│")

    imu_ema = float(durum.get("imu_ema_prob", 0.0))
    imu_raw = float(durum.get("imu_ham_prob", 0.0))
    ritim = durum.get("ritim", {})
    ritim_ok = bool(ritim.get("is_rhythmic", False))
    hareket = bool(durum.get("cihaz_hareketli", False))
    imu_bar = _yatay_bar(imu_ema, genislik=bar_w, renk=ANSI_RED if imu_ema >= 0.5 else ANSI_GREEN)
    satirlar.append(
        _pad_satir(f"│   darbe_vurus {imu_bar} EMA %{imu_ema*100:5.1f} (anlık %{imu_raw*100:4.1f})", w - 1) + "│"
    )
    ritim_str = f"{ANSI_GREEN}EVET{ANSI_RESET}" if ritim_ok else f"{ANSI_DIM}HAYIR{ANSI_RESET}"
    gate_str = f"{ANSI_RED}HAREKETLİ{ANSI_RESET}" if hareket else f"{ANSI_GREEN}SABİT{ANSI_RESET}"
    satirlar.append(
        _pad_satir(
            f"│   Ritim: {ritim_str}  Skor:{float(ritim.get('rhythm_score', 0.0)):.2f}  "
            f"Tepe:{int(ritim.get('num_peaks', 0))}  {float(ritim.get('estimated_hz', 0.0)):.2f}Hz  "
            f"| MotionGate: {gate_str}",
            w - 1,
        )
        + "│"
    )

    satirlar.append(f"├{cizgi}┤")

    # 3. ÇİFT AŞAMALI DOĞRULAMA (Aşama 1A + Aşama 1B -> Aşama 2)
    fuzyon = durum.get("fuzyon", {})
    oncelik = str(fuzyon.get("oncelik", "YOK"))
    olay = str(fuzyon.get("olay", "ARKA_PLAN"))
    kor_mod = str(fuzyon.get("korelasyon_modu", "YOK"))
    guven = float(fuzyon.get("guven", 0.0))
    asama = int(fuzyon.get("asama", 0))
    a1_ses = fuzyon.get("asama1_ses", {})
    a1_imu = fuzyon.get("asama1_imu", {})
    pencere = max(1.0, float(durum.get("korelasyon_pencere_sn", 6.0)))

    satirlar.append(
        _pad_satir(f"│ {ANSI_BOLD}{ANSI_CYAN}[3] ÇİFT AŞAMALI DOĞRULAMA (Aşama 1A + Aşama 1B → Aşama 2){ANSI_RESET}", w - 1)
        + "│"
    )
    ses_hold = float(a1_ses.get("tutma_kalan_sn", 0.0))
    imu_hold = float(a1_imu.get("tutma_kalan_sn", 0.0))
    ses_hold_bar = _yatay_bar(ses_hold / pencere, genislik=8, renk=ANSI_MAGENTA)
    imu_hold_bar = _yatay_bar(imu_hold / pencere, genislik=8, renk=ANSI_YELLOW)
    satirlar.append(
        _pad_satir(
            f"│   Aşama 1A [SES V2]: {_asama_rozet(str(a1_ses.get('durum', 'YOK'))):<22s} "
            f"Tutma {ses_hold_bar} {ses_hold:3.1f}s  ({str(a1_ses.get('sinif', '-'))})",
            w - 1,
        )
        + "│"
    )
    satirlar.append(
        _pad_satir(
            f"│   Aşama 1B [IMU   ]: {_asama_rozet(str(a1_imu.get('durum', 'YOK'))):<22s} "
            f"Tutma {imu_hold_bar} {imu_hold:3.1f}s  (ritim:{'OK' if a1_imu.get('ritim_ok') else '-'})",
            w - 1,
        )
        + "│"
    )

    bg = _alarm_renk(oncelik)
    banner = (
        f"{bg}  AŞAMA {asama} [{oncelik:^6s}] {olay}  |  {kor_mod}  |  GÜVEN: %{guven*100:5.1f}  {ANSI_RESET}"
    )
    if kalib_kalan > 0.0:
        banner = f"{ANSI_BG_YELLOW}  [KALİBRE] ORTAM TABANI ÖLÇÜLÜYOR ({kalib_kalan:3.1f} sn) — LÜTFEN SESSİZ BEKLEYİN  {ANSI_RESET}"
    satirlar.append(_pad_satir(f"│ {banner}", w - 1) + "│")

    aciklama = str(fuzyon.get("aciklama", ""))
    if aciklama:
        satirlar.append(_pad_satir(f"│ {ANSI_DIM}{aciklama[:ic_w]}{ANSI_RESET}", w - 1) + "│")

    uyari_metni = durum.get("uyari_satiri")
    if uyari_metni:
        satirlar.append(_pad_satir(f"│ {ANSI_YELLOW}Not: {str(uyari_metni)[:ic_w-6]}{ANSI_RESET}", w - 1) + "│")

    loglar: List[str] = list(durum.get("son_loglar", []))
    max_log = 2 if yukseklik < 30 else 4
    if not loglar:
        satirlar.append(_pad_satir(f"│ {ANSI_DIM}Son Tespitler: Henüz alarm olayı yok.{ANSI_RESET}", w - 1) + "│")
    else:
        for lg in loglar[-max_log:]:
            satirlar.append(_pad_satir(f"│   • {lg[:ic_w-4]}", w - 1) + "│")

    satirlar.append(f"├{cizgi}┤")
    satirlar.append(
        _pad_satir(
            f"│ {ANSI_BOLD}[q]{ANSI_RESET} Çıkış  "
            f"{ANSI_BOLD}[r]{ANSI_RESET} Kayıt  "
            f"{ANSI_BOLD}[b]{ANSI_RESET} Kalibre Et (3sn)  "
            f"{ANSI_BOLD}[c]{ANSI_RESET} Sıfırla",
            w - 1,
        )
        + "│"
    )
    satirlar.append(f"└{cizgi}┘")
    return "\n".join(satirlar)


def _tus_oku_nonblocking() -> Optional[str]:
    if os.name != "posix" or not sys.stdin.isatty():
        return None
    dr, _, _ = select.select([sys.stdin], [], [], 0.0)
    if dr:
        return sys.stdin.read(1).lower()
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="T3-GEM-O1 Canlı Ses V2 + IMU Çift Aşamalı Doğrulama Paneli")
    parser.add_argument("--audio-backend", choices=["auto", "gstreamer", "simulate"], default="auto")
    parser.add_argument("--imu-backend", choices=["auto", "iio", "spi", "i2c", "simulate"], default="auto")
    parser.add_argument("--alsa-device", default="hw:1,0")
    parser.add_argument("--spi-dev", default="")
    parser.add_argument("--i2c-bus", type=int, default=-1)
    parser.add_argument("--model-dizini", default=str(PROJECT_ROOT / "model"))
    parser.add_argument("--kayit", action="store_true", help="Tespit anında eşzamanlı .wav/.npz ve CSV logu kaydet")
    parser.add_argument("--kayit-dizini", default="kayitlar")
    parser.add_argument("--adim-sn", type=float, default=0.25)
    parser.add_argument("--kalibrasyon-sn", type=float, default=3.0, help="Açılış ortam tabanı ölçüm süresi (0=kapalı)")
    parser.add_argument("--senaryo", choices=list(SIM_SENARYOLAR), default="otomatik_dongu")
    parser.add_argument("--demo-motor", action="store_true", help="onnxruntime olmadan hafif demo tahmincilerini kullan")
    parser.add_argument("--sure", type=float, default=0.0, help="0 ise kullanıcı çıkışına kadar sürer")
    parser.add_argument("--no-tui", action="store_true", help="Tam ekran TUI yerine düz satır logu bas")
    args = parser.parse_args()

    motor = EszamanliMotor(
        audio_backend=args.audio_backend,
        imu_backend=args.imu_backend,
        alsa_device=args.alsa_device,
        spi_dev=args.spi_dev,
        i2c_bus=args.i2c_bus,
        model_dizini=args.model_dizini,
        kalibrasyon_sn=args.kalibrasyon_sn,
        kayit_acik=args.kayit,
        kayit_dizini=args.kayit_dizini,
        senaryo=args.senaryo,
        demo_motor=args.demo_motor,
    )
    motor.baslat()

    tty_ayarlari = None
    tui_aktif = (not args.no_tui) and sys.stdout.isatty()
    if tui_aktif:
        sys.stdout.write("\033[?1049h\033[?25l")
        sys.stdout.flush()
        if os.name == "posix" and termios is not None and tty is not None and sys.stdin.isatty():
            tty_ayarlari = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())

    t_bas = time.perf_counter()
    try:
        while True:
            adim_t0 = time.perf_counter()
            gecen = adim_t0 - t_bas
            if args.sure > 0.0 and gecen >= args.sure:
                break

            tus = _tus_oku_nonblocking()
            if tus == "q":
                break
            elif tus == "r":
                motor.kayit_degistir()
            elif tus == "b":
                motor.kalibrasyon_baslat(max(3.0, float(args.kalibrasyon_sn)))
            elif tus == "c":
                motor.sifirla()

            durum = motor.adim_calistir()
            fuzyon = durum["fuzyon"]

            if tui_aktif:
                term = shutil.get_terminal_size((100, 32))
                panel_str = panel_metni_olustur(durum, genislik=term.columns, yukseklik=term.lines)
                sys.stdout.write("\033[H\033[J" + panel_str)
                sys.stdout.flush()
            else:
                print(
                    f"[{durum['calisma_sn']:5.1f}s] Δt={durum['senkron_fark_ms']:.1f}ms "
                    f"PAR={durum['paralel_dongu_ms']:.1f}ms | "
                    f"SES={durum['ses_sinif_adi']}(insan=%{durum['ses_insan_skoru']*100:.0f}, {durum['ses_toplam_ms']:.1f}ms) | "
                    f"IMU=darbe(%{durum['imu_ema_prob']*100:.0f}, ritim={durum['ritim']['is_rhythmic']}, {durum['imu_toplam_ms']:.1f}ms) | "
                    f"ASAMA={fuzyon['asama']} FUZYON={fuzyon['olay']}[{fuzyon['oncelik']}] %{fuzyon['guven']*100:.1f}",
                    flush=True,
                )

            kalan = float(args.adim_sn) - (time.perf_counter() - adim_t0)
            if kalan > 0:
                time.sleep(kalan)
    except KeyboardInterrupt:
        pass
    finally:
        if tty_ayarlari is not None and termios is not None:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, tty_ayarlari)
        if tui_aktif:
            sys.stdout.write("\033[?25h\033[?1049l")
            sys.stdout.flush()
        motor.durdur()


if __name__ == "__main__":
    main()
