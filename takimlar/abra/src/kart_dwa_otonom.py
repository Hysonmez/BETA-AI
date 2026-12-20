#!/usr/bin/env python3
"""T3 Gemstone O1 üzerinde kamera, yön önerisi ve telemetri kaydı alır.

Arducam kamerasının hazır olmasını bekler. IMU ölçümlerini gemstone-panel
üzerinden veya doğrudan /dev/spidev0.3 aygıtından okur. Kayıt sırasında
kartın durum LED'i yanıp söner.

Pano ve ham kamera görüntüleri eş zamanlı kaydedilir. --no-ham-kayit
ham kaydı kapatır. Her karar için CSV satırı ve kayıt sonunda JSON özeti yazılır.
Açılışta kayıt ve elle çalıştırma adımları src/README.md içinde yer alır.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pwd
import signal
import sys
import threading
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True   # sudo ile calisinca root'a ait __pycache__ olusmasin
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from dwa_harita import DwaAyarlar, DwaYerelPlanlayici  # noqa: E402
from gorsel import YERLESIMLER, model_gorunumu_ciz, pano_ciz, sicaklik_rengi  # noqa: E402
from hat import Hat, HdmiEkran, ImuKaynagi, KartLed, VideoKaydedici, kamera_ac, kamera_bul  # noqa: E402
from model_kart import KartAbraModel, model_dizini_bul, read_board_sensors, read_cpu_stat, stats_summary  # noqa: E402


def siradaki_kayit_adi(out_dir: Path) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    max_n = 0
    for p in out_dir.glob("otonom_*"):      # .avi/.mp4/.csv/_ham.avi hepsi sayilir (ustune yazma olmasin)
        parts = p.stem.split("_")
        if len(parts) >= 2 and parts[1].isdigit():
            max_n = max(max_n, int(parts[1]))
    return f"otonom_{max_n + 1:03d}"


def sahipligi_ver(paths: list[Path], user: str = "gemstone"):
    try:
        pw = pwd.getpwnam(user)
        for p in paths:
            if p and p.exists():
                os.chown(p, pw.pw_uid, pw.pw_gid)
    except (KeyError, OSError):
        pass


CSV_ALANLARI = [
    "kare", "sure_s", "cam_fps", "plan_fps", "cizim_fps", "pre_ms", "model_ms", "dwa_ms", "gecikme_ms",
    "eylem", "dugum", "hiz_ms", "omega_rads", "direksiyon", "aciklik_m", "yol_m",
    "egim_deg", "yaw_rads", "imu_fark_ms",
    "main0_c", "main1_c", "main2_c", "max_temp_c", "cpu_pct", "ram_used_mb", "fan_rpm",
]


def main():
    ap = argparse.ArgumentParser(description="Gemstone O1 Otonom TIDL + 2B Harita + DWA Kaydedici (hizli)")
    ap.add_argument("--sure", type=float, default=90.0, help="Kayit suresi (saniye)")
    ap.add_argument("--dev", default="/dev/video2", help="Tercih edilen kamera aygiti")
    ap.add_argument("--model-dir", type=Path, default=None, help="Varsayılan model dizini takım klasöründeki model/ dizinidir.")
    ap.add_argument("--cikti-dir", type=Path, default=SCRIPT_DIR / "otonom")
    ap.add_argument("--bekle", type=float, default=30.0, help="Kamera bekleme suresi (sn)")
    ap.add_argument("--kamera-fps", type=float, default=30.0)
    ap.add_argument("--video-fps", type=float, default=0.0, help="0 = isinmada olculen cizim hizi")
    ap.add_argument("--gorunum", choices=["pano4", "model"], default="pano4",
                    help="pano4 = 4 panelli pano 960x656 (varsayilan, otonom_008 bicimi); model = kamera boyutunda model ciktisi + yon")
    ap.add_argument("--opaklik", type=float, default=0.45, help="Segmentasyon renklerinin opakligi (0-1)")
    ap.add_argument("--sade", action="store_true", help="Ust bilgi seridi ve sinif lejanti olmadan")
    ap.add_argument("--yerlesim", choices=sorted(YERLESIMLER), default="kompakt",
                    help="yalniz --gorunum pano4: kompakt=960x656, genis=1280x870")
    ap.add_argument("--kodlayici", choices=["mjpg", "mp4v", "h264"], default="mjpg",
                    help="mjpg = kare basina bir kez JPEG (hizli, varsayilan); mp4v = OpenCV (kartta yavas); "
                         "h264 = GStreamer donanim kodlayici (deneysel; acilamazsa mp4v)")
    ap.add_argument("--cpu", action="store_true", help="TIDL yerine ARM CPU (karsilastirma icin)")
    ap.add_argument("--ham-kayit", action=argparse.BooleanOptionalAction, default=True,
                    help="Model videosuyla kare kare ayni ham kamera videosu (otonom_NNN_ham.avi, MJPG). Varsayilan acik")
    ap.add_argument("--hdmi", action="store_true",
                    help="Cizilen goruntuyu HDMI monitore de bas (kmssink, masaustu gerekmez; demo icin)")
    args = ap.parse_args()

    led = KartLed()
    bitir = threading.Event()

    def on_sig(signum, _):
        print(f"\nSinyal alindi ({signum}), kayit guvenle kapatiliyor...", flush=True)
        bitir.set()

    signal.signal(signal.SIGINT, on_sig)
    signal.signal(signal.SIGTERM, on_sig)

    args.cikti_dir.mkdir(parents=True, exist_ok=True)
    sahipligi_ver([args.cikti_dir])
    ad = siradaki_kayit_adi(args.cikti_dir)
    # AVI: guc yarida kesilse de oynatilabilir (MP4'un 'moov' basligi en sonda yazilir, kesilince dosya acilmaz)
    mp4_path = args.cikti_dir / f"{ad}_{'model' if args.gorunum == 'model' else 'pano'}.{'mp4' if args.kodlayici == 'h264' else 'avi'}"
    csv_path = args.cikti_dir / f"{ad}.csv"
    ozet_path = args.cikti_dir / f"{ad}_ozet.json"
    ham_path = args.cikti_dir / f"{ad}_ham.avi"

    print(f"=== ABRA OTONOM KAYIT BASLIYOR: {ad} ({args.sure:.0f} sn) ===", flush=True)
    dev = kamera_bul(args.dev, args.bekle)
    print(f"Kamera bulundu: {dev}", flush=True)

    imu = ImuKaynagi()
    print(f"IMU kaynagi   : {imu.ad}", flush=True)

    model = KartAbraModel(model_dizini_bul(args.model_dir), force_cpu=args.cpu)
    print(f"Saglayici     : {model.provider} ({model.w}x{model.h}) | {model.onnx_path}", flush=True)
    if not args.cpu and not model.tidl:
        print("UYARI: TIDLExecutionProvider aktif degil (root ile calistirin).", flush=True)

    cap, ilk = kamera_ac(dev, 960, 600, args.kamera_fps)
    if cap is None:
        imu.kapat()
        sys.exit(f"Kamera acilamadi: {dev}")

    yer = YERLESIMLER[args.yerlesim]
    planlayici = DwaYerelPlanlayici(DwaAyarlar())
    prov = "TIDL-C7x" if model.tidl else "ARM-CPU"
    imu_yok = None if imu.var else "IMU yok"

    # --- kayit durumu (plan ve cizim thread'leri okur)
    durum = {"rec_start": None, "kaydedici": None, "bitti": False, "son_flush": 0.0}
    olcum = {k: [] for k in ("pre", "model", "dwa", "gecikme", "plan_fps", "isi", "cpu", "fan", "egim")}
    sayac = Counter()
    gecis = [0, None]   # [degisim sayisi, onceki eylem]
    cf = csv_path.open("w", newline="", encoding="utf-8")
    cw = csv.DictWriter(cf, fieldnames=CSV_ALANLARI)
    cw.writeheader()

    def plan_sonrasi(ps):
        rs = durum["rec_start"]
        if rs is None or durum["bitti"] or ps.t_kare < rs:
            return
        k = ps.karar
        hw = ps.hw
        now = time.monotonic()
        gecikme = (now - ps.t_kare) * 1000.0
        act = k.eylem.value
        sayac[act] += 1
        if gecis[1] is not None and act != gecis[1]:
            gecis[0] += 1
        gecis[1] = act
        for key, val in (("pre", ps.pre_ms), ("model", ps.model_ms), ("dwa", k.sure_ms), ("gecikme", gecikme),
                         ("plan_fps", ps.fps["plan"]), ("isi", hw["max_temp_c"]), ("cpu", hw["cpu_pct"]),
                         ("fan", float(hw["fan_rpm"])), ("egim", ps.egim)):
            olcum[key].append(val)
        ps.kayit_no = len(olcum["pre"])      # videodaki "#N" ile CSV'deki "kare" ayni
        cw.writerow({
            "kare": ps.kayit_no,
            "sure_s": round(ps.t_kare - rs, 3),
            "cam_fps": ps.fps["kamera"],
            "plan_fps": ps.fps["plan"],
            "cizim_fps": ps.fps["cizim"],
            "pre_ms": round(ps.pre_ms, 2),
            "model_ms": round(ps.model_ms, 2),
            "dwa_ms": round(k.sure_ms, 2),
            "gecikme_ms": round(gecikme, 1),
            "eylem": act,
            "dugum": k.dugum,
            "hiz_ms": round(k.hiz, 3),
            "omega_rads": round(k.omega, 3),
            "direksiyon": round(k.direksiyon, 3),
            "aciklik_m": round(k.min_aciklik, 3),
            "yol_m": round(k.yol_uzunlugu, 3),
            "egim_deg": round(ps.egim, 2),
            "yaw_rads": round(ps.yaw_rate, 4),
            "imu_fark_ms": ps.imu["fark_ms"] if ps.imu else -1,
            "main0_c": hw["main0_c"],
            "main1_c": hw["main1_c"],
            "main2_c": hw["main2_c"],
            "max_temp_c": hw["max_temp_c"],
            "cpu_pct": hw["cpu_pct"],
            "ram_used_mb": hw["ram_used_mb"],
            "fan_rpm": hw["fan_rpm"],
        })
        if now - durum["son_flush"] >= 2.0:   # CSV'yi yazan thread bosaltir (os.sync ana dongude)
            durum["son_flush"] = now
            cf.flush()

    def ciz(ps):
        rs = durum["rec_start"]
        gecen = (ps.t_kare - rs) if rs is not None else 0.0
        f = ps.fps
        hw = ps.hw
        k = ps.karar
        if args.gorunum == "model":
            bilgi = sag = None
            if not args.sade:
                no = getattr(ps, "kayit_no", 0)
                bilgi = (f"GEMSTONE O1 | ABRA {model.surum} | {prov} | Model {ps.model_ms:.0f} ms | Karar {f['plan']:.1f} FPS"
                         + (f" | #{no}" if no else ""))
                sag = f"{max(gecen, 0.0):5.1f} s"
            return model_gorunumu_ciz(ps.bgr, ps.cls, k, planlayici, model, ps.egim, alpha=args.opaklik,
                                      bilgi=bilgi, sag_bilgi=sag, lejant=not args.sade,
                                      kayit_isareti=rs is not None and not args.sade)
        ust = (f"GEMSTONE O1 OTONOM [{prov} | ABRA {model.surum}]  |  Sure: {max(gecen, 0.0):4.1f}/{args.sure:.0f}s  |  "
               f"Cam:{f['kamera']:.0f}  Karar:{f['plan']:.1f}  Video:{f['cizim']:.1f} FPS  |  "
               f"Model:{ps.model_ms:.0f}ms  DWA:{k.sure_ms:.0f}ms")
        alt = (f"OTONOM TELEMETRI  |  SoC Isi: max {hw['max_temp_c']:.1f} C "
               f"(m0:{hw['main0_c']:.1f} / m1:{hw['main1_c']:.1f} / m2:{hw['main2_c']:.1f} C)  |  "
               f"CPU: {hw['cpu_pct']:.0f}%  |  RAM: {hw['ram_used_mb']:.0f} MB  |  Fan: {hw['fan_rpm']} RPM")
        return pano_ciz(yer, ps.bgr, ps.small, ps.cls, ps.depth, k, planlayici, model,
                        ps.egim, ps.imu, ps.yaw_rate, ps.hedef_yon, ust, alt, sicaklik_rengi(hw["max_temp_c"]),
                        ilerleme=gecen / max(args.sure, 1.0) if rs is not None else None,
                        kayit_isareti=rs is not None, imu_yok_yazisi=imu_yok)

    def cizim_sonrasi(pano, ps):
        if ekran is not None:
            ekran.goster(pano)
        kd = durum["kaydedici"]
        if kd is not None and not durum["bitti"] and durum["rec_start"] is not None and ps.t_kare >= durum["rec_start"]:
            kd.ekle(pano, ps.t_kare, ps.bgr if args.ham_kayit else None)

    ekran = HdmiEkran() if args.hdmi else None
    hat = Hat(cap, ilk, model, planlayici, imu, plan_sonrasi=plan_sonrasi, ciz=ciz, cizim_sonrasi=cizim_sonrasi,
              kamera_dev=dev, kamera_fps=args.kamera_fps)
    hat.baslat()
    prev_cpu = read_cpu_stat()
    time.sleep(0.2)
    hw_start, prev_cpu = read_board_sensors(prev_cpu)

    # --- isinma: TIDL ilk kareleri + cizim hizi olcumu
    t_isin = time.monotonic()
    while time.monotonic() - t_isin < 6.0 and hat.fps["cizim"].sayac < 8 and not hat.stop_ev.is_set() and not bitir.is_set():
        time.sleep(0.05)
    if hat.hata is not None:
        raise SystemExit(f"Hat hatasi: {hat.hata!r}")
    if args.video_fps > 0:
        video_fps = args.video_fps
    else:
        olculen = min(hat.fps["cizim"].deger or 5.0, hat.fps["plan"].deger or 5.0)
        video_fps = float(min(max(round(olculen), 3), 15))
    print(f"Isinma        : Karar {hat.fps['plan'].deger:.1f} FPS | Cizim {hat.fps['cizim'].deger:.1f} FPS "
          f"-> video {video_fps:.0f} FPS", flush=True)

    kamera_boyut = (ilk.shape[1], ilk.shape[0])
    video_boyut = kamera_boyut if args.gorunum == "model" else (yer.W, yer.H)
    kaydedici = VideoKaydedici(mp4_path, video_fps, video_boyut, args.kodlayici,
                               ham_yol=ham_path if args.ham_kayit else None, ham_boyut=kamera_boyut)
    durum["kaydedici"] = kaydedici
    print(f"Video         : {mp4_path.name} ({video_boyut[0]}x{video_boyut[1]}, {video_fps:.0f} FPS)", flush=True)
    if args.ham_kayit:
        print(f"Ham kayit     : {ham_path.name} (ayni kareler ve zamanlama, MJPG)", flush=True)
    led.yanip_son(0.2)
    rec_start = time.monotonic()
    durum["rec_start"] = rec_start
    son_yazi = rec_start

    try:
        while not bitir.is_set() and not hat.stop_ev.is_set():
            now = time.monotonic()
            if now - rec_start >= args.sure:
                break
            if now - son_yazi >= 5.0:
                son_yazi = now
                os.sync()                 # batarya/guc kesilirse en fazla ~5 sn veri kaybolsun
                ps = hat.son_plan
                f = hat.fps_ozet()
                if ps is not None:
                    print(f"[{now - rec_start:4.1f}/{args.sure:.0f}s | {len(olcum['pre']):4d} karar] "
                          f"Karar:{f['plan']:4.1f} Cizim:{f['cizim']:4.1f} FPS | Model:{ps.model_ms:5.1f}ms "
                          f"DWA:{ps.karar.sure_ms:4.1f}ms | IMU:{ps.egim:+5.1f}deg | "
                          f"Isi:{ps.hw['max_temp_c']:4.1f}C CPU:{ps.hw['cpu_pct']:3.0f}% | {ps.karar.eylem.value}",
                          flush=True)
            time.sleep(0.1)
    finally:
        durum["rec_start_bitis"] = time.monotonic()
        durum["bitti"] = True
        hat.durdur()
        if ekran is not None:
            ekran.kapat()
        kaydedici.kapat()
        cf.flush()
        cf.close()
        cap.release()
        imu.kapat()

    if hat.hata is not None:
        print(f"UYARI: hat hatayla durdu: {hat.hata!r}", flush=True)

    gercek_sure = durum["rec_start_bitis"] - rec_start
    hw_end, _ = read_board_sensors(prev_cpu)
    kararlar = len(olcum["pre"])
    ozet = {
        "kayit_adi": ad,
        "surum": "abra_hizli",
        "saglayici": model.provider,
        "model": model.onnx_path.name,
        "kamera": dev,
        "imu_kaynagi": imu.ad,
        "gorunum": args.gorunum,
        "video": mp4_path.name,
        "video_boyut": f"{video_boyut[0]}x{video_boyut[1]}",
        "kodlayici": kaydedici.kodlayici,
        "hedef_sure_s": args.sure,
        "gercek_sure_s": round(gercek_sure, 2),
        "karar_sayisi": kararlar,
        "karar_fps": round(kararlar / max(gercek_sure, 1e-3), 2),
        "video_fps": video_fps,
        "video_kare": kaydedici.yazilan,
        "video_benzersiz_kare": kaydedici.benzersiz,
        "video_benzersiz_fps": round(kaydedici.benzersiz / max(gercek_sure, 1e-3), 2),
        "video_tekrar_kare": kaydedici.tekrar,
        "video_atlanan_kare": kaydedici.atlanan,
        "pre_ms": stats_summary(olcum["pre"]),
        "model_ms": stats_summary(olcum["model"]),
        "dwa_ms": stats_summary(olcum["dwa"]),
        "kamera_karar_gecikme_ms": stats_summary(olcum["gecikme"]),
        "cizim_ms": stats_summary(hat.cizim_ms),
        "kodlama_ms": stats_summary(kaydedici.kodlama_ms),
        "karar_fps_anlik": stats_summary(olcum["plan_fps"]),
        "egim_deg": stats_summary(olcum["egim"]),
        "sicaklik_max_c": stats_summary(olcum["isi"]),
        "baslangic_isi_c": hw_start["max_temp_c"],
        "bitis_isi_c": hw_end["max_temp_c"],
        "cpu_pct": stats_summary(olcum["cpu"]),
        "fan_rpm": stats_summary(olcum["fan"]),
        "eylem_degisim_sayisi": gecis[0],
        "kamera_yeniden_acma": hat.kamera_yeniden_acma,
        "eylem_dagilimi": dict(sayac.most_common()),
        "video_mb": round(mp4_path.stat().st_size / (1024 * 1024), 2) if mp4_path.is_file() else 0.0,
    }
    if args.ham_kayit:
        ozet["ham_video"] = ham_path.name
        ozet["ham_kare"] = kaydedici.yazilan      # model videosuyla ayni
        ozet["ham_mb"] = round(ham_path.stat().st_size / (1024 * 1024), 2) if ham_path.is_file() else 0.0
    ozet_path.write_text(json.dumps(ozet, indent=2, ensure_ascii=False), encoding="utf-8")
    sahipligi_ver([mp4_path, csv_path, ozet_path, ham_path])
    os.sync()
    led.sabit(True)

    print(f"\n=== OTONOM KAYIT TAMAMLANDI: {mp4_path} ({ozet['video_mb']} MB, {kararlar} karar, "
          f"{kaydedici.benzersiz} benzersiz video karesi) ===", flush=True)
    print(json.dumps(ozet, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
