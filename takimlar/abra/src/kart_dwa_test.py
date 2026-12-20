#!/usr/bin/env python3
"""T3 Gemstone O1: kayitli video uzerinde TIDL + 2B harita + DWA + 4 panel MP4 olcumu (hizli surum).

Ilk surumdeki kayitli video olcumuyle ayni is: her kare islenir (atlama yok), MP4 + kare basina CSV + JSON ozet yazilir.
Fark: asamalar (video okuma, TIDL, DWA, cizim, kodlama) sirali degil, sinirli kuyruklarla ust uste calisir.
Toplam hiz en yavas asamanin hizina yaklasir. --sirali ile eski tek-dongu davranisi da olculebilir.

Kartta:
  sudo /usr/bin/python3 takimlar/abra/src/kart_dwa_test.py --video kayit.mkv
  sudo /usr/bin/python3 takimlar/abra/src/kart_dwa_test.py --video kayit.mkv --sirali   # karsilastirma
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import cv2

sys.dont_write_bytecode = True   # sudo ile calisinca root'a ait __pycache__ olusmasin
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from dwa_harita import DwaAyarlar, DwaYerelPlanlayici  # noqa: E402
from gorsel import YERLESIMLER, model_gorunumu_ciz, pano_ciz, sicaklik_rengi  # noqa: E402
from model_kart import KartAbraModel, model_dizini_bul, read_board_sensors, read_cpu_stat, stats_summary  # noqa: E402

BITTI = object()


def main():
    ap = argparse.ArgumentParser(description="Gemstone O1 TIDL + 2B Harita + DWA video olcumu (hizli)")
    ap.add_argument("--video", type=Path, default=SCRIPT_DIR / "kayit_12-07-30.mkv")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--cikti", type=Path, default=SCRIPT_DIR / "kart_dwa_cikti.mp4")
    ap.add_argument("--csv", type=Path, default=SCRIPT_DIR / "kart_telemetri.csv")
    ap.add_argument("--ozet", type=Path, default=SCRIPT_DIR / "kart_ozet.json")
    ap.add_argument("--limit", type=int, default=0, help="0 = tum video")
    ap.add_argument("--gorunum", choices=["pano4", "model"], default="pano4",
                    help="model = girdi boyutunda model ciktisi + yon (girdiyle kare kare ayni); pano4 = 4 panel")
    ap.add_argument("--opaklik", type=float, default=0.45)
    ap.add_argument("--sade", action="store_true", help="Ust bilgi seridi ve sinif lejanti olmadan")
    ap.add_argument("--yerlesim", choices=sorted(YERLESIMLER), default="kompakt", help="yalniz --gorunum pano4")
    ap.add_argument("--kaydetme", action="store_true", help="MP4 yazma (yalniz karar hatti olcumu)")
    ap.add_argument("--sirali", action="store_true", help="Asamalari tek dongude sirali calistir (eski davranis)")
    ap.add_argument("--cpu", action="store_true", help="TIDL yerine CPU kullan")
    args = ap.parse_args()

    if not args.video.is_file():
        sys.exit(f"Video bulunamadi: {args.video}")
    model_dir = model_dizini_bul(args.model_dir)

    print("=== GEMSTONE O1 DWA OLCUMU (HIZLI) ===", flush=True)
    prev_cpu = read_cpu_stat()
    time.sleep(0.2)
    hw_start, prev_cpu = read_board_sensors(prev_cpu)
    model = KartAbraModel(model_dir, force_cpu=args.cpu)
    print(f"Saglayici    : {model.provider} | Girdi: {model.w}x{model.h} | {model.onnx_path}", flush=True)
    if not args.cpu and not model.tidl:
        print("UYARI: TIDLExecutionProvider aktif degil! sudo ile calistirdiginizdan emin olun.", flush=True)

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        sys.exit(f"Video acilamadi: {args.video}")
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    dt_vid = 1.0 / max(vid_fps, 1.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    hedef = min(total, args.limit) if args.limit > 0 and total > 0 else (args.limit or total)
    print(f"Video        : {int(cap.get(3))}x{int(cap.get(4))} @ {vid_fps:.1f} FPS | Hedef kare: {hedef} | "
          f"Mod: {'sirali' if args.sirali else 'paralel'}", flush=True)

    yer = YERLESIMLER[args.yerlesim]
    planlayici = DwaYerelPlanlayici(DwaAyarlar())
    prov = "TIDL-C7x" if model.tidl else "ARM-CPU"
    writer = None
    if not args.kaydetme:
        boyut = (int(cap.get(3)), int(cap.get(4))) if args.gorunum == "model" else (yer.W, yer.H)
        writer = cv2.VideoWriter(str(args.cikti), cv2.VideoWriter_fourcc(*"mp4v"), vid_fps, boyut)
        if not writer.isOpened():
            sys.exit(f"VideoWriter acilamadi: {args.cikti}")

    hw = [hw_start, prev_cpu, 0]
    olc = {k: [] for k in ("pre", "model", "dwa", "cizim", "kodlama")}
    sayac = Counter()
    gecis = [0, None]
    wall0 = time.perf_counter()

    cf = args.csv.open("w", newline="", encoding="utf-8")
    cw = csv.DictWriter(cf, fieldnames=[
        "kare", "video_s", "elapsed_s", "pre_ms", "model_ms", "dwa_ms", "saf_ms", "cizim_ms", "kodlama_ms",
        "eylem", "dugum", "hiz_ms", "omega_rads", "direksiyon", "min_aciklik_m", "yol_m", "gecerli_yay",
        "max_temp_c", "cpu_pct", "ram_used_mb", "cma_used_mb", "fan_rpm"])
    cw.writeheader()

    # --- asamalar (her biri tek kare isler; paralel modda thread'lerde, sirali modda tek dongude)
    def a_oku():
        ok, bgr = cap.read()
        return bgr if ok else None

    def a_cikarim(no, bgr):
        small, cls, depth, pre_ms, model_ms = model.infer(bgr)
        return (no, bgr, small, cls, depth, pre_ms, model_ms)

    def a_plan(item):
        no, bgr, small, cls, depth, pre_ms, model_ms = item
        k = planlayici.planla(cls, depth, egim=0.0, hedef_yon=0.0, yaw_rate=0.0, dt=dt_vid)
        if no == 1 or no % 5 == 0:
            hw[0], hw[1] = read_board_sensors(hw[1])
        return (no, bgr, small, cls, depth, pre_ms, model_ms, k, dict(hw[0]))

    def a_ciz(item):
        no, bgr, small, cls, depth, pre_ms, model_ms, k, h = item
        t0 = time.perf_counter()
        gecen = time.perf_counter() - wall0
        if args.gorunum == "model":
            bilgi = None if args.sade else (f"GEMSTONE O1 | ABRA {model.surum} | {prov} | Model {model_ms:.0f} ms | "
                                            f"Toplam {no / max(gecen, 1e-3):.1f} FPS | #{no}")
            pano = model_gorunumu_ciz(bgr, cls, k, planlayici, model, 0.0, alpha=args.opaklik, bilgi=bilgi,
                                      sag_bilgi=None if args.sade else f"{no / vid_fps:5.1f} s",
                                      lejant=not args.sade)
            return (item, pano, (time.perf_counter() - t0) * 1000.0)
        ust = (f"GEMSTONE O1 [{prov} | ABRA {model.surum}]  |  Pre:{pre_ms:.0f}ms  Model:{model_ms:.0f}ms  DWA:{k.sure_ms:.0f}ms  |  "
               f"Toplam:{no / max(gecen, 1e-3):.1f} FPS  |  Kare {no}/{hedef} ({no / vid_fps:.1f}s)")
        alt = (f"DONANIM  |  SoC Isi: max {h['max_temp_c']:.1f} C  |  CPU: {h['cpu_pct']:.0f}%  |  "
               f"RAM: {h['ram_used_mb']:.0f}/{h['ram_total_mb']:.0f} MB  |  CMA: {h['cma_used_mb']:.0f} MB  |  Fan: {h['fan_rpm']} RPM")
        pano = pano_ciz(yer, bgr, small, cls, depth, k, planlayici, model, 0.0, None, 0.0, 0.0, ust, alt,
                        sicaklik_rengi(h["max_temp_c"]), ilerleme=(no / hedef) if hedef else None,
                        imu_yok_yazisi="Video modu: IMU yok")
        return (item, pano, (time.perf_counter() - t0) * 1000.0)

    def a_yaz(sonuc):
        item, pano, ciz_ms = sonuc
        no, bgr, small, cls, depth, pre_ms, model_ms, k, h = item
        t0 = time.perf_counter()
        if writer is not None and pano is not None:
            writer.write(pano)
        kod_ms = (time.perf_counter() - t0) * 1000.0
        if no > 2:   # ilk 2 kare isinma
            for key, val in (("pre", pre_ms), ("model", model_ms), ("dwa", k.sure_ms), ("cizim", ciz_ms), ("kodlama", kod_ms)):
                olc[key].append(val)
        act = k.eylem.value
        sayac[act] += 1
        if gecis[1] is not None and act != gecis[1]:
            gecis[0] += 1
        gecis[1] = act
        cw.writerow({
            "kare": no, "video_s": round(no / vid_fps, 2), "elapsed_s": round(time.perf_counter() - wall0, 2),
            "pre_ms": round(pre_ms, 2), "model_ms": round(model_ms, 2), "dwa_ms": round(k.sure_ms, 2),
            "saf_ms": round(pre_ms + model_ms + k.sure_ms, 2), "cizim_ms": round(ciz_ms, 2), "kodlama_ms": round(kod_ms, 2),
            "eylem": act, "dugum": k.dugum, "hiz_ms": round(k.hiz, 3), "omega_rads": round(k.omega, 3),
            "direksiyon": round(k.direksiyon, 3), "min_aciklik_m": round(k.min_aciklik, 3),
            "yol_m": round(k.yol_uzunlugu, 3), "gecerli_yay": k.gecerli_yay_sayisi,
            "max_temp_c": h["max_temp_c"], "cpu_pct": h["cpu_pct"], "ram_used_mb": h["ram_used_mb"],
            "cma_used_mb": h["cma_used_mb"], "fan_rpm": h["fan_rpm"],
        })
        if no == 1 or no % 50 == 0:
            gecen = time.perf_counter() - wall0
            print(f"[{no:4d}/{hedef}] Model:{model_ms:5.1f}ms DWA:{k.sure_ms:4.1f}ms Cizim:{ciz_ms:5.1f}ms "
                  f"Kodlama:{kod_ms:5.1f}ms | Toplam:{no / max(gecen, 1e-3):4.1f} FPS | "
                  f"Isi:{h['max_temp_c']:4.1f}C CPU:{h['cpu_pct']:4.0f}% | {act}", flush=True)

    islenen = 0
    hata: list[BaseException] = []
    try:
        if args.sirali:
            while not (args.limit > 0 and islenen >= args.limit):
                bgr = a_oku()
                if bgr is None:
                    break
                islenen += 1
                a_yaz(a_ciz(a_plan(a_cikarim(islenen, bgr))))
        else:
            q1, q2, q3, q4 = (queue.Queue(maxsize=4) for _ in range(4))

            def asama(giris, cikis, fn):
                def run():
                    try:
                        while True:
                            item = giris.get()
                            if item is BITTI:
                                break
                            r = fn(item)
                            if cikis is not None:
                                cikis.put(r)
                    except BaseException as e:  # noqa: BLE001
                        hata.append(e)
                        while giris.get() is not BITTI:   # ust asamalar dolu kuyrukta kilitlenmesin
                            pass
                    finally:
                        if cikis is not None:
                            cikis.put(BITTI)
                return threading.Thread(target=run, daemon=True)

            ts = [asama(q1, q2, lambda it: a_cikarim(*it)), asama(q2, q3, a_plan),
                  asama(q3, q4, a_ciz), asama(q4, None, a_yaz)]
            for t in ts:
                t.start()
            while not hata and not (args.limit > 0 and islenen >= args.limit):
                bgr = a_oku()
                if bgr is None:
                    break
                islenen += 1
                q1.put((islenen, bgr))
            q1.put(BITTI)
            for t in ts:
                t.join()
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cf.close()
    if hata:
        raise hata[0]

    wall = time.perf_counter() - wall0
    hw_end, _ = read_board_sensors(hw[1])
    saf = [p + m + d for p, m, d in zip(olc["pre"], olc["model"], olc["dwa"])]
    ozet = {
        "cihaz": "T3 Gemstone O1 (AM67A / J722S)",
        "surum": "abra_hizli",
        "mod": "sirali" if args.sirali else "paralel",
        "saglayici": model.provider,
        "model": model.onnx_path.name,
        "video": args.video.name,
        "gorunum": args.gorunum,
        "islenen_kare": islenen,
        "toplam_sure_s": round(wall, 2),
        "video_suresi_s": round(islenen / vid_fps, 2),
        "toplam_fps": round(islenen / max(wall, 1e-3), 2),
        "pre_ms": stats_summary(olc["pre"]),
        "model_ms": stats_summary(olc["model"]),
        "dwa_ms": stats_summary(olc["dwa"]),
        "saf_hat_ms": stats_summary(saf),
        "cizim_ms": stats_summary(olc["cizim"]),
        "kodlama_ms": stats_summary(olc["kodlama"]),
        "sicaklik": {"baslangic_max_c": hw_start["max_temp_c"], "bitis_max_c": hw_end["max_temp_c"]},
        "eylem_degisim_sayisi": gecis[0],
        "eylem_dagilimi": dict(sayac.most_common()),
        "cikti_video_mb": round(args.cikti.stat().st_size / (1024 * 1024), 2) if writer is not None and args.cikti.is_file() else 0.0,
    }
    args.ozet.write_text(json.dumps(ozet, indent=2, ensure_ascii=False), encoding="utf-8")

    uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
    if uid and gid:
        for p in (args.cikti, args.csv, args.ozet):
            if p.exists():
                os.chown(p, int(uid), int(gid))

    print("\n=== OLCUM TAMAMLANDI ===", flush=True)
    print(json.dumps(ozet, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
