#!/usr/bin/env python3
"""Enerji ölçümü için sabit yük: aynı pencereyi belirli süre boyunca döngüde çalıştırır.

Kartın gücünü harici güç ölçerle bu betik çalışırken okuyun. Enerji hesabı:

    E(mJ) = (P_koşu - P_boşta) * 1000 / (pencere/sn)        [P watt cinsinden]

P_boşta: `--saglayici bos` koşusunda okunan güç; P_koşu: cpu/tidl koşusunda okunan güç;
pencere/sn: bu betiğin yazdığı değer. Isınma turları ölçüme katılmaz.

Örnekler (takım klasöründen):
  python3 src/yuk_testi.py --saglayici bos --sure 60
  python3 src/yuk_testi.py --saglayici cpu --sure 60
  python3 src/yuk_testi.py --saglayici tidl --sure 60 --yalniz-model
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from degerlendir import ISINMA, oturum_ac  # noqa: E402
from onisleme import girdi, wav_oku  # noqa: E402

TAKIM = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--saglayici", choices=["bos", "cpu", "tidl"], required=True,
                   help="bos: model çalıştırmadan bekler (boşta güç); cpu/tidl: modeli döngüde çalıştırır")
    p.add_argument("--sure", type=float, default=60.0, metavar="SN", help="ölçüm süresi (ısınma hariç)")
    p.add_argument("--yalniz-model", action="store_true",
                   help="log-mel bir kez hesaplanır, döngüde yalnız CNN çalışır (verilmezse her turda log-mel + CNN)")
    p.add_argument("--model", default=str(TAKIM / "model"))
    p.add_argument("--test-seti", default=str(TAKIM / "test-seti"))
    p.add_argument("--wav", help="kullanılacak WAV (varsayılan: test-seti/girdi altındaki ilk dosya)")
    a = p.parse_args()

    if a.saglayici == "bos":
        print(f"Boşta: {a.sure:g} sn bekleniyor (model çalışmıyor); bu sürede boşta gücü okuyun.", flush=True)
        time.sleep(a.sure)
        print("Bitti.")
        return

    wav = Path(a.wav) if a.wav else None
    if wav is None:
        dosyalar = sorted((Path(a.test_seti) / "girdi").glob("*.wav"))
        if not dosyalar:
            raise SystemExit(f"WAV bulunamadı: {Path(a.test_seti) / 'girdi'} (--wav ya da --test-seti verin)")
        wav = dosyalar[0]
    if not wav.is_file():
        raise SystemExit(f"WAV yok: {wav}")
    ses = wav_oku(wav)

    oturum, saglayici = oturum_ac(Path(a.model), a.saglayici)   # tidl istenip yoksa SystemExit verir
    ad = oturum.get_inputs()[0].name
    sabit = girdi(ses) if a.yalniz_model else None

    for _ in range(ISINMA):
        oturum.run(None, {ad: sabit if sabit is not None else girdi(ses)})

    print(f"Yük başladı: sağlayıcı={saglayici}, mod={'yalnız CNN' if a.yalniz_model else 'log-mel + CNN'}, "
          f"{a.sure:g} sn, WAV={wav.name}", flush=True)
    n = 0
    bas = time.perf_counter()
    bitis = bas + a.sure
    while time.perf_counter() < bitis:
        oturum.run(None, {ad: sabit if sabit is not None else girdi(ses)})
        n += 1
    gecen = time.perf_counter() - bas
    print(f"pencere: {n}  sure: {gecen:.2f} sn")
    print(f"pencere/sn: {n / gecen:.2f}")
    print(f"ms/pencere: {1e3 * gecen / n:.2f}")


if __name__ == "__main__":
    main()
