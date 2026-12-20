"""SITL'deki aracın izini (konum, irtifa, mod) CSV'ye yazar; hat takibinin sonradan çizilip doğrulanması için.

Ayrı MAVLink kapısından bağlanır (SERIAL2, tcp 5763), karar katmanının bağlantısına dokunmaz.
  python3 sitl/iz_kaydet.py --sure 300 --cikti iz.csv
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mavlink_mini import MavlinkGonderici  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baglanti", default="tcp:127.0.0.1:5763")
    ap.add_argument("--sure", type=float, default=300.0)
    ap.add_argument("--hz", type=float, default=5.0)
    ap.add_argument("--cikti", default="iz.csv")
    a = ap.parse_args()

    mav = MavlinkGonderici(a.baglanti)
    mav.heartbeat()
    mav.telemetri_baslat(hz=a.hz)
    t = mav.telemetri
    bas = time.time()
    son_istek = 0.0
    with open(a.cikti, "w", encoding="utf-8") as f:
        f.write("zaman_s,enlem,boylam,irtifa_goreli_m,yon_derece,hiz_mps,mod,silahli,ev_enlem,ev_boylam\n")
        while time.time() - bas < a.sure:
            if time.time() - son_istek > 2.0:
                mav.heartbeat()
                if t.ev_enlem is None:
                    mav.telemetri_baslat(hz=a.hz)
                son_istek = time.time()
            if t.taze():
                f.write(f"{time.time() - bas:.2f},{t.enlem:.7f},{t.boylam:.7f},{t.irtifa_goreli:.2f},{t.yon:.1f},"
                        f"{t.hiz:.2f},{t.mod},{int(t.silahli)},{t.ev_enlem},{t.ev_boylam}\n")
                f.flush()
            time.sleep(1.0 / a.hz)
    print(f"iz yazıldı: {a.cikti}")


if __name__ == "__main__":
    main()
