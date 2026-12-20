"""16 bit TIDL haritası ile aynı ağın CPU FP32 haritası arasındaki korelasyon (kartta; korelasyon_tidl16_fp32.csv).

test-seti/'nin ilk N görüntüsü (kategori içinde sıra numarasına göre) iki ayrı süreçte işlenir:
(1) TIDL (C7x, model/tidl16_pcbN/tidl*), (2) yalnız CPU (aynı ONNX parçaları, TIDL klasörleri yok sayılır).
64x64 haritalar /tmp'ye .npz yazılır; sonuç görüntü başına Pearson korelasyonunun ortalaması ve en küçüğü. Etiket kullanılmaz.
18.12.2026 ölçümü kart oturumundaki harita.py + kor.py ile yapıldı; bu dosya ikisinin birleşik hâlidir.

    sudo -E python3 docs/kanit/uret/harita_kor.py --kategori pcb3 --n 10      # takım klasöründen, kurulum.sh sonrası
"""
import argparse, json, subprocess, sys
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[3]  # takım klasörü (docs/kanit/uret/ -> ../../..)


def haritalar(kat: str, n: int, cpu: bool, cikis: Path):
    sys.path.insert(0, str(KOK / "src"))
    import cikarim as c
    from PIL import Image
    if cpu:  # TIDL klasörlerini yok say: bütün parçalar CPUExecutionProvider ile
        orj = c.oturum_ac_tek
        c.oturum_ac_tek = lambda o, t, ip, k=1: orj(o, None, ip, k)
    onnx, yan, tidl = c.model_bul(KOK / "model", "tidl16", kat)
    yan = json.loads(yan.read_text())
    ot, calisma = c.oturum_ac(onnx, None if cpu else tidl, 4 if cpu else 0)
    g = sorted([q for q in (KOK / "test-seti" / "goruntuler").iterdir() if q.stem.startswith(kat + "_")],
               key=lambda q: (c.sira_no(q.stem), q.stem))[:n]
    H = {}
    for q in g:
        x = np.asarray(Image.open(q).convert("RGB").resize((256, 256), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None]
        H[q.stem] = np.asarray(c.cpu_harita(*ot.run(None, {ot.get_inputs()[0].name: x}), yan), np.float32)
    np.savez(cikis, **H)
    print(kat, calisma, len(H), file=sys.stderr)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--kategori", required=True)
    a.add_argument("--n", type=int, default=10)
    a.add_argument("--mod", choices=["tidl", "cpu"])  # iç kullanım (alt süreç)
    a.add_argument("--cikis", type=Path)
    o = a.parse_args()
    if o.mod:
        return haritalar(o.kategori, o.n, o.mod == "cpu", o.cikis)
    yol = {m: Path(f"/tmp/harita_{o.kategori}_{m}.npz") for m in ("tidl", "cpu")}
    for m in ("tidl", "cpu"):  # ayrı süreç: C7x oturumu kapanmadan CPU oturumu açılmasın
        subprocess.run([sys.executable, __file__, "--kategori", o.kategori, "--n", str(o.n), "--mod", m,
                        "--cikis", str(yol[m])], check=True)
    t, c = np.load(yol["tidl"]), np.load(yol["cpu"])
    k = [float(np.corrcoef(t[a_].ravel(), c[a_].ravel())[0, 1]) for a_ in sorted(t.files)]
    print(f"{o.kategori},{len(k)},{np.mean(k):.4f},{np.min(k):.4f}")  # pcb,n,kor_ort,kor_min


if __name__ == "__main__":
    main()
