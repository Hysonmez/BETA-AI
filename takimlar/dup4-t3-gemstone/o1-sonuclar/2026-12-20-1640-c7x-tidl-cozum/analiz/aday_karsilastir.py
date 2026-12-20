"""Kilitlenen bas16 artefaktini A ve B adaylariyla alt graf duzeyinde karsilastirir. Dosyalar yalniz okunur.

Kullanim: py -3 aday_karsilastir.py <cikti.json> ad=<artifacts_klasoru>=<derleme_logu> [...]
"""

import collections
import hashlib
import json
import re
import sys
from pathlib import Path


def sha(yol):
    return hashlib.sha256(Path(yol).read_bytes()).hexdigest()


def alt_graflar(yol):
    sayilar = [int(x) for x in Path(yol).read_text().split()]
    adet, i, sonuc = sayilar[0], 1, []
    for _ in range(adet):
        n = sayilar[i]
        sonuc.append(sayilar[i + 1:i + 1 + n])
        i += 1 + n
    return sonuc


def katmanlar(net_log):
    sonuc = []
    for satir in Path(net_log).read_text(encoding="utf-8", errors="replace").splitlines():
        parca = [x.strip() for x in satir.split("|")]
        if len(parca) > 10 and parca[0].isdigit():
            sonuc.append({"tur": parca[1], "cikis": parca[2], "giris_nchw": parca[8].split(), "cikis_nchw": parca[9].split()})
    return sonuc


def surumler(log):
    metin = Path(log).read_text(encoding="utf-8", errors="replace")
    metin = re.sub(r"\x1b\[[0-9;]*m", "", metin)
    sonuc = {}
    for anahtar in ("TIDL Tools Version", "C7x Firmware Version", "Runtime Version", "Model Opset Version"):
        m = re.search(r"\|\s*" + re.escape(anahtar) + r"\s*\|\s*([^|\s]+)\s*\|", metin)
        sonuc[anahtar] = m.group(1) if m else None
    m = re.search(r"ek=(\{.*\})", metin)
    sonuc["ek_secenekler"] = json.loads(m.group(1)) if m else None
    return sonuc


cikti, *girisler = sys.argv[1:]
rapor = {}
for giris in girisler:
    ad, klasor, log = giris.split("=", 2)
    klasor = Path(klasor)
    graflar = alt_graflar(klasor / "allowedNode.txt")
    aday = {"model_sha256": (klasor / "sha256.txt").read_text().strip(), "derleme": surumler(log), "alt_graflar": []}
    for i, dugumler in enumerate(graflar):
        net = klasor / "subgraph_{0}_tidl_net.bin".format(i)
        io = klasor / "subgraph_{0}_tidl_io_1.bin".format(i)
        kat = katmanlar(klasor / "tempDir" / "subgraph_{0}_tidl_net.bin_netLog.txt".format(i))
        veri = [k for k in kat if k["tur"] == "TIDL_DataLayer"]
        aday["alt_graflar"].append({
            "onnx_dugum": len(dugumler),
            "onnx_dugum_ilk_son": [min(dugumler), max(dugumler)],
            "tidl_katman": len(kat),
            "katman_turleri": dict(sorted(collections.Counter(k["tur"] for k in kat).items())),
            "girisler": [k["cikis"] for k in veri if k["giris_nchw"] and k["giris_nchw"][0] == "0"],
            "cikislar": [k["cikis"] for k in veri if k["cikis_nchw"] and k["cikis_nchw"][0] == "0"],
            "dikkat_katmani": sum("/attn/" in k["cikis"] for k in kat),
            "katman_imzasi": hashlib.sha256("\n".join(k["tur"] + " " + k["cikis"] for k in kat).encode()).hexdigest(),
            "onnx_dugum_imzasi": hashlib.sha256(" ".join(map(str, sorted(dugumler))).encode()).hexdigest(),
            "net_sha256": sha(net), "net_bayt": net.stat().st_size,
            "io_sha256": sha(io), "io_bayt": io.stat().st_size,
        })
    rapor[ad] = aday

adlar = list(rapor)
kiyas = {}
for i, x in enumerate(adlar):
    for y in adlar[i + 1:]:
        for n, (gx, gy) in enumerate(zip(rapor[x]["alt_graflar"], rapor[y]["alt_graflar"])):
            kiyas["{0}~{1} subgraph_{2}".format(x, y, n)] = {
                "ayni_onnx_dugumleri": gx["onnx_dugum_imzasi"] == gy["onnx_dugum_imzasi"],
                "ayni_tidl_katmanlari": gx["katman_imzasi"] == gy["katman_imzasi"],
                "ayni_io_bin": gx["io_sha256"] == gy["io_sha256"],
                "ayni_net_bin": gx["net_sha256"] == gy["net_sha256"],
            }
rapor["kiyas"] = kiyas
Path(cikti).write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
for ad in adlar:
    d = rapor[ad]["derleme"]
    print(ad, d["TIDL Tools Version"], d["C7x Firmware Version"], d["Runtime Version"],
          [(g["onnx_dugum"], g["tidl_katman"], g["dikkat_katmani"], g["girisler"][:2], g["cikislar"][:3]) for g in rapor[ad]["alt_graflar"]])
for k, v in kiyas.items():
    print(k, v)
