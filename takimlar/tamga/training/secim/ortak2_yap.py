"""ortak2.json (Aracı B'nin seçim seti) → YOLO dizini. DUT val/test zip'leri HF'den, OI kareleri S3'ten."""
import json, sys, os, zipfile, hashlib, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
js, cik = Path(sys.argv[1]), Path(sys.argv[2]); d = json.load(open(js))
(cik / "goruntuler").mkdir(parents=True, exist_ok=True); (cik / "etiketler").mkdir(exist_ok=True); (cik / "siniflar.txt").write_text("dron\n")
print("kategoriler", d.get("categories"))
SHA = {"val": "238be0ceb3e7c5be6711ee3247e49df2750d52f91f54f5366c68bebac112ebf8", "test": "a671989a01cff98c684aeb084e59b86f4152c50499d86152eb970a9fc7fb1cbe"}
zf = {}
for b, h in SHA.items():
    z = Path(f"/content/dut_{b}.zip")
    if not z.exists(): urllib.request.urlretrieve(f"https://huggingface.co/datasets/aegean-ai/dut-anti-uav/resolve/main/detection/{b}.zip", z)
    s = hashlib.sha256(z.read_bytes()).hexdigest(); assert s == h, (b, s); print(b, "sha tamam")
    zf[b] = zipfile.ZipFile(z); zf[b + "_ad"] = {n.split("/img/")[-1]: n for n in zf[b].namelist() if "/img/" in n}
ann = {}
for a in d["annotations"]: ann.setdefault(a["image_id"], []).append(a["bbox"])
def oi(ad):
    for k in ("train", "validation", "test"):
        try: return urllib.request.urlopen(f"https://s3.amazonaws.com/open-images-dataset/{k}/{ad}", timeout=60).read()
        except Exception: pass
    return None
def isle(i):
    f = i["file_name"]; ad = f.replace("/", "_")
    if f.startswith("dut/"):
        b = f.split("/")[1]; veri = zf[b].read(zf[b + "_ad"][f.split("/img/")[-1]])
    else: veri = oi(Path(f).name)
    if veri is None: return "eksik"
    p = cik / "goruntuler" / ad; p.write_bytes(veri); W, H = Image.open(p).size
    w0, h0 = i["width"], i["height"]; uy = "" if (W, H) == (w0, h0) else "boyut"
    (cik / "etiketler" / (Path(ad).stem + ".txt")).write_text("".join(
        f"0 {(x + w / 2) / w0:.6f} {(y + h / 2) / h0:.6f} {w / w0:.6f} {h / h0:.6f}\n" for x, y, w, h in ann.get(i["id"], [])))
    return uy or "tamam"
dut = [i for i in d["images"] if i["file_name"].startswith("dut/")]; diger = [i for i in d["images"] if i not in dut]
from collections import Counter
c = Counter(isle(i) for i in dut)
with ThreadPoolExecutor(16) as ex: c.update(ex.map(isle, diger))
print("ORTAK2", dict(c), "kare", len(os.listdir(cik / "goruntuler")), "dronlu", sum(1 for i in d["images"] if i["id"] in ann))
