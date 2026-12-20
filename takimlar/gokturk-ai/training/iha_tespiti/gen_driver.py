"""Tespit veri seti üreticisi: 3B dünyayı başsız tarayıcıda açar, F2 kamerasıyla kareler çeker, YOLO etiketleri yazar.
Kullanım: python gen_driver.py RUNS FRAMES_PER_RUN [OUT]
Ayrım koşu (bölge) bazında: %70 train, %15 val, %15 test."""
import asyncio, base64, json, sys, time, random
from pathlib import Path
from playwright.async_api import async_playwright

RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
FPR = int(sys.argv[2]) if len(sys.argv) > 2 else 10
HERE = Path(__file__).resolve().parent
DUNYA = HERE.parent.parent / "src" / "3b_dunya" / "index.html"
OUT = Path(sys.argv[3] if len(sys.argv) > 3 else HERE / "dataset")
CITY = (90.0, -30.0)

def split_of(r):
    u = random.Random(1000 + r).random()
    return "train" if u < 0.70 else "val" if u < 0.85 else "test"

async def main():
    for s in ["train", "val", "test"]:
        (OUT / "images" / s).mkdir(parents=True, exist_ok=True); (OUT / "labels" / s).mkdir(parents=True, exist_ok=True)
    meta = []
    async with async_playwright() as p:
        import os
        b = await p.chromium.launch(executable_path=os.environ.get("CHROME") or None, args=["--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist", "--allow-file-access-from-files"])
        pg = await b.new_page(viewport={"width": 1000, "height": 600})
        await pg.goto(DUNYA.as_uri(), timeout=180000)
        await pg.wait_for_function("document.getElementById('boot')===null", timeout=240000)
        await pg.add_script_tag(path=str(HERE / "datagen.js"))
        print("init", await pg.evaluate("JSON.stringify(GEN.init())"), flush=True)
        t0 = time.time(); n = 0
        for r in range(RUNS):
            rr = random.Random(r)
            ang = rr.random() * 6.283
            rad = (rr.random() ** 0.5) * 820 if rr.random() < 0.8 else 820 + rr.random() * 600   # %80 şehir, %20 çevre
            rx, rz = CITY[0] + rad * __import__("math").cos(ang), CITY[1] + rad * __import__("math").sin(ang)
            sp = split_of(r)
            for f in range(FPR):
                seed = r * 10007 + f * 31 + 7
                res = await pg.evaluate(f"GEN.frame({rx},{rz},{seed})")
                name = f"run{r:03d}_f{f:03d}"
                (OUT / "images" / sp / f"{name}.jpg").write_bytes(base64.b64decode(res["img"].split(",", 1)[1]))
                (OUT / "labels" / sp / f"{name}.txt").write_text("".join(f"0 {l['cx']:.6f} {l['cy']:.6f} {l['w']:.6f} {l['h']:.6f}\n" for l in res["labels"]))
                meta.append(dict(name=name, run=r, split=sp, region=[rx, rz], cam=res["cam"], labels=res["labels"]))
                n += 1
            el = time.time() - t0
            print(f"koşu {r+1}/{RUNS} ({sp}) — {n} kare, {el/n:.2f} s/kare", flush=True)
        await b.close()
    (OUT / "meta.json").write_text(json.dumps(meta))
    (OUT / "data.yaml").write_text(f"path: {OUT}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: iha\n")

asyncio.run(main())
