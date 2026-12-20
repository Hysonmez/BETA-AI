import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plaka import capFont, fontFiles, groups, plateMm, randomPlate, renderPlate

paperMm = {"a4": (297.0, 210.0), "a3": (420.0, 297.0)}
dpi = 300


def main(argv=None):
    parser = argparse.ArgumentParser(description="Gerçek kamera çekimi için kurmaca plakaları baskıya hazırlar (PDF). Plakalar rastgele üretilir ya da --plaka ile "
                                                 "verilir; gerçek bir araca ait değildir. Yanına plakalar.txt (metin listesi) yazılır")
    parser.add_argument("--cikti", default="kurmaca_plakalar.pdf")
    parser.add_argument("--adet", type=int, default=12, help="rastgele üretilecek plaka sayısı")
    parser.add_argument("--plaka", action="append", default=[], help="belirli bir plaka metni (birden çok kez verilebilir)")
    parser.add_argument("--olcek", type=float, default=0.5, help="gerçek boyuta (520x110 mm) oran; 0,5 = 260x55 mm")
    parser.add_argument("--kagit", default="a4", choices=sorted(paperMm))
    parser.add_argument("--tohum", type=int, default=1)
    args = parser.parse_args(argv)
    rng = np.random.default_rng(args.tohum)
    texts = ["".join(groups(t)) for t in args.plaka] + [randomPlate(rng) for _ in range(max(0, args.adet - len(args.plaka)))]
    pageW, pageH = (round(v / 25.4 * dpi) for v in paperMm[args.kagit])
    plateW, plateH = (round(v * args.olcek / 25.4 * dpi) for v in plateMm)
    margin, gap = round(12 / 25.4 * dpi), round(14 / 25.4 * dpi)
    if plateW > pageW - 2 * margin: raise SystemExit(f"plaka {args.kagit} kâğıda sığmıyor; --olcek değerini küçültün ya da --kagit a3 seçin")
    perPage = max(1, (pageH - 2 * margin + gap) // (plateH + gap))
    pages, note = [], capFont(fontFiles[0], round(3.2 / 25.4 * dpi))
    for start in range(0, len(texts), perPage):
        page = Image.new("RGB", (pageW, pageH), "white")
        draw = ImageDraw.Draw(page)
        for row, text in enumerate(texts[start:start + perPage]):
            top = margin + row * (plateH + gap)
            plate = Image.fromarray(renderPlate(text, 4.0, fontFiles[row % 2])[:, :, ::-1]).resize((plateW, plateH), Image.LANCZOS)
            page.paste(plate, ((pageW - plateW) // 2, top))
            draw.text((pageW // 2, top + plateH + round(5 / 25.4 * dpi)), f"kurmaca test plakası · {text} · ölçek {args.olcek:g}", font=note, fill=(120, 120, 120), anchor="ms")
        pages.append(page)
    out = Path(args.cikti)
    out.parent.mkdir(parents=True, exist_ok=True)
    pages[0].save(out, "PDF", resolution=dpi, save_all=True, append_images=pages[1:])
    out.with_name("plakalar.txt").write_text("".join(t + "\n" for t in texts), encoding="utf-8", newline="\n")
    print(f"{len(texts)} plaka, {len(pages)} sayfa: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
