import argparse
import html
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from plakaoku.pipeline import PlatePipeline
from plakaoku.plates import levenshtein

imageSuffixes = (".jpg", ".jpeg", ".png")


def nearest(text, known):
    if not known or text in known: return text, False
    best = min(known, key=lambda k: levenshtein(k, text))
    return (best, True) if levenshtein(best, text) <= 2 else (text, False)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Kameradan çekilen kareler için etiket ÖNERİR (model kutu ve metin önerir, insan doğrular). Çıktı test seti "
                                                 "biçimindedir; inceleme.html her kareyi önerilen kutu ve metinle gösterir. Model kaçırdığı plakayı öneremez: "
                                                 "--beklenen ile kare başına plaka sayısını verin, uymayan kareler kontrol_listesi.txt'ye yazılır ve elle etiketlenir")
    parser.add_argument("kareler", help="çekilen karelerin klasörü (src/canli.py --kaydet çıktısı)")
    parser.add_argument("cikti", help="test seti kökü (goruntuler/, etiketler/, metinler/ eklenir)")
    parser.add_argument("--plakalar", default="", help="basılan kurmaca plakaların listesi (baski.py'nin plakalar.txt dosyası)")
    parser.add_argument("--beklenen", type=int, default=-1, help="her karede görünmesi gereken plaka sayısı (-1 = denetleme)")
    parser.add_argument("--on-ek", default="saha", help="dosya adı ön eki (küçük harf, rakam, alt çizgi)")
    args = parser.parse_args(argv)
    out = Path(args.cikti)
    for name in ("goruntuler", "etiketler", "metinler"): (out / name).mkdir(parents=True, exist_ok=True)
    known = set(Path(args.plakalar).read_text(encoding="utf-8").split()) if args.plakalar else set()
    pipeline, cards, review = PlatePipeline(engine="auto"), [], []
    paths = sorted(p for p in Path(args.kareler).iterdir() if p.suffix.lower() in imageSuffixes)
    start = len(list((out / "goruntuler").glob(f"{args.on_ek}_*")))
    for index, path in enumerate(paths, start + 1):
        frame = cv2.imread(str(path))
        height, width = frame.shape[:2]
        plates, _ = pipeline.process(frame)
        name, rows, texts, flags = f"{args.on_ek}_{index:03d}", [], [], []
        for plate in plates:
            text, fixed = nearest(plate.plate or plate.raw, known)
            x1, y1, x2, y2 = plate.box
            rows.append(f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} {(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
            texts.append(text)
            if fixed: flags.append(f"{plate.plate or plate.raw} listeye göre {text} yapıldı")
            if known and text not in known: flags.append(f"{text or 'okunamadı'} listede yok")
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (60, 220, 80), 2)
        if args.beklenen >= 0 and len(plates) != args.beklenen: flags.append(f"{len(plates)} plaka bulundu, {args.beklenen} bekleniyordu")
        cv2.imwrite(str(out / "goruntuler" / f"{name}.jpg"), cv2.imread(str(path)), [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out / "etiketler" / f"{name}.txt").write_text("".join(r + "\n" for r in rows), encoding="utf-8", newline="\n")
        (out / "metinler" / f"{name}.txt").write_text("".join(t + "\n" for t in texts), encoding="utf-8", newline="\n")
        cv2.imwrite(str(out / f"_{name}.jpg"), cv2.resize(frame, (640, round(640 * height / width))), [cv2.IMWRITE_JPEG_QUALITY, 80])
        if flags: review.append(f"{name}: " + "; ".join(flags))
        cards.append(f"<figure><img src='_{name}.jpg'><figcaption><b>{name}</b> · {html.escape(', '.join(texts) or 'plaka yok')}"
                     + (f"<br><span>{html.escape('; '.join(flags))}</span>" if flags else "") + "</figcaption></figure>")
    pipeline.close()
    (out / "inceleme.html").write_text("<!doctype html><meta charset='utf-8'><title>Etiket incelemesi</title><style>body{font-family:sans-serif;background:#111;color:#eee}"
                                       "figure{display:inline-block;margin:8px;width:640px}img{width:100%}span{color:#ffb74d}</style>" + "".join(cards), encoding="utf-8", newline="\n")
    (out / "kontrol_listesi.txt").write_text("".join(r + "\n" for r in review), encoding="utf-8", newline="\n")
    print(f"{len(paths)} kare etiketlendi; elle bakılacak {len(review)} kare kontrol_listesi.txt'de. inceleme.html'i açıp HER kareyi doğrulayın, "
          f"sonra _*.jpg, inceleme.html ve kontrol_listesi.txt dosyalarını silin")
    return 0


if __name__ == "__main__":
    sys.exit(main())
