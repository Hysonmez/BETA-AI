from pathlib import Path

imageSuffixes = (".jpg", ".jpeg", ".png")


def lines(path):
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def loadSamples(root, limit=0):
    root = Path(root)
    images = sorted(p for p in (root / "goruntuler").iterdir() if p.suffix.lower() in imageSuffixes)
    if not images: raise ValueError(f"{root / 'goruntuler'}: görüntü yok")
    samples = []
    for path in images[:limit] if limit else images:
        rows = [[float(v) for v in line.split()] for line in lines(root / "etiketler" / f"{path.stem}.txt")]
        texts = [t.replace(" ", "").upper() for t in lines(root / "metinler" / f"{path.stem}.txt")]
        if len(rows) != len(texts): raise ValueError(f"{path.name}: {len(rows)} etiket satırı var, {len(texts)} plaka metni var; satırlar birebir eşleşmeli")
        if any(len(r) != 5 for r in rows): raise ValueError(f"{path.name}: etiket satırı 'sinif x_merkez y_merkez genislik yukseklik' olmalı")
        samples.append({"name": path.name, "path": path, "norm": [r[1:] for r in rows], "texts": texts})
    return samples


def pixelBoxes(norm, width, height):
    return [[(x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height] for x, y, w, h in norm]
