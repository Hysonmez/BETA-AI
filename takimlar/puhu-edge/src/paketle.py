"""Derleme bilgisayarında model/artifacts/gecegor dizinlerini paketle."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

AGLAR = ("gecegor",)


def sha256(yol):
    return hashlib.sha256(yol.read_bytes()).hexdigest()


def incele(klasor, toplam):
    """TI 11 alt grafiklerini ve bunlara ait ikili dosya çiftlerini doğrula."""
    sayilar = iter(map(int, (klasor / "allowedNode.txt").read_text().split()))
    grup = next(sayilar, 0)
    dugumler = set()
    for _ in range(grup):
        adet = next(sayilar, 0)
        if not 0 < adet <= toplam:
            raise ValueError(f"Geçersiz alt grafik uzunluğu: {klasor}")
        for _ in range(adet):
            i = next(sayilar, -1)
            if not 0 <= i < toplam or i in dugumler:
                raise ValueError(f"Geçersiz düğüm: {klasor}")
            dugumler.add(i)
    if grup < 1 or next(sayilar, None) is not None:
        raise ValueError(f"Geçersiz allowedNode.txt: {klasor}")
    meta = klasor / "onnxrtMetaData.txt"
    adlar = {s.split("=", 1)[1] for s in meta.read_text().splitlines() if ":subGraphName=" in s}
    aglar = list(klasor.glob("*_tidl_net.bin"))
    girisler = list(klasor.glob("*_tidl_io_*.bin"))
    if (len(adlar) != grup or len(aglar) != grup or len(girisler) != grup
            or {p.name.removesuffix("_tidl_net.bin") for p in aglar} != adlar
            or {p.name.split("_tidl_io_")[0] for p in girisler} != adlar
            or any(not p.is_file() or not p.stat().st_size for p in aglar + girisler)):
        raise ValueError(f"TIDL alt grafik dosyaları eksik veya tutarsız: {klasor}")
    return len(dugumler)


def dogrula(model, kok, ad):
    ozet = json.loads((kok / "ozet.json").read_text())
    if not isinstance(ozet, dict) or set(ozet) != set(AGLAR):
        raise ValueError("ozet.json gecegor ağının derleme bilgisini içermeli.")
    bilgi = ozet[ad]
    if (not isinstance(bilgi, dict)
            or any(type(bilgi.get(k)) is not int or bilgi[k] < 0 for k in ("c7x", "cpu"))
            or bilgi.get("onnx_sha256") != sha256(model / f"{ad}.onnx")
            or incele(kok / ad, bilgi["c7x"] + bilgi["cpu"]) != bilgi["c7x"]):
        raise ValueError(f"{ad} için derleme özeti veya ONNX özeti uyuşmuyor.")
    print(f"{ad} derleme planı | C7x {bilgi['c7x']} düğüm | CPU {bilgi['cpu']} düğüm",
          flush=True)


def paketle(model):
    import onnx  # Kartta gerekmez.
    kok = model / "artifacts"
    ozet = {}
    for ad in AGLAR:
        yol = model / f"{ad}.onnx"
        toplam = len(onnx.load(yol).graph.node)
        n = incele(kok / ad, toplam)
        ozet[ad] = dict(c7x=n, cpu=toplam-n, onnx_sha256=sha256(yol))
    (kok / "ozet.json").write_text(json.dumps(ozet, indent=2) + "\n")
    with ZipFile(model / "artifacts.zip", "w", ZIP_DEFLATED) as z:
        z.write(kok / "ozet.json", "ozet.json")
        for ad in AGLAR:
            for p in sorted((kok / ad).iterdir()):
                if (p.name in ("allowedNode.txt", "onnxrtMetaData.txt")
                        or p.match("*_tidl_net.bin") or p.match("*_tidl_io_*.bin")):
                    z.write(p, p.relative_to(kok))


if __name__ == "__main__":
    try:
        paketle(Path(__file__).resolve().parents[1] / "model")
    except ImportError:
        raise SystemExit("Paketleme için onnx modülü gerekiyor.") from None
    except OSError as hata:
        raise SystemExit(f"Dosya okunamadı veya yazılamadı: {hata.filename}") from None
    except ValueError as hata:
        raise SystemExit(f"Paketleme hatası: {hata}") from None
