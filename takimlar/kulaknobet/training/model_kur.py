#!/usr/bin/env python3
"""Install a trained + compiled model into the team folder (models live in the repo; no HuggingFace).

  python training/model_kur.py --egitim run/ \
      --derleme-ozet ~/t3/artifacts/kulaknobet_int8_derleme_ozet.json \
      --karsilastirma ~/t3/artifacts/karsilastirma.json

Refuses unless
  * the compile gate passed (1 subgraph, all nodes offloaded)          - derle.py summary
  * the host-emulation gate passed (F1 gap <= 2 pts, cosine >= 0.99)   - tidl_karsilastir.py report
  * both were made with the SAME compiled ONNX (sha256), and
  * normalizasyon.json / esik.json of the training run carry the same model_kimligi as that ONNX.
Then writes:  model/model.onnx, model/tidl_artifacts/ (without TIDL debug dirs), model/SHA256SUMS, model/README.md,
              src/normalizasyon.json, src/esik.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

BURASI = Path(__file__).resolve().parent
sys.path.insert(0, str(BURASI))

ATLA = {"tempDir"}                          # TIDL debug output (large, not needed at runtime)
ATLA_UZANTI = {".log", ".svg", ".dot"}


def sha256(yol: Path) -> str:
    return hashlib.sha256(yol.read_bytes()).hexdigest()


def kur(egitim: Path, derleme_ozet: Path, karsilastirma: Path, takim: Path) -> str:
    from derle import derlenen_onnx, kapi_dogrula
    ozet = kapi_dogrula(derleme_ozet, karsilastirma)
    onnx_yolu = derlenen_onnx(derleme_ozet)
    n = json.loads((egitim / "normalizasyon.json").read_text(encoding="utf-8"))
    e = json.loads((egitim / "esik.json").read_text(encoding="utf-8"))
    kimlikler = {ozet.get("model_kimligi", ""), n.get("model_kimligi", ""), e.get("model_kimligi", "")}
    if len(kimlikler) != 1 or "" in kimlikler:
        raise SystemExit(f"model ids differ or are missing: onnx={ozet.get('model_kimligi')!r} "
                         f"norm={n.get('model_kimligi')!r} esik={e.get('model_kimligi')!r}")
    kimlik = kimlikler.pop()
    art_kaynak = Path(ozet["artifacts"])
    if not any(art_kaynak.glob("*tidl_net.bin")):
        raise SystemExit(f"no *tidl_net.bin in {art_kaynak}")
    k = json.loads(Path(karsilastirma).read_text(encoding="utf-8"))

    model = takim / "model"
    model.mkdir(exist_ok=True)
    hedef_art = model / "tidl_artifacts"
    if hedef_art.exists():
        shutil.rmtree(hedef_art)        # replaced as a whole: never mix artifacts of two compiles
    shutil.copytree(art_kaynak, hedef_art,
                    ignore=lambda d, adlar: [a for a in adlar if a in ATLA or Path(a).suffix in ATLA_UZANTI])
    shutil.copy2(onnx_yolu, model / "model.onnx")
    for ad in ("normalizasyon.json", "esik.json"):
        shutil.copy2(egitim / ad, takim / "src" / ad)

    dosyalar = [model / "model.onnx"] + sorted(p for p in hedef_art.rglob("*") if p.is_file())
    (model / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(model).as_posix()}\n" for p in dosyalar),
                                      encoding="utf-8", newline="\n")
    toplam = sum(p.stat().st_size for p in dosyalar)
    (model / "README.md").write_text(f"""# model/

Dosyalar `training/model_kur.py` tarafından yazılır; elle değiştirmeyin.

- `model.onnx`: derlenen ONNX grafiğinin kendisi (opset 13, giriş `giris` 1×1×96×64, çıkış `logit` 2)
- `tidl_artifacts/`: TIDL INT8 artefaktları — edgeai-tidl-tools {ozet.get('araclar', {}).get('etiket', '11_00_06_00')}, SOC=am67a
- `SHA256SUMS`: bütünlük özetleri (`sha256sum -c SHA256SUMS`)

| | |
|---|---|
| model_kimligi | `{kimlik}` |
| Alt grafik / aktarılan düğüm | {ozet.get('alt_grafik')} / {ozet.get('aktarilan_dugum')} of {ozet.get('toplam_dugum')} |
| F1 FP32 / INT8 (host emülasyonu, {k.get('split')}, n={k.get('pencere')}) | {k.get('f1_fp32', 0):.4f} / {k.get('f1_int8', 0):.4f} (fark {k.get('f1_bosluk_puan', 0):.2f} puan) |
| Logit kosinüs | {k.get('logit_kosinus', 0):.4f} |
| Toplam boyut | {toplam / 1e6:.2f} MB |
""", encoding="utf-8", newline="\n")
    print(f"installed model {kimlik}: {len(dosyalar)} files, {toplam / 1e6:.2f} MB in {model}")
    return kimlik


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--egitim", type=Path, required=True, help="egit.py output folder")
    ap.add_argument("--derleme-ozet", type=Path, required=True)
    ap.add_argument("--karsilastirma", type=Path, required=True, help="tidl_karsilastir.py report")
    ap.add_argument("--takim", type=Path, default=BURASI.parent)
    a = ap.parse_args()
    kur(a.egitim, a.derleme_ozet, a.karsilastirma, a.takim)
    return 0


if __name__ == "__main__":
    sys.exit(main())
