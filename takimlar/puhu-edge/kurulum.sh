#!/usr/bin/env bash
set -euo pipefail
cd "${TAKIM_DIZINI:-$(dirname "$0")}"
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" python3 - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, BadZipFile
import numpy as np
from ortak import Uygulama, baslat


def kur():
    model = Path("model")
    hedef = model / "artifacts"
    with TemporaryDirectory(dir=model) as gecici:
        yeni = Path(gecici) / "yeni"
        try:
            with ZipFile(model / "artifacts.zip") as z:
                z.extractall(yeni)
        except BadZipFile:
            raise ValueError("artifacts.zip bozuk.") from None
        uygulama = Uygulama(model, False, yeni)
        uygulama.calistir(np.full((360, 640, 3), 64, np.uint8), denetle=True)
        del uygulama
        if hedef.exists():
            hedef.rename(Path(gecici) / "eski")
        yeni.rename(hedef)
        print("gecegor.onnx birleşik modelinin deneme çıkarımı başarılı.")


baslat(kur)
PY
