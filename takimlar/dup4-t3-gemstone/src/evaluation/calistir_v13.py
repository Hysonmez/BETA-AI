"""Hazırlık çalıştırıcısı. olcum/calistir.py hâlâ degerlendir.sh çağırır.

    py -3 src/evaluation/calistir_v13.py --test-seti test-seti --cikti <klasör>
"""

import argparse
import os
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(KOK / "src"))

from evaluation.runner import calistir, gercek_agac


def main(argv=None):
    ayrica = argparse.ArgumentParser()
    ayrica.add_argument("--test-seti", default=os.environ.get("TEST_SETI"))
    ayrica.add_argument("--cikti", default=os.environ.get("CIKTI_DIZINI"))
    ayrica.add_argument("--model", default=os.environ.get("MODEL_DIZINI"))
    argumanlar = ayrica.parse_args(argv)
    if not argumanlar.test_seti or not argumanlar.cikti:
        print("TEST_SETI ve CIKTI_DIZINI gerekli", file=sys.stderr)
        return 2
    test_koku, model_koku, recete_yolu = gercek_agac()
    if argumanlar.test_seti:
        test_koku = Path(argumanlar.test_seti)
    if argumanlar.model:
        model_koku = Path(argumanlar.model)
    recete = None
    if recete_yolu.is_file():
        import json
        recete = json.loads(recete_yolu.read_text(encoding="utf-8"))
    kod = calistir(test_koku, argumanlar.cikti, model_koku, recete)
    print("degerlendirme durdu" if kod else "sonuc.json yazıldı", file=sys.stderr)
    return kod


if __name__ == "__main__":
    sys.exit(main())
