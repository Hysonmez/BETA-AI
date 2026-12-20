"""TIDL kullanılabilirliğini okur. Yoksa CPU yolu kalır. Kart başarısı yazılmaz."""

import json
import sys


def tidl_durumu():
    try:
        import onnxruntime as ort
    except ImportError:
        return {
            "onnxruntime": False,
            "saglayicilar": [],
            "tidl_listelendi": False,
            "tidl_aktif": False,
            "cpu_yolu": False,
            "neden": "onnxruntime_yok",
        }
    saglayicilar = list(ort.get_available_providers())
    tidl = "TIDLExecutionProvider" in saglayicilar
    return {
        "onnxruntime": True,
        "saglayicilar": saglayicilar,
        "tidl_listelendi": tidl,
        "tidl_aktif": False,
        "cpu_yolu": "CPUExecutionProvider" in saglayicilar,
        "neden": None if tidl else "tidl_kullanici_alani_yok",
        "not": "TIDL listelense bile derleme ve kart ölçümü ayrıca gerekir. Bu kayıt hızlandırıcı başarısı değildir.",
    }


def main():
    print(json.dumps(tidl_durumu(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
