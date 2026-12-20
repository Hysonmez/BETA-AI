"""egit.py'yi COCO yolox_nano yerine verilen bir modelin ağırlıklarından başlatır (ince ayar).

egit.py'ye dokunmadan (duraklatılmış bir eğitim onu kullanıyor) ağırlık yükleyicisini değiştirir.
Kullanım: python egitim/ince_ayar.py --baslangic egitim/cikti/<model>/en_iyi.pth <egit.py argümanları>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import egit  # noqa: E402

if __name__ == "__main__":  # veri yükleyici işçileri bu dosyayı yeniden içe aktarır: koruma şart
    i = sys.argv.index("--baslangic")
    BASLANGIC = Path(sys.argv[i + 1])
    del sys.argv[i:i + 2]
    _ozgun = egit.on_egitim_yukle
    egit.on_egitim_yukle = lambda model, yol: _ozgun(model, BASLANGIC)
    print(f"başlangıç ağırlığı: {BASLANGIC}", flush=True)
    egit.main()
