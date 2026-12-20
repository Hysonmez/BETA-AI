import os
import random
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter

# --- AYARLAR ---
SAMANDIRA_KLASORU = "kesilmis_samandiralar"
DENIZ_KLASORU = "deniz görüntüsü" # Alt klasörleri (train/valid) otomatik tarar
CIKTI_KLASORU = "yolo_sentetik_veriseti"

HEDEF_GORSEL_SAYISI = 3000   # Üretilecek toplam sentetik görsel sayısı
VAL_ORANI = 0.15             # %15 validation, %85 train
MIN_SAMANDIRA = 1            # Bir görselde en az şamandıra
MAX_SAMANDIRA = 3            # Bir görselde en fazla şamandıra
SINIF_ID = 0                 # YOLO class ID (0: buoy)


def kutular_cakisiyor_mu(kutu1, kutu2, bosluk=10):
    """İki (x1, y1, x2, y2) kutusunun üst üste binip binmediğini kontrol eder."""
    return not (
        kutu1[2] + bosluk < kutu2[0]
        or kutu1[0] - bosluk > kutu2[2]
        or kutu1[3] + bosluk < kutu2[1]
        or kutu1[1] - bosluk > kutu2[3]
    )


def dosya_listesi_al(klasor):
    uzantilar = {".jpg", ".jpeg", ".png"}
    return [
        str(p) for p in Path(klasor).rglob("*")
        if p.is_file() and p.suffix.lower() in uzantilar
    ]


def ana():
    samandiralar = dosya_listesi_al(SAMANDIRA_KLASORU)
    denizler = dosya_listesi_al(DENIZ_KLASORU)

    if not samandiralar:
        print(f"HATA: '{SAMANDIRA_KLASORU}' içinde şamandıra bulunamadı!")
        return
    if not denizler:
        print(f"HATA: '{DENIZ_KLASORU}' içinde deniz görüntüsü bulunamadı! Klasör yolunu kontrol et.")
        return

    print(f"Bulunan şamandıra: {len(samandiralar)} | Bulunan deniz görüntüsü: {len(denizler)}")

    for split in ("train", "val"):
        os.makedirs(os.path.join(CIKTI_KLASORU, "images", split), exist_ok=True)
        os.makedirs(os.path.join(CIKTI_KLASORU, "labels", split), exist_ok=True)

    for i in range(1, HEDEF_GORSEL_SAYISI + 1):
        deniz_yolu = random.choice(denizler)
        try:
            arkaplan = Image.open(deniz_yolu).convert("RGBA")
        except Exception:
            continue

        bg_w, bg_h = arkaplan.size
        adet = random.randint(MIN_SAMANDIRA, MAX_SAMANDIRA)
        yerlestirilen_kutular = []
        yolo_satirlari = []

        for _ in range(adet):
            samandira_yolu = random.choice(samandiralar)
            try:
                obje = Image.open(samandira_yolu).convert("RGBA")
            except Exception:
                continue

            # Perspektif uyumlu Y konumu (sadece su bölgesi: %52 ufuk - %92 ön plan)
            y_orani = random.uniform(0.52, 0.92)
            derinlik = (y_orani - 0.52) / (0.92 - 0.52)
            hedef_yukseklik = int(bg_h * (0.03 + derinlik * 0.13) * random.uniform(0.85, 1.15))
            hedef_yukseklik = max(14, hedef_yukseklik)

            en_boy = obje.width / max(1, obje.height)
            hedef_genislik = max(14, int(hedef_yukseklik * en_boy))

            if hedef_genislik >= bg_w or hedef_yukseklik >= bg_h:
                continue

            obje = obje.resize((hedef_genislik, hedef_yukseklik), Image.Resampling.LANCZOS)

            if random.random() < 0.5:
                obje = obje.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            obje = ImageEnhance.Brightness(obje).enhance(random.uniform(0.85, 1.15))
            obje = ImageEnhance.Contrast(obje).enhance(random.uniform(0.9, 1.1))

            if derinlik < 0.3:
                obje = obje.filter(ImageFilter.GaussianBlur(radius=0.6))

            for _ in range(15):
                x1 = random.randint(0, bg_w - hedef_genislik)
                y1 = int(y_orani * bg_h) - hedef_yukseklik
                y1 = max(int(bg_h * 0.48), min(y1, bg_h - hedef_yukseklik))
                yeni_kutu = (x1, y1, x1 + hedef_genislik, y1 + hedef_yukseklik)

                if not any(kutular_cakisiyor_mu(yeni_kutu, k) for k in yerlestirilen_kutular):
                    yerlestirilen_kutular.append(yeni_kutu)
                    arkaplan.alpha_composite(obje, (x1, y1))

                    x_center = (x1 + hedef_genislik / 2) / bg_w
                    y_center = (y1 + hedef_yukseklik / 2) / bg_h
                    w_norm = hedef_genislik / bg_w
                    h_norm = hedef_yukseklik / bg_h
                    yolo_satirlari.append(
                        f"{SINIF_ID} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}"
                    )
                    break

        if not yolo_satirlari:
            continue

        split = "val" if random.random() < VAL_ORANI else "train"
        dosya_adi = f"sentetik_{i:05d}"

        arkaplan.convert("RGB").save(
            os.path.join(CIKTI_KLASORU, "images", split, f"{dosya_adi}.jpg"),
            quality=92,
        )
        with open(
            os.path.join(CIKTI_KLASORU, "labels", split, f"{dosya_adi}.txt"), "w"
        ) as f:
            f.write("\n".join(yolo_satirlari))

        if i % 100 == 0 or i == HEDEF_GORSEL_SAYISI:
            print(f"Üretildi: {i}/{HEDEF_GORSEL_SAYISI}")

    yaml_icerik = f"""path: {os.path.abspath(CIKTI_KLASORU)}
train: images/train
val: images/val

names:
  0: buoy
"""
    with open(os.path.join(CIKTI_KLASORU, "data.yaml"), "w") as f:
        f.write(yaml_icerik)

    print(f"\nTamamlandı! 3000 görsellik veri seti hazır: {CIKTI_KLASORU}")


if __name__ == "__main__":
    ana()