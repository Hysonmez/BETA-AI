import os
import sys
import subprocess

GIRDI_KLASORU = r"buoy ve deniz veri setleri\sahte veriseti"
CIKTI_KLASORU = "kesilmis_samandiralar"
PARTI_BOYUTU = 50


def kalan_dosyalari_bul():
    os.makedirs(CIKTI_KLASORU, exist_ok=True)
    tum_dosyalar = sorted(
        f for f in os.listdir(GIRDI_KLASORU)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    kalanlar = []
    for dosya in tum_dosyalar:
        cikti_adi = os.path.splitext(dosya)[0] + ".png"
        if not os.path.exists(os.path.join(CIKTI_KLASORU, cikti_adi)):
            kalanlar.append(dosya)
    return kalanlar


def parti_isle():
    import onnxruntime as ort
    from PIL import Image
    from rembg import remove, new_session

    kalanlar = kalan_dosyalari_bul()
    if not kalanlar:
        return

    parti = kalanlar[:PARTI_BOYUTU]

    # ONNX Runtime RAM kullanımını minimuma indir
    sess_opts = ort.SessionOptions()
    sess_opts.enable_cpu_mem_arena = False
    sess_opts.enable_mem_pattern = False
    sess_opts.intra_op_num_threads = 2
    sess_opts.inter_op_num_threads = 1

    # Hafif ve hızlı u2netp modeli (ilk çalışmada ~4.7 MB indirir)
    session = new_session("u2netp", sess_opts=sess_opts)

    for dosya in parti:
        girdi_yolu = os.path.join(GIRDI_KLASORU, dosya)
        cikti_adi = os.path.splitext(dosya)[0] + ".png"
        cikti_yolu = os.path.join(CIKTI_KLASORU, cikti_adi)

        print(f"İşleniyor: {dosya}", flush=True)
        try:
            with Image.open(girdi_yolu) as img:
                img = img.convert("RGB")
                img.thumbnail((800, 800))
                no_bg = remove(img, session=session)

                bbox = no_bg.getbbox()
                if bbox:
                    no_bg = no_bg.crop(bbox)

                no_bg.save(cikti_yolu)
                no_bg.close()
        except Exception as e:
            print(f"Hata ({dosya}): {e}", flush=True)
            if "allocation" in str(e).lower() or isinstance(e, MemoryError):
                print("Bellek hatası tespit edildi, işlem yenileniyor...", flush=True)
                break


def yonetici():
    while True:
        kalanlar = kalan_dosyalari_bul()
        if not kalanlar:
            print("Tüm fotoğraflar başarıyla işlendi!")
            break

        print(f"\n--- Kalan: {len(kalanlar)} | Yeni parti ({PARTI_BOYUTU} adet) başlatılıyor ---", flush=True)
        subprocess.run([sys.executable, __file__, "--worker"])


if __name__ == "__main__":
    if "--worker" in sys.argv:
        parti_isle()
    else:
        yonetici()