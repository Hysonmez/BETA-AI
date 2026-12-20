# test-seti/

Jüri Heyeti'nin modeli test etmesi için hazırlanmış 260 görüntülük nesne tespiti test seti. Biçim: [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats), nesne tespiti (`goruntuler/`, `etiketler/` YOLO biçiminde, `siniflar.txt`). Bu görüntüler modelin eğitiminde, doğrulamasında ve INT8 kalibrasyonunda **kullanılmamıştır**.

| Sınıf | hatchback | kamyon | minibus | panelvan | pickup | sedan | suv |
|---|---|---|---|---|---|---|---|
| Nesne sayısı | 50 | 29 | 31 | 26 | 52 | 38 | 34 |

## Kaynak ve lisans

- Görüntüler: [Google Open Images V7](https://storage.googleapis.com/openimages/web/index.html) doğrulama ve test bölümleri, **CC BY 2.0**. Her görüntünün başlığı, yazarı, kaynak bağlantısı ve lisansı [`kaynaklar.csv`](kaynaklar.csv) dosyasındadır.
- Kutular ve sınıf etiketleri: Open Images etiketlerinden türetilmiştir; Open Images etiketleri Google LLC tarafından **CC BY 4.0** ile yayımlanmıştır.
- Bu klasördeki görüntüler repodaki MIT lisansı kapsamında değildir, kendi lisanslarına tabidir.
- Yapılan değişiklikler: uzun kenar 640 piksele küçültüldü, plaka ve yüzler bulanıklaştırıldı, dosyalar yeniden adlandırıldı.

## Neden ayrı bir kaynak

Eğitim veri setinin kendi test bölümü kullanılmadı. Görsel özet taramasında (`training/sizinti_tara.py`) o bölümün %22'sinin eğitim ve doğrulama görüntülerinin yakın kopyası olduğu ve bazı kaynakların aynı videodan alınmış kareler içerdiği görüldü. Ayrıca bazı görüntülerin herkese açık yayımlanma hakkı doğrulanamadı. Bu yüzden bağımsız ve lisansı açık bir kaynak seçildi.

## Nasıl hazırlandı

1. **Seçim (`training/oi_sec.py`):** Tek araç kutusu içeren görüntüler alındı. Kutular Open Images'ta insanlar tarafından çizilmiştir. Sınıf, insanlarca doğrulanmış görüntü etiketlerinden (Hatchback, Sedan, Sport utility vehicle, Pickup truck, Minibus, Van, Truck) kurallı olarak türetildi; modelin tahminleri kullanılmadı.
2. **Eğitim verisiyle çakışma:** Open Images kimliği ve görsel özetle (dHash, Hamming ≤ 10, aynalanmış haller dahil) karşılaştırıldı. Eğitim verisine benzeyen 23 görüntü çıkarıldı.
3. **Elle inceleme:** Görüntüler tek tek incelendi; kararlar ve gerekçeleri [`training/oi_inceleme.csv`](../training/oi_inceleme.csv) dosyasında.
   - 7 sınıfa uymayanlar (karavan, römork, coupe, cabrio, oyuncak model vb.) ve belirgin kişi içerenler çıkarıldı.
   - 11 aracın sınıfı düzeltildi.
4. **Kişisel veri (`training/plaka_yuz_bul.py`):** Plakalar ve yüzler bulanıklaştırıldı. Bulanıklaştırılan bölgeler dört kaynaktan geldi:
   - Open Images'ın plaka ve insan yüzü kutuları,
   - YOLOv11 plaka sezicisi (morsetechlab/yolov11-license-plate-detection),
   - YuNet yüz sezicisi (OpenCV Zoo),
   - gözle denetimde bulunan ve elle eklenen bölgeler.

   Kalabalık ya da yüzü tam gizlenemeyen kişiler içeren görüntüler çıkarıldı.
