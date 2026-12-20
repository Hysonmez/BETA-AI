"""Eğitim, değerlendirme ve canlı çalışmanın paylaştığı sabitler.

Bu değerler model ağırlıklarıyla birlikte geçerlidir: biri değişirse model yeniden eğitilmeli ve
yeniden derlenmelidir. training/ altındaki betikler de bu modülü kullanır.
"""

ORNEKLEME_HZ = 100.0          # modelin beklediği örnekleme hızı
PENCERE_SN = 30.0             # model penceresi
PENCERE_ORNEK = int(ORNEKLEME_HZ * PENCERE_SN)   # 3000
KANAL = 3                     # ax, ay, az
ALT_ORNEKLEME = 8             # ağın toplam adımı (3 kez 2'ye bölünür)
CIKTI_KARE = PENCERE_ORNEK // ALT_ORNEKLEME      # 375
KARE_SN = ALT_ORNEKLEME / ORNEKLEME_HZ           # 0.08 s

SINIFLAR = ("gurultu", "p_dalgasi", "s_dalgasi")
GURULTU, P_DALGASI, S_DALGASI = 0, 1, 2

# Ön işleme (onislem.py)
YUKSEK_GECIREN_SN = 1.0       # hareketli ortalama çıkarma penceresi (~0.44 Hz kesim)
OLCEK_MG = 1.0                # asinh(x / OLCEK_MG): ~1 mg gürültü tabanı doğrusal, büyük genlik sıkıştırılır

# Karar (karar.py). Eşikler geliştirme kümesinde (eğitimde görülmeyen gürültü) seçildi: training/README.md
P_ESIK = 0.5
S_ESIK = 0.5
# Canlı akışta P'siz (yalnız S) alarm: daha yüksek güven ve S'den sonra en az bu kadar bağlam istenir. Pencerenin
# sağ ucunda bağlamsız beliren P bazen S sanılıyordu; bu erken S alarmı asıl P alarmını bastırıyordu.
S_YALNIZ_ESIK = 0.7
S_YALNIZ_BAGLAM_SN = 2.0
# Canlı akışta, P'si hâlâ pencerede olan bir olayın S tahmini, bu kadar daha olasılıklı bir S fazı
# görülürse düzeltilir (canli.Serit).
S_DUZELTME_FARKI = 0.15

# Değerlendirme (metrik.py)
TOLERANS_SN = 0.5             # P/S varış zamanı eşleşme toleransı
PGA_ARALIKLARI_MG = ((5.0, 20.0), (20.0, 100.0), (100.0, float("inf")))
# Şiddet (MMI) bantları, tepe ivme sınırları mg (1 %g = 10 mg). Kaynak: ShakeMap'in aletsel şiddet tablosu,
# Wald vd. (1999), Earthquake Spectra 15(3); tablo: https://www.cisn.org/shakemap/nc_new/scientific.html
# (II-III zayıf 0.17-1.4 %g, IV hafif 1.4-3.9, V orta 3.9-9.2, VI güçlü 9.2-18, VII çok güçlü 18-34, ...).
# ShakeMap yatay bileşenin tepesini kullanır; test setindeki pga_mg üç eksenin en büyüğüdür, atama yaklaşıktır.
MMI_BANTLARI_MG = (("2_3", 0.0, 14.0), ("4", 14.0, 39.0), ("5", 39.0, 92.0), ("6", 92.0, 180.0),
                   ("7_ustu", 180.0, float("inf")))
BOOTSTRAP_TEKRAR = 2000       # güven aralıkları için pencere yeniden örnekleme sayısı

# Model dosyaları (takım klasörüne göre)
MODEL_YOLU = "model/sismonet.onnx"
ARTIFACT_DIZINI = "model/artifacts"

# Kart: ICM-20948 ivmeölçer
IMU_SPI = "/dev/spidev0.3"
IMU_SMPLRT_DIV = 10           # ODR = 1125 / (1 + 10) = 102.27 Hz
IMU_ODR_HZ = 1125.0 / (1 + IMU_SMPLRT_DIV)
