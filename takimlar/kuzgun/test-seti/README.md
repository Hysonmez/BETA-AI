# test-seti/

Görev türü "Diğer"dir: zaman serisinde faz seçimi. Biçim, [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)
sayfasındaki regresyon biçimine benzer.

```text
test-seti/
├── siniflar.txt      gurultu, p_dalgasi, s_dalgasi (modelin çıkış sırası, 0'dan başlar)
├── etiketler.csv
├── ornekler/
│   ├── ornek_0001.csv
│   └── ...
└── surekli/
    └── imu_b_kesintisiz.npz   oturum B'nin kesintisiz ham kaydı (66.7 dk)
```

- **`ornekler/*.csv`:** her dosya 30 saniyelik bir penceredir. 100 Hz'de 3000 satır içerir.
  - Başlık: `t,ax,ay,az`.
  - `t` saniye, `ax`, `ay` ve `az` mg cinsinden ivmedir; yerçekimi dahildir, ham sensör ekseninde.
- **`etiketler.csv` sütunları:**
  - `dosya_adi`
  - `sinif_no`: 0 = yalnız gürültü, 1 = deprem içeren pencere.
  - `p_varis_sn`, `s_varis_sn`: pencere başından saniye; yoksa -1.
  - `pga_mg`: depremin tepe ivmesi; darbe penceresinde darbenin tepe ivmesi; saf gürültüde 0.
  - `kaynak`
  - `ornekleme_hz`

- **`surekli/imu_b_kesintisiz.npz`:** kartın ham IMU kaydı.
  - Alanlar: `zaman_sn`, `ivme_mg` [N, 3], `odr_hz`, `meta`.
  - `degerlendir.sh` bu kayıtta canlı demonun karar mantığını 0.5 s adımla çalıştırır ve açılan her olayı yanlış alarm sayar (`surekli_yanlis_alarm_saat`).
  - Kayıttaki 5 kısa boşluğu içeren pencereler atlanır. Bu boşluklar kayıt aracının ara kayıtları yüzünden FIFO taşmasıyla oluştu; araç sonradan düzeltildi.

Set (368 pencere, `training/test_seti_olustur.py`, tohum 2027):

| Bölüm | Adet | İçerik |
|---|---|---|
| Deprem | 240 | Eğitimde kullanılmayan STEAD test olayları (`source_id` ayrık), ivmeye çevrilip kartın oturum B gürültüsüne eklenmiş. Tepe ivme 5-400 mg arasında log-düzgün seçilir; `pga_mg` pencerede ölçülen değerdir (4.0-438 mg). P varışı pencerenin 2-10. saniyesinde |
| Gerçek gürültü | 96 | Kartın oturum B kaydından çakışmayan 30 s pencereler |
| Yanıltıcı darbe | 32 | Oturum B gürültüsüne yazılımla eklenmiş sentetik, kısa, güçlü titreşimler (kapı çarpması benzeri; `kaynak` = `kart_gurultusu_sentetik_darbe`) |

- **Oturum B'nin ayrıklığı:** oturum B (17.12.2026 23:36-00:42), eğitim ve geliştirmede kullanılan oturum A'dan (22:49-23:34) sonra ayrı bir kayıt olarak alındı. Eğitimde hiç kullanılmadı.
- **Gürültü pencereleri:** 96 + 32 pencere, B'nin boşluksuz parçalarındaki çakışmayan pencerelerin (129) neredeyse tamamıdır.
- **Neden 400 değil 368:** çakışan gürültü pencereleri kullanmamak için set 368'de bırakıldı.

Test verisi kişisel veri ya da kişiyi tanımlayabilecek bilgi içermez: yalnızca masadaki kartın titreşimi ve
açık lisanslı sismik kayıtlar.

**STEAD atfı ve lisansı:**
- Kaynak: Mousavi, S. M., Sheng, Y., Zhu, W., Beroza, G. C. (2019). STanford EArthquake Dataset (STEAD): A Global
  Data Set of Seismic Signals for AI. IEEE Access. doi:10.1109/ACCESS.2019.2947848. https://github.com/smousavi05/STEAD
- Lisans: CC BY 4.0.
- Yapılan değişiklikler: hız kayıtları türevle ivmeye çevrildi; 1-20 Hz bandına süzüldü, 100 Hz'e örneklendi;
  tepe ivme yeniden ölçeklendi; rastgele 3B dönüşle kartın eksenlerine yansıtıldı; kartın oturum B gürültüsüne eklendi.
- Oturum B gürültüsü bu takımın kendi kaydıdır (Kuzgun, 17.12.2026). Yanıltıcı darbeler kayıt değil, yazılımla üretilmiş sentetik sinyallerdir. Bu veri depo lisansı (MIT) kapsamındadır (T3'ün forum yanıtı, konu 1090).
