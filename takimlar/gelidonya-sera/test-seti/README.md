# test-seti/

Jüri Heyeti'nin modeli test ettiği veri. Görev bir **regresyon** görevidir (zaman serisi → sayı); biçim, [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)'ndeki regresyon biçimidir.

| Yol | İçerik |
|---|---|
| `ornekler/ornek_0001.csv` … `ornek_0500.csv` | Her biri, bir anda biten **48 saatlik** saatlik sıcaklık geçmişi (`zaman,sicaklik_c`, °C, UTF-8, ondalık ayırıcı nokta) |
| `etiketler.csv` | `dosya_adi,deger`: o andan sonraki **6 saatte gerçekleşen en düşük sıcaklık** (°C) |
| `etiketler_12s.csv` | aynısı, **12 saat** için |

- **Kaynak:** `veri/kumluca.csv` içindeki test dönemi, 13.11.2025 – 31.10.2026. Bu dönem **eğitimde hiç kullanılmaz** (`training/egit.py` eğitimi 13.11.2025'ten önce keser). Test setinin bütün pencereleri bu tarihten sonra başlar.
- **Seçim (tekrarlanabilir, sabit tohum):** 350 örnek test döneminden rastgele, 150 örnek en soğuk anlardan (don yakalama başarısını ölçebilmek için). Üretim betiği: `training/test_seti_olustur.py`.
- Kişisel veri içermez; yalnızca hava sıcaklığıdır.
