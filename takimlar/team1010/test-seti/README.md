# Regresyon örnekleri — Kayıp Pencere

Kaynak: Olivier Pieters, Tom De Swaef, Peter Lootens, Michiel Stock,
Isabel Roldán-Ruiz ve Francis wyffels (2020). *High-resolution time series of
leaf length and leaf thickness of strawberry and tomato measured in a growth
chamber*, v1. [Zenodo](https://zenodo.org/records/3897242),
[DOI 10.5281/zenodo.3897242](https://doi.org/10.5281/zenodo.3897242).
**Veri lisansı: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)**.
MIT lisansı bu üçüncü taraf verisini kapsamaz. Yazarların projeyi desteklediği
ima edilmez.

Team1010 dönüşümü: `processed-data.csv` zaman sırasını koru. Yalnız 1–2 Ocak
2020'de her gün 00:00:00'dan başlayarak 360 saniyede bir 90 saniyelik pencere
al. Bunlar bağımsız testteki her dördüncü pencere. Eğitim, aralık kalibrasyonu ve
model seçimi bu tarihlerden önce biter. Gün başına 240 örnek, hata veya
hareket miktarına göre eleme yok.

- `ornekler/ornek_001.csv` … `ornek_480.csv`: başlık `saniye,temp,rh`,
  başlangıçtan göreli saniye 0…59, °C ve %RH. Saniye yalnız sıra denetiminde.
- `etiketler.csv`: `dosya_adi,deger`, aynı pencerenin 89. saniyesindeki
  gerçek RH (%) yani son girdiden 30 saniye sonraki ölçüm. Diğer gelecek
  değerler ve mutlak tarihler girdi dosyasında yer almaz.
- UTF-8, noktalı ondalık. Eksik, çift veya eşleşmeyen ad puanlamayı durdurur.
  [Resmî regresyon biçimi](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats).

Bu 60 satırlık girdiler jüri içindir. Kontrollü kesintiyi dosyadan baştan
sona oynatmak için kesintisiz 90 satır ve ayrı bir kaynak gerekir.
