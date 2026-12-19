# Kayıp Pencere — eğitimden önce belirlenen protokol

Kaynak: Olivier Pieters, Tom De Swaef, Peter Lootens, Michiel Stock,
Isabel Roldán-Ruiz ve Francis wyffels (2020). *High-resolution time series of
leaf length and leaf thickness of strawberry and tomato measured in a growth
chamber*, v1, Zenodo, [DOI 10.5281/zenodo.3897242](https://doi.org/10.5281/zenodo.3897242).
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); veri ve alt kümeleri bu lisansı korur.

[Kayıt](https://zenodo.org/records/3897242) içindeki `processed-data.csv` (555960178 bayt) yerinde okunur.
MD5 `4bd83b968232d6868c85d39cd6556d66` (yayıncı),
SHA256 `8acb2d683c9292cef1f2eea5f2f6e803d098bf5411c07d97f9a3fb331aa9fd0d` (yerel).
[Birimler](https://zenodo.org/records/3897242/files/README.md?download=1) ve
[işleme kodu](https://zenodo.org/records/3897242/files/calibrate_data.py?download=1) metin olarak incelendi.
Yazarlar `temp` (°C) ve `rh` (%) için ofset dilimi, ilk 500 satırı atma ve
ortak uzunluğa kırpma uyguluyor. Bu iki kanalda gelecekle yumuşatma veya
interpolasyon görünmüyor. `time`, başlangıca satır başına bir saniye eklenerek
üretilmiş. Fiziksel kayıt boşlukları bu saatten kanıtlanamaz.

## Zaman kilidi

1. Zamanı pencere kurmadan böl. Dosyanın kendi takvimi kullanılır. 20 Aralık
   2019 17:28:41'den 29 Aralık'a kadar eğitim; 29 Aralık yalnız aralık kalibrasyonu;
   30 ve 31 Aralık model seçimi. 1–2 Ocak 2020 son iki tam gün, kilitli test.
   3 Ocak yarım gün; kapsam dışı. Her bölümün sonundan sonraki bölüme 90 s
   boşluk bırak (testin iki tam günü korunur).
2. Gün içinde sabit ızgara: ilk mevcut saniyeden itibaren eğitimde 5 s,
   diğer bölümlerde gece yarısından itibaren 90 s adım. Eksik, geçersiz,
   yinelenmiş veya aralıklı saniyeler üzerinden pencere kurulmaz. Doğrulamada
   her pencere 60 girdi ve ardından 30 ayrı gerçek ölçüm içerir; örtüşme yok.
   Mutlak saat, bitki ve diğer sensörler özellik olamaz.
3. +30 s RH hedefi. Basitler: son değer, son 10 ortalaması, son 30 noktaya
   en küçük karelerle uydurulan doğrunun +30 s değeri. Modeller eğitimdeki
   `RH(t+30) - RH(t)` farkını öğrenir: standartlaştırılmış ridge ve mutlak
   hatayla eğitilen küçük bir gradyan artırmalı ağaç topluluğu. Tüm pencereleri
   puanla. Yüksek değişim: eğitimdeki mutlak farkların 90. yüzdeliği ve üstü;
   yalnız ek analiz. Ölçütler MAE ve mutlak hatanın P95'i (RH yüzde puanı).
4. İki modelden toplam doğrulama MAE'si en düşük olanı seç. Her iki günde de
   o günün en iyi basitinden daha düşük MAE ve toplamda en iyi basite karşı
   en az %10 göreli iyileşme şart. Sıfır paydada göreli fark tanımsız; geçiş yok.
   Bunlar takımın mühendislik ölçütleri. Başarısızsa dur.
5. Yalnız geçerse 1–30 s doğrudan tahminleri ekle. 29 Aralık'ta ufuk başına
   mutlak artıkların `ceil(0,90 × (n+1))` sırasıyla deneysel %90 aralık kur.
   Seçim ve test verisinden aralık öğrenme. Dondurmadan sonra kilitli iki günü
   bir kez değerlendir. Jüri alt kümesi her gün gece yarısından başlayıp
   360 saniyede bir (her dördüncü pencere, en çok 480). Başarıya göre eleme yok.
