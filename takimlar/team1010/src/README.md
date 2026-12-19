# Kart ve jüri

Tek çıkarım girişi `izleme.sabitle(gecmis, paket)`; `model/nem.json` ve
`tahmin.cikar` ortaktır. 60 bitişik ölçüm denetlenir ve 30 ayrı tahmin
değişmez bir nesneye alınır. Hiçbir işlem ağ istemez. Jüri sürecinde
`juri_tahmin` yalnız `ornekler/` alır. Ayrı süreç `puanla` dosya adlarını
bire bir eşleştirerek +30 s MAE hesaplar. Eksik etiket, bozuk girdi veya
sonlu olmayan sonuç işlemi durdurur. Gecikme, örnek başına `sabitle`
süresidir; dosya açma ve puanlama hariç, 30 ufuk ve uyarılar dahil.

## HDC2010 erişim dayanağı

- [O1 I²C belgesi](https://docs.t3gemstone.org/tr/boards/o1/peripherals/i2c)
  yerleşik HDC2010'u listeler. [Kartın cihaz ağacında](https://github.com/t3gemstone/devicetrees/blob/v6.1.x-t3-gem-o1/src/arm64/ti/k3-am67a-t3-gem-o1.dts)
  `main_i2c0` altında `humidity@41`, `ti,hdc2010` tanımlı. Örnek I²C
  adreslerine komut gönderilmez.
- [O1 Linux sürücüsü](https://github.com/t3gemstone/linux/blob/v6.12.24-ti-arm64-r43-t3-gem-o1/drivers/iio/humidity/hdc2010.c)
  ve [IIO ABI](https://github.com/torvalds/linux/blob/v6.1/Documentation/ABI/testing/sysfs-bus-iio):
  `/sys/bus/iio/devices/iio:device*/name` değeri `hdc2010` olan tek aygıt
  aranır. HDC2080 de aynı adı kullanabildiği için `of_node/compatible` içinde
  `ti,hdc2010` gerekir (IIO, `device` bağı veya üst I²C aygıtı). Kimlik
  okunamazsa işlem durur. Kart modeli `/proc/device-tree/model` üzerinden
  doğrulanır. Sıcaklık `(in_temp_raw + in_temp_offset) × in_temp_scale / 1000`;
  nem `in_humidityrelative_raw × in_humidityrelative_scale / 1000`.
  Okuyucu salt okunurdur; sürücü, sistem paketi, imaj ve overlay değiştirmez.
- İlgili sürücü otomatik ölçümü 5 Hz ayarlar. Uygulama saniyede bir kez
  iki kanalı sırayla okur. Okuma bitişinin hem monotonik hedefe hem de
  sistem saatindeki tam saniyeye sapması en çok 250 ms olabilir (tasarım
  kararı). Bu kontrol fiziksel örneğin yaşını, iki kanalın eşzamanlılığını
  veya saat eşitlemesini kanıtlamaz. [İlk O1 provasında](../docs/o1-sonuclar.md)
  HDC2010 kimliği ve IIO erişimi doğrulandı. 899 okuma aralığı
  0,9988–1,0012 s arasındaydı. Fiziksel dönüşüm hızı ayrıca ölçülmedi.

## O1 provası

[Dört komut](../README.md#kurulum-ve-çalıştırma) yetkili kartın repo kökünde
çalışır. Karttaki kopyada `takimlar/team1010/kart.py` bulunduğunu kontrol edin.

1. **Ön kontrol:** 10 okumada TSİ'yi kendi saatinizle karşılaştırın. Kimlik,
   erişim, ölçek, ofset veya zaman hatasında durun. Sorunu kart sorumlusuna
   bildirin. İmaj, izinler, overlay veya paketleri değiştirmeyin.
   Sabit değer tek başına arıza kanıtı değildir; güncellik belirsiz kalır.
2. **Ön prova:** Tam 900 hedef saniye, arka arkaya 10 ayrı 90 saniyelik blok.
   Her blokta `0…59` geçmiş, `60…89` kontrol ölçümleri. Üç adet +30 tahmini
   ve modelin 30 noktalı eğrisi ilk gelecek okumasından önce sabitlenir.
   Geçmiş eksikse tahmin yok. Herhangi bir okuma hatasında, zaman sapmasında
   veya tahmin +1 hedefinden önce bitmezse pencere geçersiz. Sonraki blok
   planlanan zamanda başlar. Hiçbir pencerenin yerine yenisi konmaz.
3. **Çıktı:** Geçici dizinde `akis.jsonl` olay sırasını, hedef ve okuma bitiş
   saatlerini, hata nedenlerini, tahminleri ve karşılaştırmayı tutar.
   `ozet.json` tamamlanmış çalışmanın özetidir. Bir geçersiz pencere bile
   varsa program özetin ardından kod 1 ile çıkar. Geçerli pencere yoksa
   hata ve kapsama `null` kalır. İptal edilmiş kayıtları puanlamayın.
4. **Yorum:** Süre ilk hizalama beklemesini içerir. Aralıklar başarılı
   okumalar arasındaki gerçek sürelerdir; boşlukları içerir. Uyarı ve gecikme
   sayıları, karşılaştırması sonradan geçersiz olsa bile tüm `sabitle`
   çağrılarını kapsar. MAE ve P95, +30 saniyede her yöntemin mutlak RH
   hatasından hesaplanır. Deneysel kapsama paydaları sırasıyla geçerli
   pencere sayısı, bunun 30 katı ve 30 noktanın birlikte sınandığı pencere
   sayısıdır. Uyarılı geçerli pencereler puandadır. On pencere bir ön provadır.

## Hazır test ve yerel oynatma

- Hazır teste ait `ozet.csv`, `team1010/durum.json` ve `team1010/cikti/`
  altındaki `sonuc.json` ile `tahminler.csv` dosyalarını kontrol edin.
  Çıkış 0, durum `basarili` ve 480 örnek beklenir. Prova ve hazır test
  çıktılarını ayrı ayrı, depo dışında saklayın.
- Bilgisayarda [önceden üretilen](../training/README.md) 90 satırlık
  `oynat.csv` ile `py -B takimlar/team1010/demo.py --dosya "oynat.csv"`
  çalışır. Dosya yolunu gerektiğinde değiştirin. `--hizli` beklemeyi atlar.
  Bu mod `DOSYA OYNATMA` olarak görünür. `--yapay-test` yalnız işlev testi
  içindir. İki mod da canlı gösterim için kullanılamaz.
- [Windows şablon denetimi](../docs/denetim.md), birim testleri için
  `py -B -m unittest discover -s takimlar/team1010` ve temiz commit'ten
  yerel tekrar için `py -B takimlar/team1010/paket_kontrol.py`.
  Tüm birim testleri masaüstü eğitim bağımlılıklarını gerektirir.

## Gerçek okuma kaybı

Gösterimden ayrı seçenek: O1'de `python3 -B takimlar/team1010/kart.py --izle`.
Geçici I/O hatası sırasında tahmin ile gerçek okumalar ayrı etiketlenir.
`KayipIzleyici` yalnız son 60 ardışık gerçek ölçümü kullanır. İlk kayıp
saniyesinde tek eğri sabitlenir. Tahminler geçmişe eklenmez. 31. saniyeden
itibaren **bilinmiyor** yazılır. Ölçüm dönünce önceki eğri iptal edilir.
Yeni bir kayıp için baştan 60 gerçek örnek gerekir. Geçersiz değer, izin
veya saat hatasında izleme durur. Çıkış: Ctrl+C. Donanıma müdahale etmeyin.
Bu akış otomatik aygıt yeniden keşfi yapmaz; gerçek kesinti **DOĞRULANMADI**.
