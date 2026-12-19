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
- [Linux sürücüsü](https://github.com/torvalds/linux/blob/v6.1/drivers/iio/humidity/hdc2010.c)
  ve [IIO ABI](https://github.com/torvalds/linux/blob/v6.1/Documentation/ABI/testing/sysfs-bus-iio):
  `/sys/bus/iio/devices/iio:device*/name` değeri `hdc2010` olan tek aygıt
  aranır. Sıcaklık `(in_temp_raw + in_temp_offset) × in_temp_scale / 1000`;
  nem `in_humidityrelative_raw × in_humidityrelative_scale / 1000`.
  Okuyucu salt okunurdur; sürücü, sistem paketi, imaj ve overlay değiştirmez.
- Monotonik saatle saniyede bir okuma hedeflenir. Tam saniyeye göre saat
  sapması 250 ms'yi aşarsa veya sensör okunamazsa deney hata verir. Bu sınır
  yerel tasarım kararıdır. Aynı sayının tekrarı tek başına hata kanıtı değildir.
  Kart adı, IIO dosyaları, gerçek güncelleme hızı ve 1 Hz kararlılığı **DOĞRULANMADI**.
  Kartta izin sonrası en kısa/uzun aralığı, en büyük sapmayı, okuma sayısını
  ve değişen gerçek sensör çıktısını kontrol edin.
