# Test seti

## Biçim

- `girdi/*.wav`: 32 kHz, mono, 16-bit PCM, tam 5 saniyelik klipler. Kartta Python'un `wave`
  modülüyle okunur, ek paket gerekmez. Her klip bir değerlendirme örneğidir.
- `etiketler.csv`: UTF-8, başlık `dosya,sinif`. `sinif`, `siniflar.txt`'teki bir satırla birebir aynıdır.
- `siniflar.txt`: satır başına bir sınıf (bilimsel tür adı).

## Şu anki içerik (geçici)

Geçici olarak tek bir kaydın iki klibi var. Bunlar yalnızca uçtan uca çalışmayı sınamak için
konuldu; metrik olarak anlamsız. Gerçek test seti hazırlanınca yerini o alacak: iNaturalist
Türkiye kayıtlarından, eğitimden kaydeden bazında ayrık, en çok 500 klip.

**Lisans:** Klipler kendi kayıtlarının Creative Commons lisansıyla dağıtılır (CC0, CC-BY, CC-BY-SA,
CC-BY-NC, CC-BY-NC-SA; ND alınmaz çünkü klip kesmek türetmedir). NC lisanslı klipler yalnız ticari
olmayan amaçla kullanılabilir; bu yarışma ticari değildir. Her klibin kaydedeni, lisansı ve adresi
[docs/veri-atiflari.csv](../docs/veri-atiflari.csv)'dedir.

| Klip | Kayıt | Tür | Kaydeden | Lisans |
| --- | --- | --- | --- | --- |
| `xc1008591-000.wav` (0–5 sn), `xc1008591-005.wav` (5–10 sn) | [XC1008591](https://xeno-canto.org/1008591) | Caprimulgus europaeus (çobanaldatan) | ChristianSW | CC0 |

Klipler kaydın 10 saniyelik mono MP3 kesitinden
([kaynak](https://github.com/arunrajiah/wildecho-api/blob/main/tests/fixtures/european_nightjar_xc1008591.mp3),
[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Caprimulgus_europaeus_-_European_Nightjar_XC1008591.mp3))
ffmpeg ile üretildi:

```bash
ffmpeg -i kesit.mp3 -ss 0 -t 5 -ac 1 -ar 32000 -sample_fmt s16 -map_metadata -1 xc1008591-000.wav
```

Bu bir Xeno-canto kaydı. Öğretmen model Perch v2'nin eğitim verisinde yer alıyor olabilir;
bunu doğrulamadık. Tüm atıflar: [docs/veri-atiflari.csv](../docs/veri-atiflari.csv).
