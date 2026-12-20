# Canlı demo

Demo kartın üzerinde, ağ ve bilgisayar olmadan çalışır. Gerekenler: USB kamera, HDMI monitör, USB klavye, lamba.

```
sudo ./demo.sh
```

Kamera sürücüsü yüklü değilse bir kez: `sudo apt install kernel-module-uvcvideo-6.12.24-ti`

## Adımlar

1. Lambayı yakın, sağlam ürünü görüntünün ortasına koyun ve başlatın. "HAZIRLANIYOR" yazarken (~20 sn) dokunmayın.
2. "ÖĞRETİN" yazınca **Boşluk**'a 12-15 kez basın. Her basıştan önce ürünü biraz oynatıp elinizi çekin.
3. "YETERLİ" yazınca **Enter**'a basın.
4. Ürünleri tek tek koyun: yeşil SAĞLAM, kırmızı KUSURLU; kusurun yeri ısı haritasında yanar.

| Tuş | İş |
|---|---|
| Boşluk | Öğret |
| Enter | Öğretmeyi bitir, denetlemeye geç |
| ↑ / ↓ | Daha hassas / daha az hassas |
| H | Isı haritasını aç / kapat |
| R (iki kez) | Öğretilenleri sil, baştan başla |
| K | Kamera ayarını yenile (yalnızca öğretmeden önce) |
| M | Sıradaki çözünürlük (monitörde görüntü yoksa ~5 sn bekleyip yeniden basın) |
| Esc (iki kez) | Çıkış |

Ekranda yalnızca o an gereken tuşlar yazar; H, K ve M ekranda yazmaz ama çalışır.
Tuşlar komutun yazıldığı terminalde de (SSH) çalışır. Klavye ve monitör demo sürerken takılıp çıkarılabilir.
Görüntünün kenarları kesiliyorsa `python3 src/monitor_test.py` uygun `--monitor-margin` değerini gösterir.
Monitör yerine tarayıcı için: `sudo ./demo.sh --ui web`, adres `http://<kartın adresi>:8080/`.

`calistir.py` ya da `degerlendir.sh` çalıştırmadan önce demoyu kapatın; hızlandırıcıyı aynı anda tek program kullanabilir.
