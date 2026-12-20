# Küvet seti (alan dışı test)

Canlı demodaki Wi-Fi kamerasıyla çekilmiş 20 fotoğraf: suyla dolu küvette tek bir metal spiral duş hortumu. Resmi test seti değildir; yalnız ana README'deki "Alan dışı test" tablosu için kullanılır. Eğitimde, eşik seçiminde ve model seçiminde kullanılmadı.

| Klasör / dosya | İçerik |
|---|---|
| `goruntuler/` | 1008×756 JPEG (4032×3024 asıldan küçültüldü, EXIF yok) |
| `maskeler/` | Tek kanallı 8 bit PNG; 0 arka plan, 1 boru |
| `siniflar.txt` | Sınıf adları |
| `kaynak_eslesme.csv` | Her örneğin hangi ham fotoğraftan geldiği ve maskedeki boru yüzdesi |

Maskeler [`../training/kuvet_etiketle.py`](../training/kuvet_etiketle.py) ile klasik görüntü işlemeyle üretildi ve tek tek gözden geçirildi. 26 fotoğraftan 6'sı, model çalıştırılmadan önce, yalnız etiket kalitesine bakılarak çıkarıldı (gider tıpası maskeye karıştı ya da geniş açılı kare).

Kartta ölçmek için, takım klasöründe:

```bash
sudo TEST_SETI=$PWD/kuvet-seti CIKTI_DIZINI=/tmp/kuvet HATGOZ_CPU_KARE=0 bash degerlendir.sh
python3 training/readme_guncelle.py --kuvet /tmp/kuvet/sonuc.json
```
