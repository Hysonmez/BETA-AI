# Demo videosu çekimi, 19.12.2026, o1-03

Uzaktan erişim kartı o1-03, boş ev klasörü, commit `54c4e36`. Sırayla (saatler TSİ):

1. 20:02-20:13 `sudo apt-get update && sudo apt-get install -y t3-gem-o1-edgeai` (T3 forumu, konu 984 ve 1088).
   - Paket listesi eski olduğu için önce `apt-get update` gerekti.
   - 178 yeni, 6 yükseltilen paket. Yeniden başlatma yapılmadı.
   - C7x yazılımı kurulumdan önce ve sonra aynı.
2. 20:13 `sudo python3 olcum/calistir.py --takim kuzgun`: `basarili`, P F1 0.837838, `tidl_aktif` 1, commit dışı değişiklik yok, 95 s. Demonun kapanış özeti bu ölçümü gösterir.
3. 20:16 `demo.sh` provası, baştan sona, sözde terminalde (`script`), Enter'lar zamanlı verildi.
4. 20:23 ve 20:27 iki çekim, kullanıcının kendi terminalinden: `demo.sh`. İkincisi yalnız yazıyı büyütmek için çekildi; videodaki koşu odur (71.8 s).

| Dosya | İçerik |
|---|---|
| `sonuc.json`, `durum.json`, `calistirma.log`, `kurulum.log`, `tahminler.csv`, `ozet.csv`, `ozet.json` | resmî aracın 20:13 çıktısı. P 0.838, S 0.915, C7x 2.40 ms, CPU 20.19 ms (8.4 kat) |
| `ortam.txt` | işletim sistemi, paket sürümleri, numpy/onnxruntime, C7x yazılımı ve SHA-256, overlay satırı (yalnız okundu) |
| `prova_adim_2016.csv` | 20:16 provasının adım günlüğü (`kuzgun_sismo.canli`, her 0.5 s'de iki şerit) |
| `prova_ekran_2016.txt`, `prova_zaman_2016.log` | aynı provanın ekran çıktısı ve `script --log-timing` zamanlaması: ön denetim 2.7 s, Enter'dan "Demo bitti"ye 67.5 s |
| `cekim1_adim_2023.csv`, `cekim2_adim_2027.csv` | iki çekimin adım günlükleri. Kartın `/tmp` klasöründen çekimden hemen sonra alındı; SHA-256 karttakiyle aynı |

Adım günlüğünün sütunları:
- `akis_zamani_s`: demonun üst satırındaki "çalışma" sayacı.
- `serit`: 1 canlı, 2 yapay deprem eklenmiş kopya.
- `p_maks`, `s_maks`: penceredeki en yüksek olasılık.
- `model_ms`: C7x çıkarım süresi.
- `olay`: olay günlüğüne yazılan satır.

Kart üzerindeki ev klasörü yolu `~` ile değiştirildi.
