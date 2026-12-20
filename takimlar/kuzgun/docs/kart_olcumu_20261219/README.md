# Kart ölçümü, 19.12.2026, o1-10 (referans ortam)

Uzaktan erişim kartı o1-10, Minimal imaj, boş ev klasörü. Sırayla:

1. `sudo apt install t3-gem-o1-edgeai` (T3 forumu, konu 984 ve 1088).
   - 388 yeni, 16 yükseltilen paket.
   - Yeniden başlatma yapılmadı: Edge AI overlay'i zaten etkindi, C7x'ler çalışıyordu. Paketin "dbus için yeniden başlatın" notu TIDL'ı etkilemiyor.
2. `src/araclar/imu_dene.py` ve `src/araclar/tidl_dene.py`, `sudo su` + `source /opt/t3-edgeai-env` ile.
3. `sudo python3 olcum/calistir.py --takim kuzgun`: önce `ecb3a87`'de, sonra `sudo su` biçimiyle, en son `e134d7f`'te.
4. Canlı demo, 95 s, C7x, kaynak kullanımı özetiyle.

| Dosya | İçerik |
|---|---|
| `sonuc.json`, `durum.json`, `calistirma.log`, `kurulum.log`, `tahminler.csv`, `ozet.csv`, `ozet.json` | resmî aracın `e134d7f` çıktısı: `basarili`, P F1 0.837838, `tidl_aktif` 1, commit dışı değişiklik yok |
| `sudo_python3_durum_ecb3a87.json`, `sudo_su_durum_ecb3a87.json` | aynı ölçüm iki komut biçimiyle (`ecb3a87`); sonuç aynı |
| `ortam.txt` | işletim sistemi, paket sürümleri, numpy/onnxruntime, C7x yazılımı ve SHA-256, overlay satırı (yalnız okundu) |
| `imu_dene.json`, `tidl_dene.json` | IMU (WHO_AM_I, FIFO hızı, gürültü) ve C7x denemesi (1 alt graf, 2.05 ms, CPU 19.7 ms) |
| `canli_cpu_yuku.json`, `canli_cpu_yuku_adim.csv` | canlı demoda A53 yükü %1.5 (4 çekirdek), model p50 2.37 ms; adım adım günlük |

Saatler dosyalarda UTC; TSİ = UTC+3. Kart üzerindeki ev klasörü yolu `~` ile değiştirildi.
