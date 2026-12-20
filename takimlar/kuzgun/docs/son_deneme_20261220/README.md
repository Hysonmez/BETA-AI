# Son deneme, 20.12.2026, o1-10 (jürinin yolu)

Teslimden önce, şartnamedeki referans ortam adımlarıyla kurulan boş bir kartta, README'deki komutlarla yeni klon ve resmî ölçüm. Kod, model ve eşik değiştirilmedi.

1. Kurulum, 14:25-14:34 TSİ: `sudo apt update && sudo apt install -y t3-gem-o1-edgeai`.
   - 388 yeni, 16 yükseltilen paket. Yeniden başlatma yapılmadı.
   - git imajda zaten kuruluydu. Şartnamedeki `git` eki (v1.3, Referans Ortam Kurulumu, adım 2) bu kartta bir şey değiştirmezdi.
2. Yeni klasöre README'deki `git clone -b kuzgun-sismo …` komutu. HEAD `17209db`, çalışma ağacı temiz.
3. 14:35 `sudo python3 olcum/calistir.py --takim kuzgun`. Sonuç `basarili`:
   - P F1 0.837838, S F1 0.91453; aynı model CPU'da da aynı.
   - `tidl_aktif` 1, 1 alt graf (39/39 düğüm C7x'te).
   - C7x 2.38 ms, CPU 20.01 ms, 8.4 kat.
   - Commit dışı değişiklik yok; komutun toplamı 94 s.

| Dosya | İçerik |
|---|---|
| `sonuc.json`, `durum.json`, `calistirma.log`, `kurulum.log`, `tahminler.csv`, `ozet.csv`, `ozet.json` | resmî aracın çıktısı |
| `konsol.log` | klon ve ölçüm komutunun konsol çıktısı |
| `ortam.txt` | kurulum, paket sürümleri, numpy/onnxruntime, C7x yazılımı ve SHA-256, overlay satırı (yalnız okundu) |

Saatler dosyalarda UTC; TSİ = UTC+3. Kart üzerindeki ev klasörü yolu `~` ile değiştirildi.
