# O1 uygulamasını kaydetme

Canlı kaynak için takım dizininde README’deki SPI ve python-periphery kurulumunu tamamlayın. O1’e SSH erişimi olan bilgisayarda Node.js, Playwright (denenen sürüm 1.62.1) ve Chrome kullanıldı. Kaydedici yalnız kendi 1600 × 900 çizim alanını işler. Mikrofon, masaüstü, özel anahtar ve diğer uygulamalar kayda girmez. Uygulama ağsız tarayıcı bağlamında çalışır. Yalnızca standart girdiden O1’in JSON satırları gelir.

Bilgisayarda takım dizininde, bağlantı ve uzak takım dizini değişkenleri kendi kurulumunuzda tanımlıysa aşağıdaki komut kullanılabilir. Tüm çıkarım O1 CPU üzerindedir.

```bash
set -o pipefail
ssh "$KART" "cd '$TAKIM_DIZINI' && export PYTHONPATH=\$HOME/stabil-deps && source /opt/t3-edgeai-env >/dev/null && python3 -B -u -m src.demo10" | node training/record10.cjs
ffmpeg -i run/take.webm -map 0:v -c:v libx264 -crf 16 -fps_mode passthrough -pix_fmt yuv420p -movflags +faststart -n demo.mp4
```

Önceki take.jsonl ve take.webm dosyaları korunur. Yeni kayıt için boş çalışma kopyası kullanın. Kaynak doğrulaması her satırın kart adını ve sırasını denetler. Demo sağ bölümünde kaydın oynatılması ve solda canlı jiroskop birbirinden bağımsızdır. Kayıt 78 saniyelik okumadan ilk iki saniye kalibrasyon sonrasında başlar. Anlatım altyazısı, grafik ve tekne görüntüsü canlı çizilir. Sonradan yalnız MP4 biçimine dönüşüm yapıldı.

Gönderilen kayıtları kontrol etmek için `python3 -B -m training.check_live10` komutu O1-05’in canlı ve demo günlüklerinden kararları yeniden hesaplar. Donanım kesintisini gizlemek için simülasyona geçilmez. Ön izleme modu sadece arayüz testi içindir.
