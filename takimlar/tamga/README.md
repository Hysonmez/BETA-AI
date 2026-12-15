# TAMGA: Hava Savunma İçin Uç Cihazda Gerçek Zamanlı Dron Tespiti

Kamera görüntüsündeki dronları T3 Gemstone O1 üzerinde, internetsiz ve gerçek zamanlı olarak tespit edip işaretleyen (tamga vuran) bir uç yapay zekâ uygulaması. *(Geliştirme sürüyor.)*

## Problem ve kullanım senaryosu

[Çözülen problem ve uygulamanın bulut ya da bilgisayar yerine kart üzerinde (uçta) çalışmasının gerekçesi.]

## Donanım düzeneği

[Kullanılan kamera, mikrofon ya da sensör, model adı, bağlantı şekli (MIPI CSI, USB, I2C, kart üstü sensör vb.).]

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (requirements.txt, apt.txt, varsa model dosyalarının indirilmesi ve kurulum.sh)
[komutlar]

# Uygulamayı çalıştırma
[komut]

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim tamga
```

## Model

- **Mimari:** [ör. YOLOX-nano-lite, giriş boyutu 416×416]
- **Model biçimi:** [ör. ONNX, TFLite]
- **Model dosyaları:** [`model/` altında ya da HuggingFace/Kaggle bağlantısı]
- **Görev türü:** [ör. nesne tespiti]
- **Başarım metriği ve gerekçesi:** [ör. mAP@0.5; bu metriğin problem için neden uygun olduğu]
- **Eğitim verisi:** [kaynağı, boyutu, içeriği, etiketleme biçimi, lisansı; kendi topladığınız veriyse nasıl toplandığı. Veri setini paylaşmak zorunlu değildir.]
- **Test verisi:** [`test-seti/` klasöründeki verinin kaynağı, boyutu, biçimi ([Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)) ve eğitim verisinden nasıl ayrıldığı]
- **Eğitim süreci:** [ortam, süre, önemli ayarlar; betikler `training/` altında. Model eğitilmediyse ya da yalnızca ince ayar yapıldıysa belirtin.]
- **Hızlandırıcıya derleme:** [kullanılan araç ve adımlar]
- **Hızlandırıcıda / CPU'da çalışan kısım:** [hızlandırıcıda çalışan katmanlar ve CPU'da kalan katmanlar]
- **Hazır model kullanıldıysa:** [kaynağı ve lisansı]

## Sonuçlar

[`olcum/calistir.py` ile `test-seti/` üzerinde elde edilen sonuçlar (`sonuc.json`).]

| | Değer |
|---|---|
| [Başarım metriği] | |
| FPS | |
| Gecikme ortalama / p95 (ms) | |

[Varsa hızlandırıcılı ve yalnız CPU çalışmanın karşılaştırması: hız kazanımı, doğruluk farkı ve nedenleri.]

## Demo videosu

[YouTube bağlantısı (liste dışı ya da herkese açık); aynı bağlantı başvuru formunda da paylaşılır. 30–90 saniye uzunluğunda, kesintisiz ve kurgusuz canlı çalışma çekimi olmalıdır. Kart, düzenek ve modelin gerçek bir ortamda gerçek zamanlı çalışması anlaşılır biçimde gösterilmeli; test verisi olarak sunulan içeriğin modelin başarımında avantaj yaratmadığı gösterilmelidir. Anlatım ya da altyazı eklenebilir.]

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): araştırma, kod ve belge taslakları, derleme/değerlendirme betiklerinin hazırlanması. Tüm çıktılar takım tarafından gözden geçirilip kart üzerinde denenmiştir.

## Takım ve lisans

- **Takım:** tamga (bireysel katılım)
- **Takım Kaptanı:** dwifk0
- **Üyeler:** dwifk0
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** [adı, kaynağı, lisansı]
