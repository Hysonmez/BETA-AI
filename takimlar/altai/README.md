# Çatlak Radarı

Beton yüzeylerdeki çatlakları T3-GEM-O1'in yapay zekâ hızlandırıcısında, internetsiz ve gerçek zamanlı olarak piksel düzeyinde bölütleyen, çatlağın uzunluğunu ve genişliğini ölçen kart üstü muayene uygulaması.

## Problem ve kullanım senaryosu

Binalarda, köprülerde, tünellerde ve otoparklarda beton çatlak taraması bugün büyük ölçüde gözle yapılıyor. Bu yöntem yavaş, kişiye bağlı ve kayıt tutmaya elverişsiz. Çatlak Radarı, kameranın gördüğü yüzeyde çatlakları anında işaretleyerek uzmanın dikkat etmesi gereken yerleri gösterir ve her çatlağın yaklaşık uzunluğunu ve genişliğini verir.

**Neden kart üzerinde (uçta)?**

- **Bağlantı yok:** Bodrum katlar, tüneller, köprü altları ve afet sonrası hasarlı binalarda internet çoğunlukla yoktur ya da güvenilir değildir. Uygulama hiçbir sunucuya ihtiyaç duymaz.
- **Gerçek zamanlı geri bildirim:** Kullanıcı kamerayı yüzeyde gezdirirken sonucu anında görmelidir. Görüntüyü buluta gönderip beklemek muayeneyi yavaşlatır.
- **Taşınabilirlik ve güç:** Bir dizüstü bilgisayar ve GPU yerine avuç içi boyutunda, düşük güçlü bir kart; ileride drone'a ya da bir gezgin robota takılabilir.
- **Gizlilik:** Yapı görüntüleri cihazdan çıkmaz.

**Sınır:** Uygulama "bu yapı güvenlidir" kararı vermez. Yalnızca uzmanın incelemesi gereken çatlakları işaretler ve ölçer.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A, 2 × C7x DSP + MMA derin öğrenme hızlandırıcısı)
- **Kamera:** Logitech C270 HD, **USB** bağlantı (`/dev/video0`, UVC), 1280×720 @ 30 FPS, sabit odaklı
- **Ekran:** HDMI monitör (canlı çıktı için)
- **Çalışma mesafesi:** [kesinleşecek: kameranın duvara uzaklığı, ör. 40 cm. Ölçek dönüşümü ve eğitim verisinin ölçeği bu mesafeye göre ayarlanır.]

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (repo kök dizininden)
cd takimlar/altai
pip install -r requirements.txt

# Uygulamayı çalıştırma (C270 kartın USB portuna takılıyken; TIDL hızlandırıcısı root yetkisi ister)
sudo bash -c "source /opt/t3-edgeai-env && python3 src/canli.py --kamera /dev/video0"

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim altai
```

## Model

- **Mimari:** [kesinleşecek: hafif bir segmentasyon ağı, ör. MobileNetV2 omurgalı DeepLabV3-lite ya da küçük U-Net; giriş boyutu]
- **Model biçimi:** ONNX; TIDL ile hızlandırıcı için derlenmiş dosyalar `model/artifacts/` altında (Edge AI SDK 11.0)
- **Model dosyaları:** `model/` altında
- **Görev türü:** Anlamsal bölütleme (semantic segmentation), 2 sınıf: `arkaplan`, `catlak`
- **Başarım metriği ve gerekçesi:** Ana metrik **çatlak sınıfı IoU'su**. Ek olarak çatlak sınıfı F1 (Dice), precision ve recall raporlanır. Çatlak pikselleri görüntünün çok küçük bir bölümünü oluşturduğu için piksel doğruluğu (accuracy) yanıltıcıdır: her pikseli "arkaplan" diyen bir model bile %95'in üzerinde doğruluk alır. IoU ve F1 doğrudan çatlak sınıfını ölçer; hem yanlış alarmları hem kaçırılan çatlakları cezalandırır. Muayenede en tehlikeli hata çatlağı kaçırmak olduğu için recall ayrıca izlenir.
- **Eğitim verisi:** Özgenel (2019), *Concrete Crack Segmentation Dataset*: ODTÜ kampüsündeki çeşitli binalarda çekilmiş 458 yüksek çözünürlüklü fotoğraf ve her fotoğraf için çatlak piksellerini işaretleyen ikili maske (CC BY 4.0). Aynı duvarın parçalarının hem eğitime hem teste düşmesini (veri sızıntısı) önlemek için veri **fotoğraf bazında** bölünmüştür (%80 eğitim, %10 doğrulama, %10 test; tohum 42; bölme `bolme.json` dosyasında saklanır). Fotoğraflar kameramızın ölçeğine yaklaşmak için birkaç ölçekte küçültülüp 256×256 kesitlere ayrılmış, çatlaksız kesitler seyreltilerek sınıf dengesi sağlanmıştır (`training/veri_hazirla.py`). Aynı çalışmanın 40.000 resimlik sınıflandırma seti, kaynak fotoğraf bilgisi içermediği ve fotoğraf bazında bölmeye izin vermediği için kullanılmamıştır.
- **Test verisi:** [kesinleşecek: Logitech C270 ile [yer/bina] beton yüzeylerinde, eğitim verisinden bağımsız olarak çekilmiş N adet 1280×720 görüntü; maskeler elle çizilmiştir. Biçim: [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats) sayfasındaki segmentasyon biçimi (`goruntuler/`, `maskeler/`, `siniflar.txt`; 0 = arkaplan, 1 = çatlak, 255 = yok say). Görüntülerde kişisel veri bulunmaz.]
- **Eğitim süreci:** [kesinleşecek: ortam (ör. Ubuntu/WSL2, NVIDIA GPU), epoch sayısı, süre, kayıp fonksiyonu, veri artırma; betikler `training/` altında]
- **Hızlandırıcıya derleme:** [kesinleşecek: PyTorch → ONNX dönüşümü ve TIDL derleme adımları, nicemleme (8/16 bit) ve kalibrasyon verisi]
- **Hızlandırıcıda / CPU'da çalışan kısım:** [kesinleşecek: TIDL'de çalışan katmanlar ve CPU'da kalanlar. Planlanan dağılım: segmentasyon ağı C7x/MMA hızlandırıcısında; kamera okuma, kesitleme, iskelet çıkarma ve uzunluk/genişlik ölçümü CPU'da.]
- **Hazır model kullanıldıysa:** [kesinleşecek: ön eğitimli omurga kullanılırsa kaynağı ve lisansı]

## Sonuçlar

[`olcum/calistir.py` ile `test-seti/` üzerinde elde edilen sonuçlar (`sonuc.json`).]

| | Değer |
|---|---|
| Çatlak IoU | |
| Çatlak F1 (Dice) | |
| FPS | |
| Gecikme ortalama / p95 (ms) | |

Planlanan ek karşılaştırmalar:

- **İki test seti:** ODTÜ test fotoğrafları (aynı veri kaynağı) ve kendi C270 çekimlerimiz (farklı kamera, farklı bina). Aradaki fark, modelin yeni ortamlara ne kadar genellendiğini gösterir.
- **Hızlandırıcı ve yalnız CPU:** Aynı model TIDL hızlandırıcısında ve yalnızca CPU'da çalıştırılarak hız kazanımı ve doğruluk farkı (nicemleme etkisi) raporlanacak.

## Demo videosu

[YouTube bağlantısı (liste dışı)]

Videoda kart, C270 kamera ve monitör aynı kadrededir. Kamera, eğitim ve test setinde bulunmayan gerçek bir çatlaklı beton duvar boyunca gezdirilir; çatlaklar ekranda canlı olarak işaretlenir, uzunluk/genişlik ve FPS gösterilir. Ardından sağlam bir yüzeyde yanlış alarm verilmediği gösterilir. Çekim 30–90 saniye, kesintisiz ve kurgusuzdur.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Bu yarışma süresinde yapılanlar: fotoğraf bazında sızıntısız veri hazırlama hattı, segmentasyon modelinin eğitimi, ONNX'e dönüştürülmesi ve TIDL ile T3-GEM-O1 hızlandırıcısı için derlenmesi, C270 ile gerçek zamanlı kart üstü uygulama, çatlak uzunluğu/genişliği ölçümü ve kendi çekimlerimizden oluşan bağımsız test seti.

## Kullanılan yapay zekâ araçları

- **Claude (Anthropic):** Yarışma şartnamesinin ve referans reponun incelenmesi, proje fikrinin ve yöntemin tartışılması, GitHub iş akışının planlanması, veri hazırlama betiğinin (`training/veri_hazirla.py`) ilk sürümünün yazılması ve bu README'nin taslağı. Üretilen kod takım tarafından incelenip test edilmiştir.
- [Varsa diğer araçlar]

## Takım ve lisans

- **Takım:** ALTAI
- **Takım Kaptanı:** hasanclkk
- **Üyeler:** hasanclkk, taha-coban, iremcakmk
- **Danışman:** [var / yok]
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - *Concrete Crack Segmentation Dataset*, Ç. F. Özgenel, Mendeley Data, 2019, DOI: [10.17632/jwsn7tfbrp.1](https://doi.org/10.17632/jwsn7tfbrp.1), CC BY 4.0. İlgili yayın: Özgenel, Ç.F., Gönenç Sorguç, A. "Performance Comparison of Pretrained Convolutional Neural Networks on Crack Detection in Buildings", ISARC 2018, Berlin.
  - OpenCV (Apache 2.0), NumPy (BSD-3-Clause)
  - TI Edge AI SDK / TIDL ([kesinleşecek: lisans])
  - [Eğitimde kullanılan çerçeve, ör. PyTorch (BSD-3-Clause)]
