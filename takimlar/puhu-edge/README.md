# GeceGör-SAR

Puhu Edge, düşük ışıkta insan ve araç tespiti için GainNet ile YOLOX-S-Lite’ı tek ONNX modelinde birleştirdi. T3 Gemstone O1, USB kamera görüntüsünü çevrimdışı işler. Bilgisayar yalnızca sonucu gösterir.

[![GeceGör-SAR canlı gösterimi. Üstte kart ve kamera düzeneği, altta ham görüntü ve insan tespiti.](docs/canli-demo.jpg)](https://youtu.be/nn1VR4fjCes)

[72 saniyelik canlı gösterimi izle](https://youtu.be/nn1VR4fjCes) · Görüntüdeki yüzler gizlendi. Bu iç mekân çekimi sistemin çalışmasını gösterir. Doğruluk ölçümü ayrı bir düşük ışık fotoğraf kümesinde yapıldı.

**Kartta ölçülen sonuçlar** · 85 fotoğrafta **0,7844 mAP@0.5** · Canlı kamerada **yaklaşık 30 FPS** · Yayın kapalıyken **45,4 ms** ortalama gecikme

[Çalışma akışı](docs/mimari.md) · [Ölçüm kayıtları](docs/olcumler/README.md) · [Eğitim](training/README.md) · [TIDL derleme](training/tidl/README.md) · [Demo videosu](#demo-videosu)

## Problem ve kullanım senaryosu

Gece arama kurtarma çalışmalarında operatörün karanlık bölgelerdeki hedefleri seçmesi zorlaşır. Sistem, ham görüntüyü ve aydınlatılmış görüntüdeki tespitleri yan yana gösterir. Çıkarım kartta yapıldığı için sahada internet bağlantısı gerekmez. Boş bir kare, bölgede kimse olmadığını kanıtlamaz.

## Donanım düzeneği

<img src="docs/gemstone-o1.jpg" align="right" width="138" alt="Deneme sırasında kullanılan T3 Gemstone O1 kartı ve kablo bağlantıları">

| Bileşen | Görev |
|---|---|
| T3 Gemstone O1, TI AM67A | İki C7x-MMA çekirdeğinde eşzamanlı çıkarım |
| Logitech Brio 100 | USB üzerinden 640 × 480 MJPG, 30 FPS |
| İsteğe bağlı bilgisayar | Ethernet üzerinden MJPEG akışını gösterir |

Kamera doğrudan karta bağlıdır. Gösterimde sabit kamera kullanıldı.

<br clear="right">

## Kurulum ve çalıştırma

Jüri referansı T3 Gemstone OS Minimal v2026.1 ve Edge AI 11.0’dır. Ölçümlerimizi SD kartta **v2026.3**, Ubuntu 22.04 ve `t3-gem-o1-edgeai 11.0-3` ile aldık. v2026.1 üzerinde doğrulama yapmadık.

Edge AI ortamı kurulu kartta depo kökünden çalıştırın. Model, derlenmiş dosyalar ve test verisi depoda bulunur. Test için kamera gerekmez.

```bash
python3 olcum/kontrol.py
sudo python3 olcum/calistir.py --takim puhu-edge
```

Sonuç dosyası `sonuclar/<tarih-saat>/puhu-edge/cikti/sonuc.json` altında oluşur. Alanları [kart çıktısıyla](docs/olcumler/kart_test_seti.json) karşılaştırın.

Canlı gösterim için kartta USB kamerayı takın. Değerlendirme kurulumunu tamamladıysanız ilk `sudo` satırını atlayın.

```bash
cd takimlar/puhu-edge
sudo bash -c 'set -a; . /opt/t3-edgeai-env; set +a; ./kurulum.sh'
sudo bash -c 'set -a; . /opt/t3-edgeai-env; set +a; python3 src/demo_live.py --web 127.0.0.1:8080 --esik 0.65'
```

Kartta tarayıcıdan `http://127.0.0.1:8080/` adresini açın. Başka bir bilgisayardan izlemek için [SSH tüneli ve kamera ayarlarına](docs/mimari.md) bakın. Çıkmak için Ctrl+C kullanın.

## Model

| Özellik | Uygulama |
|---|---|
| Görev | İnsan ve araç için sınırlayıcı kutu ve güven puanı |
| Giriş | RGB, uint8, `1 × 3 × 640 × 640` |
| Mimari | GainNet, 160 × 160 renk kazanç haritası üretir. YOLOX-S-Lite aydınlatılmış kareyi işler. |
| Dosyalar | [ONNX opset 11](model/gecegor.onnx) ve [TIDL derleme çıktısı](model/artifacts.zip) |
| Hesaplama | TIDL, 212 düğümün tamamını C7x’e aktarır. CPU ön işleme, kutu çözümü ve NMS yapar. |
| Eğitim | Open Images V7’den 34.877 kare, ayrı 400 doğrulama karesi. TI COCO ağırlıklarından ince ayar ve ortak eğitim, tek L4 üzerinde yaklaşık dört saat. |
| Test | [85 gerçek düşük ışık fotoğrafı](test-seti), YOLO biçiminde 105 insan ve 68 araç kutusu. Test fotoğrafçıları eğitimden çıkarıldı. |
| Derleme | TIDL 11.0 INT8, 64 eğitim karesiyle kalibrasyon. Son dokuz evrişim ve üç algılayıcı çıktısı 16 bit. |

**Neden mAP@0.5?** Operatör için hedefin sınıfı ve yaklaşık konumu önemlidir. IoU eşiğini 0,5 seçtik. Her sınıf için farklı güven eşiklerindeki kesinlik ve duyarlılığı birleştirip iki sınıfın AP değerine eşit ağırlık verdik.

[Veri ayrımı ve eğitim ayrıntıları](docs/veri.md) · [Derleme adımları](training/tidl/README.md)

## Sonuçlar

| Ölçüm | Sonuç | Kapsam |
|---|---:|---|
| İnsan AP50 / araç AP50 | 0,7824 / 0,7864 | 85 fotoğraf |
| mAP@0.5 | **0,7844** | İki sınıfın ortalaması |
| Ardışık işlem | 17,96 FPS | Ortalama 55,69 ms, p95 63,92 ms |
| Paralel dosya işleme | 21,72 FPS | Dosya okuma dahil |
| Canlı kamera | ≈30 FPS | 924 kare, sayaçlarda kayıp yok |
| Canlı gecikme | 45,4 ms | İlk 60 kare hariç, yayın kapalı |
| MJPEG istemcisi | 29,7 FPS | Ayrı SSH tüneli denemesi |

Önceki iki modelli sürümde ortalama canlı gecikme 114 ms, mAP@0.5 ise 0,796 idi. Birleşik sürümde gecikme 68,6 ms azaldı. Bunun karşılığında mAP yaklaşık 1,1 yüzde puan düştü.

Küçük ve kısmen kapalı kişiler kaçabilir. Masa üzerindeki nesnelerde yanlış alarmlar gözledik. Bu test seti saha başarımını ölçmez. Aydınlatmanın tek başına tespit başarısını artırdığını gösteremedik. [Önceki sürüm deneyleri ve sınırlamalar](docs/deneyler.md)

## Demo videosu

[GeceGör-SAR canlı gösterimini YouTube’da izle · 72 saniye](https://youtu.be/nn1VR4fjCes)

Telefon çekiminde kart ve USB kamera, monitörde ham görüntü ve tespitler birlikte görülür. Bu iç mekân sahnesi eğitim ve test fotoğraflarından ayrıdır. Çekimde ters takılan kamera için giriş 180° çevrildi. Canlı güven eşiği 0,65 olarak ayarlandı. Değerlendirme eşiği 0,001’dir.

## Bu yarışmadaki katkı

GeceGör-SAR’ı düşük ışıkta insan ve araç tespiti için geliştirdik. Kazanç ağını tasarladık, algılayıcıyı düşük ışıkta eğittik ve iki ağı birlikte ince ayarladık. Birleşik modeli TIDL için derleyip iki çekirdeğe farklı kareler dağıtan kamera uygulamasını geliştirdik.

### Final planı · Operatör destekli kamera takibi

Mevcut sürüm sabit kamerayla tespit yapıyor. Finale kalırsak ve organizasyon motorlu düzeneğe izin verirse operatörün seçtiği kişiyi iki eksenli bir kamerayla kadrajda tutmayı deneyeceğiz. GeceGör-SAR her karede insan kutularını üretecek. Ayrı bir takip algoritması seçilen kutuyu sonraki karelerle eşleştirecek. Eşleşme belirsizleşirse kamera duracak ve operatör yeniden seçim yapacak.

Tek işlem kartı olarak T3 Gemstone O1’i kullanmayı planlıyoruz. Çıkarımı C7x, kareler arası eşleştirmeyi ve kadraj kontrolünü Cortex-A53 üstlenecek. Motor sürücülerine komut vermeden önce Edge AI çalışırken kartın zamanlayıcı ve çıkış kaynaklarını doğrulayacağız. Motorlu düzenek mevcut değerlendirme için gerekli değildir.

Sabit ve hareketli kamerayı aynı yürüyüş rotasında karşılaştıracağız. Seçilen kişinin kadrajda kaldığı süreyi, merkezden sapmayı, yanlış kişiye geçiş sayısını ve uçtan uca gecikmeyi raporlayacağız.

## Kullanılan yapay zekâ araçları

- **Claude Code (Anthropic):** planlama, kod inceleme ve düzeltme, kart üzerindeki kurulum ve ölçümler, test karelerinin elemesi, dokümantasyon.
- **OpenAI Codex:** eğitim hattı, kart uygulaması ve derleme betiklerinin ilk sürümleri, testler, kod denetimi, dokümantasyon ve demo hazırlığı.
- **Google Gemini:** eğitim kodunun denetimi ve teknik araştırma.

Bu araçlar geliştirmede kullanıldı. Uygulama çalışırken hiçbir dış hizmete bağlanmaz.

## Takım ve lisans

- **Takım:** Puhu Edge
- **Takım Kaptanı:** [guldasahmet](https://github.com/guldasahmet)
- **Üyeler:** [durhasan02](https://github.com/durhasan02)
- **Danışman:** Yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**

| Ad | Kullanım | Lisans |
|---|---|---|
| [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) etiketleri, Google LLC | Eğitim ve test | CC BY 4.0 |
| Open Images V7 fotoğrafları | Eğitim ve test | CC BY 2.0 olarak listeleniyor. Test karelerinin atıfları [`docs/atif.csv`](docs/atif.csv) içinde |
| [TI edgeai-modelzoo](https://github.com/TexasInstruments/edgeai-modelzoo) `yolox_s_lite` | Algılayıcının başlangıç ağırlıkları ve mimarisi | BSD-3-Clause türü ([TI LICENSE.md](https://github.com/TexasInstruments/edgeai-modelzoo/blob/main/LICENSE.md)) |
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Megvii) | YOLOX mimarisi; YOLOX-x ile eğitimde eksik etiket tamamlama, karta gitmez | Apache-2.0 |
| [Torchvision Faster R-CNN](https://github.com/pytorch/vision) | Eğitimde etiketsiz bölgeleri bulma, karta gitmez | BSD-3-Clause |
| [OpenCV](https://github.com/opencv/opencv) | Görüntü işleme; eğitim verisinde yüz ve plaka taraması | Apache-2.0 |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) (TI sürümü) | Kartta çıkarım | MIT |
| [edgeai-tidl-tools](https://github.com/TexasInstruments/edgeai-tidl-tools) ve TIDL araçları | INT8 derleme | TI lisans koşulları |
| [ONNX](https://github.com/onnx/onnx), [Requests](https://github.com/psf/requests) | Model dışa aktarma, veri indirme | Apache-2.0 |
| [PyTorch](https://github.com/pytorch/pytorch), [NumPy](https://github.com/numpy/numpy) | Eğitim, sayısal işlem | BSD-3-Clause |
