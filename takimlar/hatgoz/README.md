<p align="center">
  <img src="docs/banner.svg" alt="HATGÖZ: sualtı boru hattı bölütleme, T3 Gemstone O1 üzerinde C7x + MMA" width="100%">
</p>

<p align="center">
  <a href="https://youtu.be/tSKLLTb2vf8"><b>▶ Demo videosunu izleyin</b></a> · T3 Gemstone O1 üzerinde canlı çalışma
</p>

# HATGÖZ

**HATGÖZ**, su altı aracının kamerasında boru hattını bulur, hattın açısını ve görüntü merkezine uzaklığını T3 Gemstone O1 üzerinde hesaplar.

[Model seçimi](#model) · [Kurulum](#kurulum-ve-çalıştırma) · [Sonuçlar](#sonuçlar) · [Demo](#demo-videosu) · [Final planı](#final-etabı-geliştirme-planı)

## Problem ve kullanım senaryosu

Akıntı aracı yana sürüklediğinde boru kadrajdan çıkabilir. Bunu dalıştan sonra fark edersek aynı hattı yeniden taramamız gerekir. Yüzeyle bağlantı sınırlı olduğu için her kareyi araçta işliyoruz.

[Canlı demoda](src/canli_demo.py) mavi alan boruyu, sarı çizgi hattın yönünü gösterir. Açı, hattın dikey eksene göre eğimini verir. Uzaklık ise hattın görüntü merkezinden ne kadar saptığını gösterir. Mevcut sürüm sağ ve sol sapmayı ayırt etmiyor.

## Donanım düzeneği

Wi-Fi kamerasından gelen görüntüyü T3 Gemstone O1 üzerinde işliyoruz. Aynı ağdaki bir tarayıcıdan canlı görüntüyü, hattın açısını ve merkezden sapmasını izleyebiliyoruz.

| Bileşen | Ayrıntı |
|---|---|
| Kart | T3 Gemstone O1, TI AM67A: 4 adet Arm Cortex A53 1,4 GHz, iki derin öğrenme hızlandırıcısı (her biri C7x DSP ve MMA), TI'ye göre toplam 4 TOPS'a kadar, 4 GB LPDDR4 |
| Kamera | Kartla aynı ağdaki Wi-Fi kamerası, HTTP üzerinden MJPEG ya da RTSP yayını. USB ile bağlanan UVC kameralar da destekleniyor (`/dev/videoN`) |
| Bağlantı | Yerel ağ. Yayını kart üzerinde OpenCV ve FFmpeg okuyor; çıkarım karttan çıkmıyor |
| Test ortamı | Su dolu küvet ve içine yerleştirilen metal spiral duş hortumu. Kamera hortumu görecek biçimde sabitlendi |
| Gösterim | Aynı ağdaki bir dizüstünün tarayıcısı. Yalnızca görüntüler, hiçbir hesap yapmaz |

<details>
<summary>Görüntünün kart üzerinde nasıl işlendiğini gösteren şema</summary>

![HATGÖZ iş akışı](docs/akis.svg)

</details>

## Kurulum ve çalıştırma

T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) ve `t3-gem-o1-edgeai 11.0` kurulu kartta aşağıdaki komutları çalıştırın. [Model ve TIDL dosyaları](model/README.md) depoda hazır. İlk kurulumdan sonra değerlendirme çevrimdışı çalışır.

```bash
git clone https://github.com/fkuyumcu/challenge-01.git
cd challenge-01
sudo python3 olcum/calistir.py --takim hatgoz
```

<details>
<summary>Canlı kamerayı ve tarayıcı panelini çalıştırma</summary>

Kartı Wi-Fi kamerasıyla aynı ağa bağlayın. Depo kökünde aşağıdaki komutları çalıştırın. İstendiğinde kameranın HTTP veya RTSP yayın adresini girin.

```bash
sudo apt install -y python3-opencv python3-pil fonts-dejavu-core
cd takimlar/hatgoz
read -r -p "Kamera yayın adresi: " KAMERA_URL
sudo -E python3 src/canli_demo.py --kaynak "$KAMERA_URL"
```

Aynı ağdaki bir tarayıcıdan `http://<kart-ip>:8080` adresini açın. Kamerasız deneme için `--kaynak test-seti/goruntuler` kullanabilirsiniz.

C7x bağlantısını kontrol etmek için `dmesg | grep -E "rpmsg host is online|creating channel rpmsg_chrdev"` komutunu çalıştırın. Her çevrimiçi kanal için bir `creating channel rpmsg_chrdev` kaydı yoksa kartı yeniden başlatın.

</details>

## Model

### Neden DeepLabV3+ ve MobileNetV2?

Model seçiminde [Texas Instruments’ın AM67A için yayımladığı bölütleme örneğini](https://software-dl.ti.com/jacinto7/esd/processor-sdk-linux-am67a/11_00_00/exports/edgeai-docs/common/edgeai_dataflows.html) referans aldık. TI bu örnekte DeepLabV3-Lite ile MobileNetV2’yi birlikte kullanıyor. Biz de HATGÖZ için **MobileNetV2 omurgalı hafif bir DeepLabV3+** geliştirip SubPipeMini üzerinde eğittik.

Araç yükseldikçe boru görüntüde inceliyor. DeepLabV3+ farklı ölçeklerdeki ayrıntıları birleştirerek boruyu piksel düzeyinde ayırmamızı sağlıyor. MobileNetV2 ise bu iş için gereken hesap yükünü düşük tutuyor.

Gemstone O1’de bu mimariyi seçmemizin en önemli nedeni **C7x + MMA uyumuydu**. [Modeli](training/model.py) yalnızca [TIDL’nin desteklediği işlemlerle](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/docs/supported_ops_rts_versions.md) kurduk. Böylece **128 ONNX düğümünün tamamı** arada CPU’ya iş aktarmadan hızlandırıcıda çalışıyor. A53 çekirdekleri görüntüyü hazırlıyor, maskeyi oluşturuyor ve boru piksellerine bir doğru uydurarak hattın açısını ve merkeze uzaklığını hesaplıyor.

### Eğitim ve değerlendirme

[SubPipeMini](https://zenodo.org/records/12666132) tek bir dalıştan 647 etiketli RGB kare içeriyor. Benzer karelerin hem eğitime hem teste girmesini önlemek için veriyi çekim sırasına göre böldük. Eğitimde 420, doğrulamada 77, [testte](test-seti/README.md) son 110 kareyi kullandık. Kümeler arasında 20’şer kareyi dışarıda bıraktık. Test maskeleri tek kanallı PNG biçiminde (0 arka plan, 1 boru).

Test piksellerinin yaklaşık %16’sı boruya ait. Tüm görüntüyü arka plan sayan bir model bile %84 doğruluğa ulaşabilir. Bu yüzden her sınıf için tahminle etiketin kesişim alanını birleşim alanına bölüyoruz (IoU). İki sınıfın ortalamasını **mIoU** olarak bildiriyor, boru IoU değerini ayrıca veriyoruz.

<details>
<summary>Eğitim, ONNX ve INT8 derleme ayarları</summary>

- 2704 × 1520 görüntüleri 512 × 512 piksele küçülttük. Modelin girdisi RGB, çıktısı her piksel için boru ve arka plan puanlarıdır.
- MobileNetV2’yi torchvision’ın ImageNet ağırlıklarıyla başlattık. Tüm ağı Apple M2 üzerinde PyTorch ile eğittik. AdamW, 0,0003 başlangıç öğrenme oranı, 8 karelik gruplar ve çapraz entropi ile Dice kaybı kullandık. Doğrulamada en iyi boru IoU değerini 19. epokta aldık.
- ONNX modelini (opset 17, IR 9) x86 Linux’ta `edgeai-tidl-tools 11_00_06_00` ile INT8’e dönüştürdük. Kalibrasyon için yalnızca eğitim bölümünden 20 kare seçtik.
- [Eğitim adımlarını](training/README.md) izledikten sonra teslimdeki ayarlarla derlemek için `training/` dizininde aşağıdaki komutu kullanın.

```bash
python3 derle.py --onnx model.onnx --kalibrasyon kalibrasyon --kare 20 --dongu 10 --olcek-tipi 4 --cikti artifacts
```

</details>

## Sonuçlar

T3 Gemstone O1 üzerinde 110 test karesinde ölçtüğümüz sonuçlar aşağıda. Süreler yalnızca model çıkarımını kapsıyor. Kamera aktarımı, ön işleme ve çizim bu ölçüme dahil değil.

| C7x + MMA (INT8) | Sonuç |
|---|---:|
| **mIoU** | **<!--O:miou-->0,7868<!--/O-->** |
| Arka plan IoU | <!--O:arka_iou-->0,9105<!--/O--> |
| Boru Dice / piksel doğruluğu | <!--O:dice-->0,7975<!--/O--> / <!--O:piksel-->0,9239<!--/O--> |
| Ortalama gecikme / p95 | <!--O:gecikme_ort-->49,12<!--/O--> ms / <!--O:gecikme_p95-->49,96<!--/O--> ms |
| Çıkarım hızı | <!--O:fps-->20,4<!--/O--> kare/sn |

Aynı kartta FP32 modelin yalnızca CPU ile çıkarım süresi kare başına <!--O:cpu_ms-->2006<!--/O--> ms oldu. Hızlandırıcıyla **<!--O:hizlanma-->40,8<!--/O--> kat** hız kazandık. İki sürümün piksel bazında maske uyumu <!--O:uyum-->%99,5<!--/O--> oldu.

<details>
<summary>Kalibrasyon, veri artırma ve farklı ortam testi</summary>

İlk INT8 derlemesinde boru IoU değeri 0,4254’tü. Kanal başına ayrı ölçek kullanıp kalibrasyonu 5 döngüden 10’a çıkardığımızda <!--O:boru_iou-->0,6632<!--/O--> değerine ulaştık. Aynı 110 karede PyTorch FP32 sonucu 0,6643’tü.

Eğitimde su altındaki renk kaybını, bulanıklığı ve ışık değişimini [taklit ettiğimizde](training/augment.py) doğrulama kümesindeki boru IoU değeri 0,8255’ten 0,8461’e çıktı.

[Küvet deneyinde](kuvet-seti/README.md) suya yerleştirdiğimiz metal hortumun 20 görüntüsünü kullandık. Bu kareleri eğitim, kalibrasyon ve model seçiminin dışında tuttuk.

| Küvet deneyi | Sonuç |
|---|---:|
| mIoU | <!--O:kuvet_miou-->0,8340<!--/O--> |
| Boru IoU / arka plan IoU | <!--O:kuvet_boru_iou-->0,7323<!--/O--> / <!--O:kuvet_arka_iou-->0,9357<!--/O--> |
| Boru Dice / piksel doğruluğu | <!--O:kuvet_dice-->0,8455<!--/O--> / <!--O:kuvet_piksel-->0,9453<!--/O--> |

Her iki test de piksel düzeyindeki örtüşmeyi ölçüyor. Akıntı altında otonom hat takibini henüz sahada sınamadık.

</details>

## Demo videosu

**YouTube** · <!--O:video-->[HATGÖZ canlı demosunu izle](https://youtu.be/tSKLLTb2vf8)<!--/O-->

| Deniz tabanındaki boru | Canlı denemede kullandığımız metal hortum |
|---|---|
| ![SubPipeMini test kümesinde deniz tabanındaki boru](test-seti/goruntuler/ornek_101.jpg) | ![Wi-Fi kamerasıyla küvette çektiğimiz metal hortum](kuvet-seti/goruntuler/ornek_008.jpg) |
| [SubPipeMini](https://zenodo.org/records/12666132) · Oceanscan-MST · CC BY 4.0 | [Under Pressure küvet deneyi](kuvet-seti/README.md) |

İki kare de işlenmemiş kamera görüntüsüdür. Canlı denemede kamerayı sabit tutup hortumu hareket ettirerek ekrandaki açı ve uzaklık değerlerini izledik.

## Bu yarışmadaki katkı

Under Pressure olarak daha önce su altı aracımızın kontrol sistemini geliştirdik ve Gemstone O1 üzerinde PX4’ü çalıştırdık. **HATGÖZ’ü bu yarışma için geliştirdik.** Boru bölütleme modelini eğittik, karta uyarladık ve canlı takip paneliyle değerlendirme betiğini hazırladık.

## Final etabı geliştirme planı

Finalde [SubPipe’ın tam veri setindeki](https://github.com/remaro-network/SubPipe-dataset) kamera kayıtlarını DVL hız ölçümleri, ataletsel navigasyon verileri, derinlik ve tabandan yükseklik bilgileriyle eşleştireceğiz. Boru kısa süreliğine görünmediğinde yan taramalı sonarın takibe katkısını da sınayacağız.

Hedefimiz, aracın hareketini ve hattın hangi tarafa kaydığını birlikte hesaplayıp PX4’e aktarmak. Mevcut sürüm yalnızca kamera görüntüsünü kullanıyor.

## Kullanılan yapay zekâ araçları

Betiklerin yazımı ve hata ayıklama, TI belgelerinin ve yarışma şartnamesinin incelenmesi ve README’nin ilk taslağı için Claude’dan (Anthropic) yararlandık. README’yi düzenlerken ChatGPT’den (OpenAI) destek aldık. Modeli ekip olarak eğitip derledik ve karttaki ölçümleri kendimiz yaptık.

## Takım ve lisans

- **Takım:** Under Pressure
- **Proje:** HATGÖZ
- **Takım Kaptanı:** fkuyumcu
- **Üyeler:** fkuyumcu, plnalaca, eceakdeemir, tuncayarda, Clas0512
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**

| Bileşen | Kaynak | Lisans |
|---|---|---|
| SubPipe / SubPipeMini veri seti | [Zenodo 12666132](https://zenodo.org/records/12666132), Oceanscan-MST | CC BY 4.0 |
| MobileNetV2 ImageNet ağırlıkları (yalnızca başlangıç) | torchvision `MobileNet_V2_Weights.IMAGENET1K_V1` | BSD-3-Clause (torchvision); ağırlıklar ImageNet'in kullanım koşullarına da tabi olabilir |
| PyTorch, torchvision | pytorch.org | BSD-3-Clause |
| ONNX | onnx.ai | Apache-2.0 |
| ONNX Runtime (kartta TI'nin TIDL'li sürümü) | onnxruntime.ai, t3-onnxruntime | MIT |
| TI edgeai-tidl-tools 11_00_06_00 | [GitHub](https://github.com/TexasInstruments/edgeai-tidl-tools/tree/11_00_06_00) | Texas Instruments Text File License |
| NumPy, SciPy | numpy.org, scipy.org | BSD-3-Clause |
| Pillow | python-pillow.org | MIT-CMU (HPND) |
| OpenCV | opencv.org | Apache-2.0 |

SubPipe veri seti için atıf

> SubPipe is a public dataset of a submarine outfall pipeline, property of Oceanscan-MST. This dataset was acquired with a Light Autonomous Underwater Vehicle by Oceanscan-MST, within the scope of Challenge Camp 1 of the H2020 REMARO project.

[SubPipe makalesi](https://arxiv.org/abs/2401.17907) · [TI derleme ayarları](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/docs/tidl_fsg_quantization.md) · [Yarışma değerlendirme betiği](../../olcum/README.md)
