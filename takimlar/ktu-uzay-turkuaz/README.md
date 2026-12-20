# Göster-Öğret: kart üzerinde az örnekli görsel kusur denetimi

Operatör kamerayla sağlam ürünün 10-15 fotoğrafını çeker; sistem birkaç saniyede öğrenir, sonra her ürünü T3 Gemstone O1 üzerinde sağlam / kusurlu olarak işaretler ve kusurun yerini ısı haritasıyla gösterir. Kusurlu örnek, etiket ya da yeniden eğitim gerekmez.

## Problem ve kullanım senaryosu

Küçük üretim hatlarında ve atölyelerde ürün sık sık değişir, kusurlar ise seyrek ve her seferinde farklıdır. Her yeni ürün için kusurlu örnek toplayıp etiketlemek ve model eğitmek pratik değildir. Göster-Öğret kusurlu ürün örneği gerektirmez, yalnızca sağlam ürünün nasıl göründüğünü öğrenir ve ondan sapan bölgeyi kusur sayar. Yeni ürüne geçmek, ürünün 10-15 kez fotoğrafını çekmek kadar sürer.

Uçta çalışmasının nedenleri:

- **İnternetsiz ve gecikmesiz:** Karar hat başında verilir; ağ kesintisi denetimi durdurmaz. Görüntü kartın dışına çıkmaz.
- **Ürün görüntüleri gizli kalır:** Üretim görüntüleri buluta gönderilmez.
- **Düşük maliyet ve güç:** Bilgisayar ya da sunucu gerekmez. Ağ C7x/MMA hızlandırıcısında 43 ms'de çalışır, aynı ağ
  kartın işlemcisinde ~80 kat yavaştır (aşağıdaki Sonuçlar).
- **Öğretme de kartta çalışır:** Yalnızca çıkarım değil, yeni ürünü öğrenme de kart üzerinde, saniyeler içinde yapılır.

## Donanım düzeneği

- T3 Gemstone O1 (TI AM67A): ağ C7x/MMA hızlandırıcısında (TIDL, INT8), geri kalanı Cortex-A53 çekirdeklerinde.
- USB kamera; üründen 15-20 cm uzakta, sabit.
- Masa lambası: pozlama ve beyaz dengesi açılışta kilitlenir, ışık demo boyunca sabit kalmalıdır.
- HDMI monitör (masaüstü yok, doğrudan DRM/KMS) ve karta takılı USB klavye.

Demo için ağ bağlantısı, bilgisayar ya da tarayıcı gerekmez.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

```bash
# Kurulum: ek Python ya da sistem paketi yok (requirements.txt ve apt.txt boş); model dosyaları repoda (model/).
# Yalnızca canlı demo için, USB kamera sürücüsü (bir kez; değerlendirme bunu gerektirmez):
sudo apt install kernel-module-uvcvideo-6.12.24-ti

# Uygulamayı çalıştırma (takım klasöründen): kamera + HDMI monitör + karttaki USB klavye
sudo ./demo.sh

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim ktu-uzay-turkuaz
```

Demo kullanımı ([docs/demo.md](docs/demo.md)): sağlam ürünü görüntünün ortasına koyup **Boşluk** ile 12-15 kez öğretin (her seferinde ürünü biraz oynatın), **Enter** ile denetlemeye geçin. **↑ / ↓** hassasiyeti değiştirir, **R** (iki kez) hafızayı siler, **Esc** (iki kez) çıkar. Tuşlar SSH terminalinden de çalışır; `sudo ./demo.sh --ui web` monitör yerine tarayıcıda gösterir. Hızlandırıcı root ister; root olmadan ağ işlemcide çalışır (görüntü başına ~3,5 sn).

## Model

- **Mimari:** ImageNet ağırlıklı WideResNet50-2'nin `layer3`'e kadar olan kısmı (eğitimsiz). `layer2` ve 2× büyütülmüş `layer3` çıktıları 3×3 ortalamayla birleştirilir (1536 boyut), sabit tohumlu rastgele bir izdüşüm (1×1 evrişim) 128 boyuta indirir. Giriş 320×320 RGB, çıkış 40×40×128 yama gömmesi (giriş boyutu ayrılmış VisA kategorilerinde seçildi: AUROC@10 256'da 0,941, 320'de 0,952, 384'te 0,952; 320 daha hızlı). Üzerinde PatchCore yöntemine (Roth vd., CVPR 2022) dayanan bir hafıza çalışır:
  1. **Öğretme:** sağlam görüntünün 1600 yama gömmesi hafızaya yazılır. "Novelty" seçimiyle yalnızca hafızadakilerden uzak yamalar eklenir, en fazla 4096.
  2. **Eşik:** son 5 öğretilen görüntü hafızanın dışında tutulup puanlanır; eşik = ortalama + 3 standart sapma. Sonra onlar da hafızaya eklenir.
  3. **Denetleme:** her yamanın hafızadaki en yakın komşusuna uzaklığı (tek matris çarpımı) 40×40 ısı haritasını verir; Gauss yumuşatmadan sonra en yüksek 10 yamanın ortalaması kusur puanıdır. Canlı uygulamada son 3 puanın ortancası ve histerezis kararın titremesini önler.
- **Model biçimi:** ONNX (opset 17) + TIDL derlenmiş dosyaları (`model/artifacts/`).
- **Model dosyaları:** `model/feature_net.onnx`, `model/model.json`, `model/artifacts/`.
- **Görev türü:** Az örnekli görsel anomali tespiti (görüntü düzeyinde puan + ısı haritası); etiket ve yeniden eğitim yok, öğrenme sağlam örnekleri hafızaya yazmaktır.
- **Başarım metriği ve gerekçesi:** 10 sağlam referansla görüntü düzeyinde AUROC, 5 ürünün ortalaması (`ortalama_goruntu_AUROC_10_ornek`). AUROC, kusurlu görüntülerin sağlamlardan daha yüksek puan alma olasılığıdır: 1 kusursuz ayrım, 0,5 rastgele. Eşikten bağımsızdır; böylece özniteliklerin ve hafızanın kalitesini, eşiği ayarlama becerisinden ayrı ölçer. Az örnekli anomali tespitinde (MVTec AD, VisA) standart ölçüt olduğu için sonuç yayımlanmış çalışmalarla karşılaştırılabilir. K=10, demoda öğretilen örnek sayısına yakındır; K=5 ve K=20, ürün başına AUROC, öğretme süresi, FPS ve gecikme de `sonuc.json`'da raporlanır.
- **Eğitim verisi:** Gönderilen ağ eğitilmedi; ImageNet ağırlıkları torchvision'dan hazır alındı. Kararlar (giriş boyutu, hafıza politikası, damıtma denemeleri) VisA veri setinde verildi (CC BY 4.0, yalnızca sağlam görüntüler): 9 kategori geliştirme, 3 kategori (`candle`, `cashew`, `pcb4`) yalnızca doğrulama için ayrıldı. INT8 kalibrasyonu VisA'nın geliştirme kategorilerinden 20 görüntüyle yapıldı. VisA repoya konmadı; `training/prepare_data.py` indirir.
- **Test verisi:** `test-seti/`, MVTec AD veri setinden 5 ürün × (20 sağlam referans + 35 sağlam sorgu + 35 kusurlu sorgu) = 450 görüntü (vida, somun, ilaç, transistör, şişe), 640×640 JPEG. Biçim [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats) sayfasındaki "Diğer" türüdür: `etiketler.csv` (dosya, ürün, referans/sorgu, 0/1), `kaynak.csv` (MVTec'teki asıl dosya ve kusur türü). Seçim kuralı sabit ve betikle tekrarlanabilir (`training/build_testset.py`). MVTec AD hiçbir aşamada (eğitim, kalibrasyon, model seçimi) kullanılmadı. Ayrıntı ve lisans: [test-seti/README.md](test-seti/README.md).
- **Eğitim süreci:** WideResNet50-2'den ResNet18 öğrenciye öznitelik damıtma denendi (VisA, 9 kategorinin sağlam görüntüleri; 5 deneme). En iyi öğrenci ayrılmış kategorilerde AUROC@10 0,899 ile hazır ResNet18 taban çizgisinin (0,913) altında kaldı; eğitimsiz WideResNet50-2 + rastgele izdüşüm kartta INT8 ile 0,935 verdi (256 giriş) ve hızlandırıcıda 28 ms'de çalıştığı için o gönderildi. Referansları döndürerek/aynalayarak hafızayı çoğaltmak da denendi (vida gibi rastgele yönlü ürünler için); VisA'da kazandırmadı (sınırsız hafızada 0,942 → rot90 0,940, ayna 0,936) ve aramayı ~3 kat yavaşlattığı için kullanılmadı. Ayrıntılar, betikler ve tablo: [training/README.md](training/README.md).
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools 11_00_06_00 (`training/compile_tidl.py`), INT8, eğitim kategorilerinden 20 kalibrasyon görüntüsü.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Ağın tamamı tek alt graf olarak C7x/MMA'da: alt grafın girişi `image`, çıkışı `embedding` (`model/artifacts/onnxrtMetaData.txt`); 103 ONNX düğümünden 102'si TIDL'e atanmış (`allowedNode.txt`; kalan, yüklemede sabite katlanan `Constant`); kartta çalışma günlüğü `Offloaded Nodes - 102, Total Nodes - 102` yazıyor, CPU'ya ağ katmanı düşmüyor. CPU'da: ön işlem (ölçekleme, normalleştirme), hafızada en yakın komşu araması (numpy/OpenBLAS), ısı haritası ve karar.
- **Hazır model kullanıldıysa:** torchvision WideResNet50-2 ImageNet ağırlıkları (`IMAGENET1K_V1`, torchvision BSD-3-Clause).

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde, kartta (TIDL hızlandırıcısı, root, internetsiz), durum `basarili`; `sonuc.json`:

| | Değer |
|---|---|
| Ortalama görüntü AUROC, 10 referans | 0,848 |
| AUROC, 5 / 20 referans | 0,820 / 0,869 |
| FPS | 5,7 |
| Gecikme ortalama / p95 (ms) | 177 / 190 |
| Öğretme süresi, 10 referans | 1,7 sn |

Görüntü başına süre: ön işlem 7 ms, ağ 43 ms (hızlandırıcı), hafıza araması 122 ms (CPU, 1600 yama × 4096 hafıza).

| Ürün (K=10) | Vida | Somun | İlaç | Transistör | Şişe |
|---|---|---|---|---|---|
| AUROC | 0,619 | 0,933 | 0,886 | 0,804 | 1,000 |

**Hızlandırıcı ve CPU:** Aynı ağ kartın işlemcisinde (onnxruntime, 4 çekirdek) görüntü başına ~3,5 sn sürüyor; hızlandırıcıda 43 ms, yani ~80 kat hızlı. INT8 hızlandırıcı çıktısı float CPU çıktısına çok yakın: kosinüs benzerliği 0,987 (`sonuc.json`'da `hizlandirici_cpu_kosinus`). INT8 nicemlemenin kaybı küçük: VisA'nın ayrılmış kategorilerinde, 256 girişli önceki modelde AUROC@10 0,940'tan (PC, float) 0,935'e (kart, INT8) indi.

**Sınırlar:** Vida gibi her görüntüde farklı yönde duran ürünlerde başarım düşük (0,619): hafıza yamaları yönle birlikte değiştiği için sağlam vida da "yeni" görünüyor. Işık ve kamera konumu öğretme ile denetleme arasında değişmemelidir.

## Demo videosu

[https://youtube.com/shorts/5Xgw1Y2Dbbk](https://youtube.com/shorts/5Xgw1Y2Dbbk)

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Yöntem literatürdeki PatchCore'a dayanır; yöntemin T3 Gemstone O1'e uyarlanması (ağın hızlandırıcı için seçimi, küçültülmesi ve INT8 derlenmesi, karta göre hafıza seçimi ve hızlı arama), kart üzerinde öğretme ve denetleme yapan canlı uygulama, test seti ve değerlendirme bu yarışma süresinde yapıldı.

## Kullanılan yapay zekâ araçları

Claude (Anthropic, Claude Code): Kodun büyük kısmının yazımı, kartta hata ayıklama. Donanım kurulumu, planlama, kararlar, kartta denemeler ve demo takım tarafından yapıldı.

## Takım ve lisans

- **Takım:** KTÜ Uzay Turkuaz
- **Takım Kaptanı:** enesyigityilmaz
- **Üyeler:** enesd-r, ErenSbr, MiracOzturk-61
- **T3 Gemstone Forum Profil Bağlantıları:**
[https://community.t3gemstone.org/u/enesyigityilmaz/summary](https://community.t3gemstone.org/u/enesyigityilmaz/summary)
[https://community.t3gemstone.org/u/enesd-r/summary](https://community.t3gemstone.org/u/enesd-r/summary)
[https://community.t3gemstone.org/u/yakup_eren_arabul/summary](https://community.t3gemstone.org/u/yakup_eren_arabul/summary)
[https://community.t3gemstone.org/u/miracozturk-61/summary](https://community.t3gemstone.org/u/miracozturk-61/summary)
- **Danışman:** Yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - WideResNet50-2 ImageNet ağırlıkları, torchvision (BSD-3-Clause). torchvision'a göre hazır ağırlıklar eğitildikleri veri setinin koşullarına da tabi olabilir (ImageNet).
  - MVTec AD veri seti, `test-seti/` görüntüleri: CC BY-NC-SA 4.0, ticari kullanılamaz; reponun MIT lisansı bu görüntüleri kapsamaz. Bergmann vd., "A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection", CVPR 2019.
  - VisA veri seti (Amazon, `amazon-science/spot-diff`): CC BY 4.0. Yalnızca model seçimi ve INT8 kalibrasyonu için; repoda yok.
  - PatchCore yöntemi: Roth vd., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022. Kodu kullanılmadı, yöntem yeniden yazıldı.
  - TI edgeai-tidl-tools 11_00_06_00: Texas Instruments Text File License. `model/artifacts/` bu araçlarla derlendi.
  - Kartta hazır gelenler: ONNX Runtime + TIDL (MIT ve TI lisansları), OpenCV (Apache-2.0), NumPy (BSD-3-Clause), DejaVu yazı tipleri (arayüzde).
  - PC'de: PyTorch ve torchvision (BSD-3-Clause), ONNX (Apache-2.0).
