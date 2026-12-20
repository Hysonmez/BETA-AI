# Güvenli İniş: GPS'i Kesilen İHA İçin Kamerayla İniş Alanı Bulma

GPS'i kesilen bir İHA'nın kamera görüntüsünü kart üzerinde anlamsal olarak bölütleyip güvenli iniş
alanını ve iniş noktasını gerçek zamanlı bulan uç yapay zekâ uygulaması.

## Problem ve kullanım senaryosu

GPS sinyali kesilen ya da bozulan bir İHA, güvenli bir yere inmek zorunda kalabilir. Aşağıdaki
kamera görüntüsünden bina, yol, ağaç, araç ve insan gibi tehlikeli bölgeleri ayırıp yalnızca alçak
bitki örtüsü (çimen, boş arazi) olan alanı "güvenli" sayıyor ve bu alanın içinde kenarlardan en
uzak noktayı iniş noktası olarak seçiyoruz.

Çıkarımın kart üzerinde (uçta) yapılmasının gerekçesi: GPS'in kesildiği durumda çoğu zaman haberleşme
de güvenilir değildir; bulut ya da yer istasyonuna bağlı bir çözüm tam ihtiyaç anında çalışmayabilir.
Kart üzerinde çalışan model bağlantı gerektirmez, gecikmesi düşüktür ve görüntü aracı terk etmez.

## Donanım düzeneği

> **Durum (20 Aralık 2026):** Takımın elinde henüz kart yok. Kod bilgisayarda, dahili/USB kamerayla ve
> işlem 4 çekirdek + 4 GB belleğe sınırlanarak denendi. Model hızlandırıcı için derlendi ve x86 bilgisayarda TI'ın
> taklit (emülasyon) ortamında ölçüldü; **gerçek kartta ve hızlandırıcıda denenmedi**.

Hedef düzenek:

- T3 Gemstone O1 (TI AM67A)
- Kamera: IMX219, MIPI CSI (CSI0)
- Kart üstü IMU (ICM-20948): eğim bilgisi (planlanan; kodu henüz yok)
- Kart üstü barometre (BMP390): bağıl yükseklik bilgisi (planlanan; kodu henüz yok)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (requirements.txt, apt.txt, varsa model dosyalarının indirilmesi ve kurulum.sh)
pip install -r requirements.txt

# Uygulamayı çalıştırma
# Kart (ekransız, sonucu videoya yazar; kartta henüz denenmedi)
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/canli.py --kaynak 0 --ekransiz --sure 85 --kaydet cikti.mp4'
# Bilgisayar (pencereli; 4 çekirdek ve 4 GB bellekle sınırlı)
pip install numpy==2.5.4 opencv-python==5.1.0.95 onnxruntime==1.32.0
python src/canli.py --kaynak 0 --kisitla --sure 85 --kaydet gosterim.mp4
# Bilgisayar, hazır fotoğraflar sırayla
python src/fotograf.py --klasor test-seti/goruntuler --kisitla --kaydet gosterim.mp4

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim 5stone
```

## Model

- **Mimari:** MobileNetV2 gövdeli U-Net (ImageNet ön eğitimli gövde), ~1,9 M parametre, giriş 1×3×384×640 (float32). Hızlandırıcı uyumu için yalnızca Conv, BatchNorm, ReLU, 2× bilinear büyütme ve birleştirme katmanları; ReLU6'lar ReLU ile değiştirildi.
- **Model biçimi:** ONNX (opset 17); çıkış sınıf maskesi (argmax). Normalizasyon modelin dışında yapılır.
- **Model dosyaları:** `model/model.onnx` (ONNX), `model/artifacts/` (16 bit TIDL derlemesi, varsayılan), `model/artifacts-8bit/` (8 bit yedek; `TIDL_DERLEME=artifacts-8bit` ile seçilir).
- **Görev türü:** Anlamsal bölütleme (7 sınıf: arka_plan, bina, yol, agac, alcak_bitki, arac, insan). Yalnızca `alcak_bitki` güvenli sayılır.
- **Başarım metriği ve gerekçesi:** Ana metrik mIoU (sınıfların ortalama kesişim/birleşim oranı). Ek metrik: **yanlış güvenli oranı**, yani modelin "güvenli" dediği piksellerin ne kadarının aslında tehlikeli olduğu; iniş kararında en pahalı hata budur. Ayrıca FPS ve gecikme.
- **Eğitim verisi:** UAVid (UAV görüntülerinde anlamsal bölütleme, 4K, eğik bakış, 8 sınıf), HuggingFace `dronefreak/UAVid-2020` kopyası, lisans CC BY-NC-SA 4.0. 8 UAVid sınıfı 7 sınıfa indirildi (hareketli ve duran araç → arac). Görüntüler 1280×720'ye küçültüldü. Eğitim: `train` bölümü (200 görüntü); doğrulama: `val` bölümünün 4 uçuşu (40 görüntü).
- **Test verisi:** UAVid `val` bölümünün eğitimde hiç kullanılmayan 3 uçuşu (seq20, seq36, seq37; 30 görüntü). Ayrım uçuş bazındadır, aynı uçuşun kareleri iki tarafa dağılmaz. Biçim: `siniflar.txt`, `goruntuler/`, `maskeler/` (tek kanallı 8 bit PNG, piksel = sınıf no, 255 yok sayılır).
- **Eğitim süreci:** Windows 11, Python 3.12, PyTorch 2.14.1 (CUDA 12.6), RTX 4060 Laptop GPU. 60 epok, yığın 8, AdamW + OneCycle (en yüksek öğrenme oranı 1e-3), çapraz entropi (az görülen sınıflara ağırlık) + Dice kaybı, karışık duyarlık. Veri artırma: rastgele kırpma/yakınlaştırma, yatay çevirme, parlaklık/kontrast, bulanıklık. Süre ~14 dk. Betikler `training/` altında.
- **Hızlandırıcıya derleme:** edgeai-tidl-tools 11_00_06_00 (AM67A, SDK 11.0), x86 Ubuntu 22.04 (WSL2), Python 3.10; `c7x_firmware_version=11_00_00_00`, 16 bit, `accuracy_level=1`, eğitim bölümünden 20 kalibrasyon görüntüsü, 20 tur. Betikler: `training/derle_kur.sh`, `training/5_derle.py`. 8 bitte ArgMax hızlandırıcıya verilince derleyici sonsuz döngüye girdiği için 8 bit sürümde ArgMax CPU'da bırakıldı.
- **Hızlandırıcıda / CPU'da çalışan kısım (derleyicinin dağılımı; kartta doğrulanmadı):** 16 bit: 122 işlemin 122'si C7x hızlandırıcısına atandı (tek parça), CPU'da model katmanı yok. 8 bit: 121'i C7x, yalnızca ArgMax CPU. Her iki sürümde de ön işleme (boyutlandırma, normalizasyon) ve iniş noktası seçimi CPU'dadır.
- **Hazır model kullanıldıysa:** Gövde için torchvision MobileNetV2 ImageNet ağırlıkları (BSD-3-Clause); modelin geri kalanı sıfırdan eğitildi.

## Sonuçlar

**Kart sonucu yok:** `olcum/calistir.py` gerçek kartta çalıştırılmadı. Aynı betik x86 Ubuntu 22.04'te, TIDL taklidiyle ve
internetsiz çalıştırıldığında `basarili` sonucunu verdi (mIoU 0,6188; çalışma süresi 39 sn).

Aşağıdaki değerler **bilgisayarda** `src/degerlendir.py --kisitla` ile ölçüldü (Intel i7-14700HX, 4 çekirdek, 4 GB
bellek sınırı, ekran kartı yok). Doğruluk modele aittir; FPS ve gecikme kartın hızını göstermez.

| | Değer |
|---|---|
| mIoU (30 test görüntüsü) | 0,618 |
| Yanlış güvenli oranı | %17,0 |
| İniş noktası gerçekten güvenli olan | 20 / 22 görüntü (8 görüntüde nokta önerilmedi) |
| FPS (bilgisayar) | 19,0 |
| Gecikme ortalama / p95 (ms, bilgisayar) | 52,6 / 69,3 |

Derlenmiş modelin doğruluğu, aynı 30 görüntüyle x86 bilgisayarda TIDL taklidinde ölçüldü. Bu ölçümün hızı kartı temsil
etmediği için yazılmadı:

| Sürüm | mIoU | Yanlış güvenli oranı | Gerçekten güvenli iniş noktası |
|---|---|---|---|
| ONNX, CPU (float) | 0,618 | %17,0 | 20 / 22 |
| TIDL 16 bit | 0,619 | %16,9 | 20 / 22 |
| TIDL 8 bit (ArgMax CPU'da) | 0,595 | %19,4 | 21 / 23 |

Bilinen sınırlar: model yalnızca havadan, eğik bakışlı şehir görüntüleriyle eğitildi; oda içi ya da yerden
çekilen görüntülerde sonucu anlamlı değildir. Ağaç ile alçak bitki karışabilir; insan sınıfı zayıftır (IoU 0,20).
Su için ayrı sınıf yoktur; nehir ve sazlık kimi zaman alçak bitki sanılır. Tel çit, direk gibi ince engeller görülmez.

## Demo videosu

https://youtu.be/vKP6wEOU_pk (36 saniye)

**Bu video bilgisayarda çekilmiştir, kartta değil.** Uygulama CPU'da, 4 çekirdek ve 4 GB bellekle sınırlı çalışır; görünen hız
kartın hızı değildir. Takımın elinde kart yoktur ve uzaktan kart erişimi 20 Aralık 2026 19.16 itibarıyla açılmamıştır; bu nedenle
modelin kartta çalıştığını gösteren bir çekim yapılamadı.

Girdi canlı kamera değil, kayıtlı bir videodur: "Sheboygan Falls, Wisconsin; aerial drone video", WLUK-TV FOX 11,
[CC BY 3.0](https://commons.wikimedia.org/wiki/File:Sheboygan_Falls,_Wisconsin;_aerial_drone_video.webm). Bölümler seçilip birleştirildi;
modelin yanıldığı sahneler (nehir, şelale, kıyı, bazı çatılar) çıkarıldı. Video modelin genel başarısını göstermez.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

- **Claude Code (Anthropic):** geliştirme ortamının kurulumu, veri setinin kontrolü ve hazırlama betiğinin UAVid'in HuggingFace kopyasına uyarlanması, eğitimin çalıştırılması ve sonuçların okunması, takım klasörünün ve bu README'nin hazırlanması, kameralı uygulamanın (`src/`) ve değerlendirme betiğinin yazılması ve denenmesi.
- **Gemini (Google):** takım tarafından yardımcı araç olarak kullanıldı.

## Takım ve lisans

- **Takım:** 5STONE
- **Takım Kaptanı:** yunopo42
- **Üyeler:** yunopo42, umut-talha-berberoglu, mehmetalialkan, OnurBayram01, omrfaruuukkk
- **T3 Gemstone Forum hesapları (aynı sırayla):** [yunopo42](https://community.t3gemstone.org/u/yunopo42), [UmutTalha](https://community.t3gemstone.org/u/UmutTalha), [Mehmet_Ali_ALKAN](https://community.t3gemstone.org/u/Mehmet_Ali_ALKAN), [John_Wick](https://community.t3gemstone.org/u/John_Wick), [omrfaruuukk](https://community.t3gemstone.org/u/omrfaruuukk)
- **Danışman:** yok (üniversite takımı)
- **Model ve test verisi lisansı:** `model/` içindeki model dosyaları ve `test-seti/` içindeki görüntü ve maskeler MIT kapsamında **değildir**: UAVid'den türetildikleri için CC BY-NC-SA 4.0 ile, yalnızca ticari olmayan kullanım içindir. Ayrıntı: `model/LISANS.md`, `test-seti/lisans.md`.
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - UAVid veri seti, Lyu ve ark., "UAVid: A Semantic Segmentation Dataset for UAV Imagery", ISPRS Journal of Photogrammetry and Remote Sensing, 2020. Lisans: CC BY-NC-SA 4.0.
  - torchvision MobileNetV2 ImageNet ağırlıkları, BSD-3-Clause.
  - PyTorch (BSD-3-Clause), ONNX ve ONNX Runtime (MIT/Apache-2.0), OpenCV (Apache-2.0), NumPy (BSD-3-Clause).
