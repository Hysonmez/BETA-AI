# Geliştirme süreci: nereden nereye

Proje 18 Aralık 2026 akşamı boş bir klasörle başladı. Bu belge süreci sırasıyla anlatır: ne denendi, ne çalışmadı, nasıl çözüldü. Kısa karar listesi [kararlar.md](kararlar.md), sürüm kaydı [DEGISIKLIKLER.md](DEGISIKLIKLER.md) içindedir.

```mermaid
flowchart LR
  A["Hazır TI modeli<br/>O1'de doğrulandı"] --> V1["V1<br/>9 sınıf"] --> V2["V2<br/>12 sınıf, USB türleri"] --> V3["V3<br/>Uno eğitimde"] --> V4["V4<br/>14 sınıf, 16 bit çıkış"]
```

| | V2 | V3 | V4 (son) |
|---|---|---|---|
| Sınıf | 12 | 12 | 14 |
| Eğitim görüntüsü | 1.127 | 1.317 | 1.653 |
| mAP@0.5, ortak 12 sınıf, FP32 | 0,889 | 0,963 | 0,991 |
| Kaçan parça (801 parçada) | 143 | 58 | 11 |
| Yanlış kutu | 53 | 37 | 16 |
| Bütün sayıları doğru kare (45 karede) | 17 | 23 | 36 |

Üç sürüm de aynı 45 görüntü ve aynı etiketlerle puanlandı. V1 dokuz sınıflı olduğu için bu tabloya girmez.

## Çalışma düzeni

Her adım aynı sırayla ilerledi: küçük değişiklik, yazılım testi, kartta deneme, ölçüm, kayıt. Hız ve doğruluk kararları ölçümle alındı; ölçülmeyen şeyler "ölçülmedi" diye yazıldı. Başarısız denemeler de bu belgede yer alır.

| Aşama | Nerede yapıldı | Çıktısı |
|---|---|---|
| 1. Görüntü toplama | O1'in kamerası ve Windows Kamera | webcam kareleri |
| 2. Etiketleme ve ayırma | bilgisayar | eğitim, doğrulama ve test kümeleri |
| 3. Eğitim | Ryzen 7 7800X3D (V1-V3), RTX 5070 Ti (V4) | PyTorch ağırlığı |
| 4. Dışa aktarma | bilgisayar, Docker | ONNX model ve prototxt |
| 5. INT8 derleme | bilgisayar, Docker, TI araçları | C7x/MMA için ağ dosyaları |
| 6. Karta aktarma | Ethernet, SSH | SHA256 ile doğrulanan klasör |
| 7. Çalıştırma, ölçme | O1 | resmî sonuç, süreler, canlı kayıt |

O1 üzerinde sırasıyla yapılanlar: imajın eMMC'ye yazılması, SSH erişimi, Edge AI paketi, hızlandırıcı overlay'i, USB kamera sürücüsü, referans modelle hızlandırıcı denemesi, kamera testi, kendi modelimizin ölçümü, canlı deneme ve kararlılık testi. İlk yazılım adımlarının hepsi `scripts/kart_kur.sh` ile tek komuta indirildi.

## 1. Önce zincir, sonra model

İlk iş model eğitmek değil, zincirin uçtan uca çalıştığını göstermekti. Eğitim, dışa aktarma ve derleme az sayıda sentetik kareyle denendi. TI'nin hazır YOLOX-nano modeli O1'de çalıştırıldı: 283 düğümün hepsi hızlandırıcıda, yaklaşık 9,5 ms. Aynı model işlemcide yaklaşık 337 ms sürdü. Böylece kendi modelimizden önce kartın, sürücünün ve araç sürümlerinin uyumlu olduğunu biliyorduk.

Bu aşamada çıkan hatalar:

| Belirti | Neden | Çözüm |
|---|---|---|
| Her derleme reddediliyordu | ONNX Runtime 1.15 derleme sağlayıcısını farklı adla bildiriyor | Denetim, üretilen ağ dosyalarına bakacak şekilde değiştirildi |
| Katman raporu 117 düğümü işlemcide gösteriyordu | Rapor düğüm adı ile sıra numarasını karıştırıyordu | Betik düzeltildi: 271 düğümün 271'i hızlandırıcıda |
| İki epoch'luk deneme eğitimi başlamadan düşüyordu | Öğrenme oranı planında boş aralık | Kısa eğitimde bu adım atlanıyor |

## 2. Kamera

Minimal imajda USB kamera sürücüsü yoktu; kurulum betiği artık çalışan çekirdekle aynı sürümü kuruyor. Kamera testi iki kez başarısız oldu ve üçüncüde geçti:

| Deneme | 60 saniyede kare (sınır 1.710) | Bulunan neden |
|---|---|---|
| 1 | 921 | Az ışıkta kamera kare hızını kendisi düşürüyordu |
| 2 | 1.601 | JPEG çözme ve renk dönüşümü tek iş parçacığındaydı |
| 3 | 1.799 | - |

## 3. V1: dokuz sınıf

Gerçek webcam kareleri, bunların döndürülmüş kopyaları ve kart kesitlerinden üretilen sentetik karelerle 24 epoch eğitildi. Doğrulama karelerinde iyiydi ama canlıda üç sorun görüldü: kabloları takılı O1'de fişler Ethernet ve HDMI sanılıyordu, bütün USB yuvaları tek sınıftı ve ön işleme modelden uzun sürüyordu (65 ms).

## 4. V2: USB türleri ve gerçek çalışma koşulu

USB dört sınıfa ayrıldı (A, B, C, micro). Kabloları takılı çalışan O1 kareleri eklendi, kablolar etiketsiz bırakıldı. Boş zemin kareleri eklendi. Ön işleme 22 ms'ye indi. Arduino Uno bilerek yalnız testte tutulmuştu; USB-B yuvasının kesitlerini başka karelere yapıştırmak yetmedi, Uno'nun 5 duruşunun yalnız 2'sinde bulundu.

Sonuç: hiç görülmemiş bir kartta başarım düşüktü. Bu, veri setinin küçüklüğünden gelen gerçek bir sınırdır ve README'de yazılıdır.

## 5. V3: Uno eğitimde, kart kendiliğinden tanınıyor

Uno eğitime alındı, testte ondan ayrı duruşlar kullanıldı. Sayfadaki kart seçimi kaldırıldı: kart artık parça sayılarından tanınıyor. Bir yuvanın hem USB hem HDMI kutusu alabilmesi "tek parça, tek etiket" kuralıyla önlendi. O1'de resmî puan 0,964 oldu.

Canlı kullanımda kalan sorunlar: kart döndürüldüğünde kutular parçadan kayıyordu, bazı butonlar ve anahtarlar entegre sanılıyordu.

## 6. Kutular neden kayıyordu

İki ayrı neden bulundu.

1. **Sıkıştırma:** 8 bitlik çıkışta kutu genişlikleri yalnız 22 farklı değer alabiliyordu. İlk katman ve çıkış katmanları 16 bite alındı. Aynı ağırlıkla örtüşme 0,746'dan 0,783'e çıktı; FP32 değeri 0,793'tür.
2. **Etiketler:** referans kutular yer yer gevşekti, yüksek parçalar da kamera açısı yüzünden birkaç piksel kayıyordu. Kutular sıkılaştırıldı ve parça yüksekliği için düzeltme eklendi.

Test etiketleri değiştiği için eski sürümler yeni etiketlerle yeniden puanlandı. Görüntüler değişmedi. V4'ün eğitim etiketleri de aynı yöntemle düzeltildiğinden örtüşmedeki artışın bir kısmı etiketlerden gelir.

## 7. V4: 14 sınıf ve ekran kartı

Zybo'nun soğutucusu entegreyi örttüğü, jumper takılı header'lar da normal header'dan farklı göründüğü için iki sınıf eklendi. Farklı açılarda 21 yeni Zybo ve NUCLEO duruşu çekildi. İşlemcide uzun sürecek eğitim RTX 5070 Ti'ye taşındı.

Ekran kartına geçişte üç hata yaşandı:

| Belirti | Neden | Çözüm |
|---|---|---|
| Eğitim başlarken düştü | Yeni PyTorch ağırlık dosyasını varsayılan olarak kısıtlı açıyor | Kendi ağırlık dosyamız için eski yükleme yolu açıldı |
| Kaldığı yerden devam eden eğitim öğrenmiyordu | Isınma aşaması yeniden başlıyor, öğrenme oranı neredeyse sıfıra iniyordu | Eğitim baştan başlatıldı |
| Epoch sonundaki doğrulama düştü | O ortamda NMS'in ekran kartı sürümü yoktu | Ağırlıklar kaydedilmişti; adaylar uygulamanın kendi değerlendirme koduyla karşılaştırıldı |

Son model olarak epoch 19, test setine bakılmadan seçildi. O1'de resmî ölçüm: 14 sınıfta mAP@0.5 0,968, yanlış sınıf verilen parça sayısı V3'teki 8'den 0'a indi.

## 8. Canlı sayfa

İlk sayfa her tespiti beklediği için görüntü takılıyordu. Görüntü ve tespit ayrıldı, çizim iki iş parçacığına bölündü, gönderilen alan modelin gördüğü 720×720'ye indirildi. Sonuç yaklaşık 30 kare/sn. Ayrıntı: [performans.md](performans.md).

## 9. Bugünkü sınırlar

- Eğitim ve test aynı dört fiziksel kartla yapıldı. Başka bir karttaki başarım ölçülmedi.
- Jumper en zayıf sınıftır: 67 jumper'ın 52'si bulundu.
- Canlıda bazen tek parça hatası görülüyor: 26 durgun anın 3'ünde bir parça fazla ya da eksikti.
- Enerji tüketimi ölçülmedi.
