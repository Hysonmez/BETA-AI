# Türk İşaret Dili kelime tanıma (T3 Gemstone O1)

Bu uygulama, kameradan gelen görüntüde 19 Türk İşaret Dili kelimesini ve "işaret yok" durumunu gerçek zamanlı olarak tanır. Tüm işlem zinciri, kart üzerinde (C7x hızlandırıcıları, VPAC ve A53) çalışan üç modelle uçta gerçekleştirilir.

- 19 kelime ve "işaret yok"; zaman modelini kendimiz eğittik.
- Doğruluk: kayıtları eğitimde hiç olmayan üç kişide 0,829, test setinin tamamında (380 video) 0,842.
- Hız: değerlendirmede 26 FPS, canlı kamerada 14–15 FPS; iskelet modeli iki karede bir çalışır, iskelet ve el modelleri iki C7x'te eşzamanlıdır.
- Modellerin C7x'te çalışması yalnız CPU'ya göre yaklaşık 72 kat hızlıdır (iskelet her karede çalışırken ölçüldü).
- Kurulumdan sonra internet bağlantısı gerekmez.

## Problem ve kullanım senaryosu

Uygulama, işitme engelli bireylerle günlük iletişimde sık kullanılan kelimeleri (selam, teşekkür, yardım, doktor, telefon gibi) işaret dilini bilmeyen kişiye anında yazı olarak aktaran bir yardımcıdır. İşlemin uçta (kart üzerinde) yapılmasının gerekçeleri şunlardır:

- **Gizlilik:** Görüntüde kişinin yüzü ve bedeni yer alır. Görüntü kart üzerinde işlenir ve buluta gönderilmez; yalnızca istenirse yerel ağdaki sonuç sayfasında izlenir.
- **Gecikme:** İşaret dili konuşma hızında gerçekleşir. Buluta gidip gelme gecikmesi ve bağlantı kopmaları iletişimi aksatır.
- **Bağlantısız ortamlar:** Hastane girişi, kamu kurumu bankosu ve toplu ulaşım gibi alanlarda internet bağlantısı olmadan çalışır.

## Donanım düzeneği

- T3 Gemstone O1 (TI AM67A: 4× Cortex-A53, 2× C7x/MMA, VPAC)
- MIPI CSI-2 ile karta bağlı Sony IMX500 sensörlü kamera modülü (Raspberry Pi AI cam; üzerindeki AI hızlandırıcısı kullanılmamaktadır)
- Görüntü kartın ISP biriminde (VPAC VISS) işlenir ve MSC ile model boyutuna ölçeklenir. Otomatik pozlama kart üzerinde yazılımla yapılır (`src/kamera.py`).
- Sonuçlar, kartın yayınladığı yerel bir web sayfasında görüntünün üzerine çizilir ve aynı ağdaki bir bilgisayardan izlenebilir.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: tek ek Python paketi PyAV (video çözme); derlenmiş modeller model/ altında hazırdır
sudo pip3 install -r requirements.txt

# Uygulamayı çalıştırma: canlı kamera (görüntü ve sonuçlar http://<kartın-adresi>:8000 adresinde; BIND verilmezse
# sayfa yalnız kartın kendisinden açılır)
sudo BIND=<kartın-adresi> python3 src/canli_tani.py

# Tek bir video ya da video klasörü
sudo python3 src/kart_tani.py <video ya da klasör>

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim itu-beegem
```

### Canlı kamera kurulumu

Yalnız canlı kamera için gerekir; test seti değerlendirmesi kamera istemez. IMX500 sürücüsü ve CSI0 overlay'i
standart kart paketlerinde yoktur, ayrı repodadır: <https://github.com/huseyinteeke/gemstone-o1-imx500>
(hazır `imx500.ko` yalnız `6.12.24-ti` çekirdeği içindir).

```bash
# kartta
git clone https://github.com/huseyinteeke/gemstone-o1-imx500 && cd gemstone-o1-imx500
sudo apt-get install device-tree-compiler
sudo bash kur.sh
# /boot/uEnv.txt dosyasındaki overlays= satırına k3-am67a-t3-gem-o1-csi0-imx500.dtbo ekleyin
sudo reboot
# doğrulama
sudo dmesg | grep -iE 'imx500|rp2040'
```

Hazır modüller `6.12.24-ti` içindir. Yalnız başka bir çekirdek sürümünde köprü modülünü x86_64 bir bilgisayarda
`bash kernel/derle.sh` ile derlemek gerekir.

Kameranın üzerindeki yapay zekâ hızlandırıcısı kullanılmadığı için IMX500 firmware dosyaları gerekmez (sürücü
bunları yalnız sensöre model yüklenirken ister).

## Model

- **Mimari:** Üç aşamalı model zinciri kullanılır:
  1. **İskelet:** TI YOLOX-s-pose-ti-lite. Giriş boyutu 640×640'tır (görüntünün uzun kenarı 512'ye ölçeklenip gri tuvale yerleştirilir). Giriş katmanına NV12 → BGR dönüşümü eklendi.
  2. **El noktaları:** MediaPipe Hands (hand_landmark_full). Giriş boyutu 224×224'tür. El kırpması (iskeletin dirsek-bilek yönünden kurulan, 90°'lik adımlarla döndürülmüş kutu) ve NV12 → RGB dönüşümü modelin içine eklendi.
  3. **Zaman modeli:** Kendi eğittiğimiz 1B evrişimli ağ (gizli boyut 256, dört genişlemeli evrişim katmanı, genişleme 1-2-4-4); 3 tohumun topluluğu kullanılır. Giriş olarak son 2,1 saniyenin (15 FPS, 32 kare) iskelet ve iki elin normalize edilmiş noktalarını alır; çıkış olarak 20 sınıf üretir.
- **Model biçimi:** ONNX. TI TIDL ile derlenmiş dosyalar `model/artifacts/` dizinindedir.
- **Model dosyaları:** `model/onnx/` ve `model/artifacts/` (repoda yer alır).
- **Görev türü:** Video sınıflandırma (kelime düzeyinde işaret tanıma); 19 kelime + `isaret_yok`.
- **Başarım metriği ve gerekçesi:** Temel metrik video başına doğruluktur (top-1); uygulamanın amacı gösterilen işareti doğru kelimeye çevirmek olduğundan başarımı doğrudan ölçer. Sınıflar dengeli olmadığı için (`isaret_yok` diğer sınıflardan daha kalabalıktır) `ek_metrikler` altında makro F1 ve sınıf başına doğruluk da raporlanır. Ayrıca "işaret yok" sınıfı, işaret yapılmıyorken kelime üretilmesi (yanlış alarm) durumunu görünür kılar.
- **Eğitim verisi:** Ankara Üniversitesi tarafından oluşturulan AUTSL (43 işaretçi, Türk İşaret Dili) veri setinden 19 kelimeye ait 3021 klip kullanıldı. "İşaret yok" sınıfı için 40 başka işaretten 640 klip ve 207 başka işaretten 2070 klip alındı. Klipler; tam kadraj, kartın yakın kamerasını taklit eden kesilmiş kadraj ve bulanık / gürültülü kopyalarla çoğaltıldı. Buna ek olarak takımın bir üyesinin kendi kamerasıyla çektiği 69 klip (57 kelime, 12 "işaret yok") 5 kez tekrarlanarak eğitime eklendi. AUTSL yalnızca akademik ve araştırma amaçlıdır; videoları, kareleri ve çıkarılmış özellikleri bu repoda bulunmaz (`training/autsl_indir.py`).
- **Test verisi:** `test-seti/goruntuler/<kelime>/` altında dört takım üyesinin kendi kayıtları: 380 sessiz video
  (kelime başına 9–18, `isaret_yok` 71). Eğitimde kullanılan hiçbir klip test setinde yoktur. 334 video, kayıtları
  eğitimde hiç kullanılmayan üç kişiye; 46 video ise eğitimde başka klipleri kullanılan üyeye (kisi1) aittir.
  Kayıtlardaki dört kişinin de yazılı açık rızası vardır ve hepsi 18 yaşından büyüktür. Ayrıntılar: `test-seti/README.md`.
- **Eğitim süreci:** Zaman modeli PyTorch ile Colab GPU üzerinde 200 dönem ve 3 tohumla eğitildi. Veri çoğaltma olarak hız değişimi, ayna, afin dönüşüm, el düşürme, zaman maskesi ve mixup uygulandı. Model ve eğitim ayarları AUTSL doğrulama bölümünde seçildi; AUTSL test bölümü eğitime girmedi. `--yok-kayma` 1 değeri seçilirken kisi1'in eğitime girmeyen 46 klibine de bakıldı; bu klipler şimdi test setindedir. İskelet ve el modelleri yeniden eğitilmedi. Bu modellerle özellik çıkarılır (`ozellik_cikar.py`), zaman modeli eğitilir (`egit_son.py`; `egit.py`'deki işlevleri kullanır) ve ONNX biçimine aktarılır (`disari_aktar.py`). Ayrıntılar `training/README.md` dosyasındadır.
- **Hızlandırıcıya derleme:** Derleme işlemi TI edgeai-tidl-tools 11_00_06_00 (`training/derle.py`) ile yapıldı; kalibrasyon için gerçek kareler kullanıldı (`training/kalibrasyon_hazirla.py`). İskelet modeli 8 bit (TI'ın karışık hassasiyet ayarlarıyla), el modeli karışık hassasiyetle (kırpma ve çıkış katmanları 16 bit, gövde 8 bit), zaman modeli ise 16 bit olarak derlendi. Derlenmiş modeller kartta doğrudan yüklenir; kurulum aşamasında yeniden derleme yapılmaz.
- **Hızlandırıcıda / CPU'da çalışan kısım:**

  | Adım | Nerede |
  |---|---|
  | Video çözme (değerlendirmede) / ISP (canlıda) | A53 (PyAV) / VPAC VISS |
  | Ölçekleme (yalnız canlıda) | VPAC MSC; test videoları zaten 512 piksel olduğu için değerlendirmede ölçekleme yapılmaz, kare A53'te tuvale kopyalanır |
  | İskelet modeli (renk dönüşümü dahil, tüm düğümler) | C7x_2 |
  | El kırpması + el modeli (renk dönüşümü dahil, tüm düğümler) | C7x_1 |
  | Zaman modeli (43 düğümün 42'si; son katman A53'te) | C7x_1 |
  | Kişi seçimi, nokta normalizasyonu, kırpma ağırlık matrisleri, karar | A53 (numpy) |

  İskelet modeli iki karede bir çalışır (`--iskelet-her 2`, varsayılan); aradaki karede iskelet bir öncekinin
  aynısıdır, eller her karede işlenir ve zaman modeli yine 15 FPS görür. İskelet ve el modelleri iki C7x çekirdeğinde eşzamanlı çalışır: kare t'nin iskeleti hesaplanırken kare t−1'in
  elleri işlenir. El kırpması önceki karenin el noktalarından kurulur (takip), el kaybolunca iskeletten
  (`--el-bulucu iskelet_takip`).
- **Avuç bulucu (canlıda açık):** canlı kamerada MediaPipe avuç bulucu (16 bit, C7x_2) da çalışır
  (`--el-bulucu iskelet_takip_avuc`, `canli_tani.py` varsayılanı): takip kaybolunca eli görüntüden yeniden bulur ve
  canlı kullanımda işimize yarıyor. Kayıtlı test setinde doğruluğu artırmadığı (iskelet her karede çalışırken 0,847'ye karşı 0,850) ve kareyi
  yavaşlattığı (17,0 FPS, p95 115 ms) için değerlendirmede (`degerlendir.sh`) kapalıdır.
- **Hazır model kullanıldıysa:** TI YOLOX-s-pose-ti-lite (TI edgeai-modelzoo; BSD-3-Clause / Apache 2.0) ve MediaPipe Hands ve palm detection (Google; Apache 2.0). Lisanslar ve yapılan değişiklikler "Takım ve lisans" bölümünde.

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde, kartta yapılan ölçüm sonuçları:

| | Değer |
|---|---|
| Doğruluk (top-1), 380 video | 0,842 (makro F1 0,884) |
| Kelime videoları | 278/309 |
| "İşaret yok" videoları | 42/71 |
| Kayıtları eğitimde hiç olmayan üç kişi (kisi2–4) | 277/334 = 0,829 (kelime 243/271, işaret yok 34/63) |
| FPS | 25,7 |
| Gecikme ortalama / p95 (ms) | 38 / 58 |

| Kişi | Doğruluk | Kelime | İşaret yok |
|---|---|---|---|
| kisi1 (eğitimde başka klipleri var) | 43/46 | 35/38 | 8/8 |
| kisi2 | 92/105 | 74/85 | 18/20 |
| kisi3 | 78/93 | 70/73 | 8/20 |
| kisi4 | 107/136 | 99/113 | 8/23 |

**AUTSL test bölümü.** Eğitimde kullanılmayan 200 video (19 kelime ve "işaret yok", sınıf başına 10); model sürümleri
ve `--yok-kayma` değerleri bu videolarda da karşılaştırıldı. Aynı zaman modeli ve aynı değerlendirme ayarıyla, kartta
`kart_tani.py` ile: doğruluk **0,965** (193/200). AUTSL lisansı yeniden dağıtıma
izin vermediği için videolar repoda değildir; liste `training/test_klipleri.csv`, indirme
`training/test_klipleri_indir.py`. Bu set eğitim verisiyle aynı koşullarda çekildiği için kendi kayıtlarımızdaki
sonuçtan yüksektir.

**Bilinen zayıflık:** Kelime olmayan hareketlerde (özellikle el yüze doğru giderken) model bazı kişilerde yanlışlıkla kelime üretebilmektedir ("işaret yok" 42/71; kisi3 8/20, kisi4 8/23). En zayıf kelimeler `tamam` (0,59) ve `yardim` (0,67).

İskelet her karede çalıştırılırsa (`--iskelet-her 1`) aynı 380 videoda doğruluk 0,850, hız 19,1 FPS, gecikme 52 / 60 ms
ölçülmüştür; teslimde hız için iki karede bir seçilmiştir.

Canlı kamerada işlenen kare hızı yaklaşık 14–15 FPS'tir (hedef 15 FPS).

Hızlandırıcılı ve yalnız CPU karşılaştırması (iskelet her karede; kartta, aynı 20 video, `kart_tani.py` ve `kart_tani.py --cpu`): iskelet,
el ve zaman modelleri A53 üzerinde float çalışırken (el kırpması yine C7x_1'de) modeller kare başına 3,7 s sürer
(0,3 FPS); C7x ile 52 ms'ye (19 FPS) düşer, yaklaşık 72 kat hızlanma. Doğruluk ikisinde de 18/20'dir.

## Demo videosu

https://youtu.be/ADcSDvUH6bo

Videonun sonuç ekranındaki sayılar iskelet modeli her karede çalışırken ölçülmüştür; güncel ölçümler yukarıdaki
"Sonuçlar" bölümündedir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

- Claude Code (Anthropic): kart tarafı kodu (kamera hattı, hızlandırıcı entegrasyonu, profil ve hız iyileştirmeleri), hata ayıklama ve belge yazımı.
- Gemini (Google): README dosyalarının anlatımının düzenlenmesi.

## Takım ve lisans

- **Takım:** itu-beegem
- **Takım Kaptanı:** huseyinteeke
- **Üyeler:** itu-itis24-disbudak24 , mertalmaa , tokdemir24
- **Danışman:** var - alpaslantavukcu
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - TI YOLOX-s-pose-ti-lite (`poz.onnx`): TI edgeai-modelzoo, `yolox_s_pose_ti_lite_640_20220301`; BSD-3-Clause
    (TI kodu) / Apache 2.0 (YOLOX). Model zoo modelleri "deneme ve geliştirme için" sunar; ağırlık dosyası için ayrı
    bir lisans ifadesi bulunamadı. Değişiklik: girişe NV12 → BGR dönüşümü eklendi, 8 bit derlendi.
  - MediaPipe Hands ve palm detection (`el.onnx`, `avuc_d.onnx`): Google, Apache 2.0
    ([lisans metni](model/LICENSES/Apache-2.0.txt)). Değişiklik: TFLite'tan ONNX'e çevrildi; girişe kırpma ya da
    küçültme ve renk dönüşümü eklendi; bazı katmanlar TIDL'e uygun yazıldı. Ağırlıklar yeniden eğitilmedi.
  - AUTSL veri seti: Ankara Üniversitesi CVML (ChaLearn sayfası: <https://chalearnlap.cvc.uab.cat/dataset/40/description/>), yalnız akademik ve araştırma
    amaçlı. 19 kelime ve ilk "işaret yok" klipleri ChaLearn'ün resmî arşivinden, ek 2070 klip Hugging Face'teki
    `aipieces/AUTSL` kopyasından indirildi. Atıf: Sincan, O. M., Keles, H. Y. "AUTSL: A Large Scale Multi-modal
    Turkish Sign Language Dataset and Baseline Methods". IEEE Access, vol. 8, pp. 181340-181355, 2020.
  - IMX500 kamera sürücüsü ve SPI/GPIO köprü modülü (ayrı repoda, yalnız canlı kamera):
    [raspberrypi/linux](https://github.com/raspberrypi/linux) kaynaklı, GPL-2.0
  - PyAV (BSD-3-Clause), NumPy (BSD-3-Clause), ONNX Runtime + TIDL (MIT / TI), OpenCV (Apache 2.0)
