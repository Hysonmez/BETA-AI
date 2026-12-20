# EM yan-kanal ile cihaz durumu sınıflandırma

T3 Gemstone O1'e bağlı RTL-SDR ile 300–450 MHz arasındaki elektromanyetik yayını ölçer; bir telefonun işlemcisinin üzerine konan yakın alan probundan telefonun durumunu (ortam / telefon açık / arka kamera çalışıyor) kart üzerinde sınıflandırır.

**Özet.** Bu proje, telefona hiçbir yazılım yüklemeden kamera uygulamasının açık olup olmadığının elektromanyetik yan kanaldan anlaşılıp anlaşılamayacağını, düşük maliyetli bir alıcı (RTL-SDR Blog V3) ve bir uç yapay zekâ kartıyla sınayan bir ön çalışmadır. Aynı gün ve aynı düzenekle üç oturumda toplam 45 kayıt alındı. Değerlendirme oturum düzeyinde yapıldı: bir oturumun kayıtları hem eğitimde hem testte yer almaz. İki oturumla (A+B) eğitilen model üçüncü oturumda (C) makro F1 0,82 ve doğruluk 12/15 aldı. Doğruluk için %95 Clopper–Pearson aralığı 0,52–0,96'dır. "Hep telefon" tabanı makro F1 0,25 verir, etiket karıştırmalı permütasyon testinde p = 0,0015'tir. Tek oturumla (A) eğitilen model ise aynı testte 0,43'te kaldı ve kamera kayıtlarının hiçbirini bulamadı. Kamera ayrımı, 424,778 MHz kutusundaki tek bir yükselmeye dayanır. Bu yükselme dokuz kamera kaydının dokuzunda da görüldü, ama ortalama yüksekliği oturumdan oturuma 20,6'dan 8,8 ve 7,2 dB'e indi. Kutu genişliği yaklaşık 175 kHz olduğundan, yükselmenin kameradan mı yoksa kamera uygulaması açıkken birlikte çalışan ekran ve görüntü işleme hattından mı geldiği ayırt edilemez. Bu yüzden bulgu "kamera uygulaması açıkken ortaya çıkan yayınım" olarak okunmalıdır. Sonuçlar tek telefon, tek gün ve kasası açık bir cihaz için geçerli bir ön göstergedir.

## Problem ve kullanım senaryosu

Bir cihazın çalışma durumu, yaydığı zayıf elektromanyetik izden dışarıdan görülebilir. Bu iz, ağ bağlantısı olmadan cihazın beklenmeyen bir donanımı (örneğin kamera) kullanıp kullanmadığını anlamak için bir anomali sinyali olabilir. Çözüm tek bir kart ve ucuz bir USB alıcıyla çalışır, veriyi bulut'a göndermez; bu nedenle ölçüm kartta yapılır. Proje yalnızca ekibin kendi cihazı ve kendi ortamında denendi; başkasının cihazını izlemek için tasarlanmadı.

## Donanım düzeneği

T3 Gemstone O1, USB RTL-SDR Blog V3 alıcısı (kazanç 40 dB, frekans düzeltmesi 22 ppm), alıcıya bağlı bir yakın alan probu ve ölçülen cihaz olarak Samsung SM-J730F (Android 9) telefon. Telefon uçak modunda (Wi-Fi, Bluetooth ve mobil veri kapalı), şarjda değil, ekranı yukarı bakacak biçimde düz duruyor. Prob, telefonun işlemcisinin 0,5 cm üzerinde ve tüm kayıtlarda aynı yerdeydi. Tek istisna `ortam` kayıtları: bunlarda prob tüm cihazlardan (telefon, Gemstone, bilgisayar) yaklaşık 0,5 m uzaklaştırıldı. Düzenek fotoğrafı: docs/duzenek.jpg. Fotoğrafta telefonun kasası açık: arka kapak yok, anakart dışarıda görünüyor, batarya anakartın yanında duruyor ve prob anakartın üzerinde kâğıtla sabitlenmiş. Yani ölçülen şey kapalı kasalı bir telefonun yayılımı değil, açık anakartın yayılımıdır; sonuçlar bu düzenek için geçerlidir ve kapalı kasalı telefona genellenmemelidir.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır. Değerlendirme için ek Python paketi ya da sistem paketi gerekmez (numpy ve onnxruntime referans ortamda hazır gelir).

```bash
# Kurulum (requirements.txt ve apt.txt ek paket içermez)
pip install -r requirements.txt

# Uygulamayı çalıştırma: canlı gösterim (RTL-SDR takılı, rtl_power kurulu olmalı)
python3 src/canli.py --tekrar 0

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim em-yankanal
```

## Model

- **Mimari:** Üç öznitelikli standartlaştırma + çok sınıflı lojistik regresyon (yaklaşık 12 parametre). Öznitelikler: 300–450 MHz ortalama seviye (dB), 424,5–425,1 MHz aralığındaki en yüksek kutunun yerel medyana göre yüksekliği (yüksek-geçiren), aynı kutunun genel medyandan farkı.
- **Model biçimi:** ONNX (opset 13), standart işleçlerle (Sub, Div, Gemm, Softmax, ArgMax).
- **Model dosyaları:** model/model.onnx ve model/model_meta.json, repoda. Dışarıdan indirilen dosya yok.
- **Görev türü:** Sınıflandırma (3 sınıf: ortam = prob telefondan ve diğer cihazlardan yaklaşık 0,5 m uzakta, telefon = açık ve boşta/CPU yükü/ekran kapalı, kamera = arka kamera uygulaması açık).
- **Başarım metriği ve gerekçesi:** Makro F1. Test setinde sınıflar dengesiz (ortam 3, telefon 9, kamera 3 kayıt); doğruluk bu durumda "hep telefon" diyerek %60 verir, makro F1 her sınıfa eşit ağırlık verir. Doğruluk ve sınıf başına duyarlılık ek metrik olarak yazılır.
- **Eğitim verisi:** Kendi topladığımız veri. Kaynak: T3 Gemstone O1 üzerinde `rtl_power -f 300M:450M:300k -g 40 -p 22 -c 20% -i 24 -e 109`. Her kayıt yaklaşık 110 saniye, 5 tarama, 3072 örnek/kutu; dosya başına 335 satır. Eğitim: 18 Aralık 2026'da alınan iki oturum, sabah (veri/oturum_a_20261218_0802/) ve akşam (veri/oturum_b_20261218_1611/); her oturumda 5 etiketli durum (ortam, bosta, ekran_kapali, cpu, kamera_arka) × 3 tekrar = 15 kayıt, toplam 30; modelde bosta, ekran_kapali ve cpu "telefon" sınıfında birleştirildi. Etiketler, kaydın hangi koşulda alındığını yazan görev listesinden gelir (kayıt aracı koşulu ekranda gösterir). Veri seti bu repoda paylaşılmıştır.
- **Test verisi:** test-seti/kayitlar/<sinif>/*.csv. Üçüncü bir oturumdan (veri/oturum_c_20261218_170932/) 15 kayıt, aynı alıcı, aynı ayarlar ve aynı düzenek. Kart saatine göre bu oturum 18 Aralık 17:09–17:56'da, yani B oturumundan hemen sonra alındı; bağımsız bir gün değildir. Eğitim ve test aynı telefondan, ama farklı oturumlardan. Test kayıtları eğitimde ve öznitelik/sınıf seçiminde kullanılmadı. Not: 424,78 MHz çizgisini ilk oturumlardan seçtik; üçüncü oturumun kamera kayıtlarında çizgi yine çıktı. Sınıf birleştirme (3 sınıf) kararı B oturumu görüldükten sonra verildi. Ek olarak veri/kontrol_video_20261218/ altında, ekran açık video oynatılırken alınan iki dar bantlı (2 kHz kutu) tek kayıt vardır (424–425,2 MHz ve 389–390 MHz); bu kayıtlar modelin eğitiminde ya da testinde kullanılmadı. 424,78 MHz'de çizgi görünmedi, ancak tek kayıt olduğu ve aynı düzenekle alınmış dar bantlı kamera kaydı bu pakette bulunmadığı için bu bir kanıt değil, ilk gözlemdir.
- **Eğitim süreci:** Kart dışında, scikit-learn ile saniyeler içinde (training/egit.py). ONNX çizgesi onnx ile elle kurulur ve ONNX ile sklearn olasılıkları arasındaki fark denetlenir (en çok 6e-8). Veri toplama aracı training/gamestone_kayit.py (yalnızca Python standart kütüphanesi; kartta tarayıcı arayüzüyle çalışır, rtl_power çağırır).
- **Hızlandırıcıya derleme:** Yapılmadı. Model yaklaşık 12 parametreli olduğu için TIDL derlemesi anlamlı hız getirmez.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Tüm çıkarım CPU'da (ONNX Runtime CPUExecutionProvider). Öznitelik çıkarımı numpy ile CPU'da.
- **Hazır model kullanıldıysa:** Hazır model kullanılmadı.

## Sonuçlar

test-seti/ üzerinde (src/degerlendir.py, 15 kayıt; model A+B ile eğitildi):

| | Değer |
|---|---|
| Makro F1 | 0,82 |
| Doğruluk | 0,80 (12/15) |
| Sınıf başına duyarlılık (ortam / telefon / kamera) | 1,00 / 0,67 / 1,00 |
| FPS | 2,15 (T3 Gemstone O1 üzerinde, olcum/calistir.py ile ölçüldü) |
| Gecikme ortalama / p95 (ms) | 464,58 / 627,88 (aynı ölçüm; kayıt başına, 15 kayıt) |

Kamera sınıfı test setinde üç kayıttan üçü doğru. Hatalar telefon sınıfında: `ekran_kapali` koşulunun üç kaydı da "ortam" olarak sınıflandı; ekranı kapalı telefon bu üç özellikle ortamdan ayrılamıyor. Ayrıca `ortam` kayıtları farklı prob konumunda (0,5 m uzakta) alındığı için bu sınıfın ayrışması telefon etkinliğinin saptanması sayılmamalıdır; asıl ayrım telefon ile kamera arasındadır.

Oturumlar arası genelleme zayıftır. Önceki sürümde model yalnız sabah oturumuyla eğitilmişti: akşam oturumunda makro F1 0,80, üçüncü oturumda ise 0,43 aldı (kamera 0/3). Modeli iki oturumla eğitmek üçüncü oturumda 0,82 verdi. Kamera çizgisinin genliği oturumdan oturuma düştü (sabah yaklaşık 20 dB, akşam 7–10 dB, üçüncü oturum 6–8 dB; ortalama seviyeye göre). Tüm spektrumun şekline bakan bir model oturumlar arasında tutmadı (denendi), bu yüzden öznitelikleri üçe indirdik. Test seti küçüktür (15 kayıt, tek telefon, üç oturum, ikisi aynı akşam); sonuçlar bir kesinlik ölçüsü değil ilk bir göstergedir.

## Demo videosu

https://youtube.com/shorts/UhOvUzVd9wc

Gösterim, tam ayar (bir tahmin yaklaşık 110 saniye) yerine kısa tarama ayarıyla çekildi: `python3 src/canli.py --sure 25 --integrasyon 8 --tekrar 1`. Videoda iki canlı tahmin görülür: telefon boştayken "telefon", arka kamera açıkken "kamera". Kısa ayarın doğruluğu ölçülmedi; iki tahmin tek örnektir ve doğruluk kanıtı sayılmamalıdır.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Geliştirmede bir yapay zekâ asistanı (Claude) veri toplama arayüzünün yazımında, veri analizinde ve kod yazımında kullanıldı.

## Takım ve lisans

- **Takım:** em-yankanal
- **Takım Kaptanı:** [@yusuf3846](https://github.com/yusuf3846)
- **Üyeler:** [@yusuf3846](https://github.com/yusuf3846)
- **Danışman:** [@suleymanburcin](https://github.com/suleymanburcin)
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** Hazır model ve veri seti yok. Kütüphaneler: numpy (BSD-3-Clause), ONNX Runtime (MIT), onnx (Apache-2.0), scikit-learn (BSD-3-Clause, yalnızca eğitim), rtl-sdr / rtl_power (GPL-2.0, yalnızca canlı gösterimde ayrı bir program olarak çağrılır).
