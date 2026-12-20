# Demo videoları

Varsayılan girdi **`yol-girdi-30fps.mp4`**: 1280×720, 30 FPS, 376 kare, yaklaşık 12,53 saniye. Kartta mevcut `12604095_3840_2160_30fps.mp4` dosyasının 720p kopyasıdır. Özgün 4K dosya korunur; dönüşümde kare atlama, kare ekleme veya FPS değişikliği yapılmadı. Uzamsal küçültme ve MPEG-4 kodlama uygulandı.

Önceki `yol-girdi-pexels.mp4` (1280×720, 3 FPS, 38 kare) değiştirilmeden tutulur. Dosyalar ve kaynak SHA256 bilgileri [manifestte](yol-girdi-30fps.json) bulunur. Özgün indirme adresi ve dosyaya özgü yeniden dağıtım hakları bu çalışma sırasında ayrıca doğrulanmadı; karttaki mevcut kullanıcı dosyası kullanıldı.

Arayüzde **İşlem FPS**, son 10 karenin önişleme, model çağrıları ve son işlem sürelerinin ters ortalamasıdır. Video okuma, kutu çizimi, JPEG kodlama, HTTP aktarımı ve kaynak hızını bekleme bu değere dahil değildir. **Kaynak FPS**, video dosyasından okunur. 30 FPS kaynak, tarayıcıya 30 FPS görüntü ulaştığı anlamına gelmez.

30 FPS klipte USB üzerinden PC'ye 100 JPEG kare alınarak yapılan doğrulamada, ilk 20 kare sonrasında alınan akış 10,86 FPS; örneklenen işlem göstergesi yaklaşık 26,30–26,62 FPS oldu. Tam kare modu kullanıldı; yerel JSON [ölçüm kaydında](../docs/teslim-kanitlari/canli-30fps-akis.json) tutulur. Bu canlı demo kontrolü, 493 görüntülük resmî jüri ölçümünden ayrıdır. Video kutu etiketleri olmadığı için bu klibe doğruluk skoru verilmedi. IMU senaryosu sentetiktir.

Tespitler, kutunun içinde saydam bir renk geçişiyle vurgulanır; kutu ve etiket görünür kalır. Kaplama kutu konumu ve güven skorundan çizilir; piksel bazlı model açıklaması veya nesne segmentasyonu verisi içermez. Çizim, İşlem FPS ölçümünden sonra yapılır. [60 karelik akış kontrolü](../docs/teslim-kanitlari/canli-isi-kaplamasi-akis.json) sırasında 30 FPS kaynak doğrulandı; gösterilen işlem hızı ısınma sonrasında yaklaşık 26,47–26,56 FPS, PC’ye gelen akış 10,60 FPS oldu. Bu kontrol, resmî jüri testi değildir.
