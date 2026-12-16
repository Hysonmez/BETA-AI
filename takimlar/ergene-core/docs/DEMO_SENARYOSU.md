# ErgeneCore — Canlı Demo Videosu Çekim Senaryosu (75–85 sn)

## Format ve Şartname Uyumu
- **Süre:** **75–85 saniye** (şartname sınırı: 30–90 saniye).
- **Düzen:** **Yatay 16:9 yan yana** (T3 Forum `Topic 1073` onaylı: eş zamanlı iki görüntüyü kesme/hızlandırma yapmadan yan yana yerleştirmek kurgu sayılmaz).
  - **Sol yarı (Fiziksel Düzenek — Telefon/Kamera Kaydı):** T3 Gemstone O1 kartı, doğrudan bağlı Logitech USB kamera, pist şeridi maketi ve eğitim/test setinde hiç yer almayan gerçek metal/plastik FOD nesneleri.
  - **Sağ yarı (Canlı Ekran Kaydı):** O1 üzerindeki yerel Web FOD Radar (`http://<o1-ip>:8080`) — `TIDL 2xC7x`, `ZOOM AKTIF`, `C7x: ~12 ms`, `30 FPS`, `3×3 Pist Bölge Haritası`, `ICM-20948: SABIT / SARSINTI!`, `Aktif Tespitler` ve `Kalıcı Yakalama Geçmişi`.
- **Ses & Altyazı:** Kurgusuz tek çekim görüntü bozulmadan sonradan net Türkçe seslendirme + YouTube Türkçe altyazısı eklenir.
- **Yükleme:** YouTube'a **Liste Dışı (Unlisted)** veya **Herkese Açık** yüklenir; bağlantı hem `README.md` hem T3KYS başvuru formuna eklenir.

## Saniye Saniye Çekim Akışı

| Zaman | Sol Yarı (Fiziksel Aksiyon) | Sağ Yarı (Web FOD Radar'da Görünen) | Türkçe Seslendirme Özeti |
|---|---|---|---|
| **00–15 sn** | Masadaki T3 Gemstone O1 kartını, bağlı USB kamerayı ve boş pist maketini göster (internet bağlantısı yok). | `PIST TEMIZ (CLEAR)`, `TIDL 2xC7x`, `ZOOM AKTIF`, `C7x: ~12 ms`, `ICM-20948: SABIT`. | *"ErgeneCore, T3 Gemstone O1'in çift C7x hızlandırıcısı üzerinde tamamen çevrimdışı çalışan gerçek zamanlı FOD tespit sistemidir. 30 FPS canlı akışta hem tam kare hem merkez pist yakınlaştırması paralel çalışır."* |
| **15–40 sn** | Piste gerçek bir **vida / somun / anahtar** bırak (eğitim/test setinde olmayan gerçek nesne ve zemin). | Anında `ALARM · PIST KAPALI (KRITIK FOD)`, 3×3 haritada ilgili sektör kırmızı, `ID-1 STATIONARY`, olay günlüğünde kanıt kaydı. | *"Eğitim ve test setinde bulunmayan gerçek metal nesne piste bırakıldığında sistem 3 karede doğrulama yapar, 3×3 pist haritasında sektörü kırmızıya çevirir ve otomatik kanıt fotoğrafı kaydeder."* |
| **40–55 sn** | Farklı bir sektöre ikinci bir FOD nesnesi (**pense / pil / plastik parça**) bırak. | Çoklu nesne takibi (`ID-1` ve `ID-2` aynı anda), farklı risk katmanları (`CRITICAL` / `HIGH`), sıfır kutu titremesi. | *"İkinci nesne eklendiğinde sınıf oylamalı takipçi her iki cismi ayrı ID ve risk seviyesiyle eş zamanlı izler."* |
| **55–70 sn** | Kart/kamera düzeneğini hafifçe sars, sonra bırak; ardından nesneleri pistten kaldır. | Sarsıntıda `ICM-20948: SARSINTI!` uyarısı ve `STATIONARY` kilidi; nesneler kalkınca `PIST TEMIZ (CLEAR)`. | *"Kart üstü ICM-20948 IMU sensörü kamera sarsıntısını algılayarak yanlış hareket alarmlarını engeller. Pist temizlendiğinde sistem otomatik olarak CLEAR durumuna döner."* |
| **70–80 sn** | Düzenek genel planda sabit. | Web Radar telemetrisi + kalıcı olay geçmişi net görünür. | *"31 sınıflı YOLOX-tiny-lite modeli 2× C7x üzerinde 111.7 FPS kapasite ve 93 kat hızlanmayla tamamen kart üzerinde çalışmaktadır."* |

## FFmpeg Yan Yana Birleştirme Komutu (Kesintisiz, Kurgusuz)

İki eş zamanlı kaydı (`sol_duzenek.mp4` ve `sag_radar.mp4`) kesmeden, hızlandırmadan yatay 16:9 (`1920×1080`) olarak birleştirmek için:

```bash
ffmpeg -i sol_duzenek.mp4 -i sag_radar.mp4 \
  -filter_complex "[0:v]scale=960:1080:force_original_aspect_ratio=decrease,pad=960:1080:(ow-iw)/2:(oh-ih)/2:black[l];[1:v]scale=960:1080:force_original_aspect_ratio=decrease,pad=960:1080:(ow-iw)/2:(oh-ih)/2:black[r];[l][r]hstack=inputs=2[v]" \
  -map "[v]" -c:v libx264 -crf 20 -preset fast -pix_fmt yuv420p -shortest ergene_core_demo_16x9.mp4
```
