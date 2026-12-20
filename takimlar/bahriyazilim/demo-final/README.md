# Bahrirota STABIL · 3B ölçüm demosu

[STABIL-FINAL.html dosyasını açın](STABIL-FINAL.html). Çevrimdışı çalışır. 3B sahne için WebGL 2 gerekir. Başlangıçta H2OmniX’in ikinci seyrindeki dokuzuncu istek tamamlanmış durumda. Oynat düğmesiyle devam edin. Kaydırıcı kayıt zamanını, oklar önceki veya sonraki tamamlanmış isteği seçer. Tekneyi sürükleyebilir, yakınlaştırabilir, üstten ve yandan inceleyebilirsiniz. Çift tıklama kamera konumunu sıfırlar.

## Üç kısa inceleme

- **Doğru öneri.** H2OmniX 02, istek 9. Sistem 705 ms bekledi, hedef için 1,31 °/s tahmin etti. Hedefte 0,89 °/s ölçüldü. Kayıtta 42,75 saniyeye dönünce henüz gözlenmemiş ölçüm alanı boş kalır.
- **Hatalı öneri.** H2OmniX 05, istek 32. Hız tahmini 1,28 °/s idi. Hedefte 4,67 °/s ölçüldü. Bu öneri başarısız oldu.
- **Hafif hareket.** DIMDA, istek 13. Karar başlangıcında hafif hareket belleğinde 12 geçmiş istek bulunuyor. Sistem bu istekte çekimser kaldı.

## Grafik ve karşılaştırma

Son 8 saniyedeki turkuaz çizgi her on jiroskop örneğinden hesaplanan açısal hızın RMS değeridir. Mor çizgi, V2.1 içinde kullanılan üçlü geçiş modelinin kalibrasyon uygulanmamış hız tahminidir. Tamamlanan her bloktan iki blok sonrası için hesaplanır. Gözlenmemiş son iki noktanın zamanları nominal 100 ms aralığa göre çizilir. Görselleştirme için yapılan ek tahminler karar mekanizmasına geri gönderilmez. Noktalar yalnız geçmiş ve mevcut örneklerden üretilir.

Karar kutusundaki tahmin, temkinli V2.1 profilinin seçtiği aday içindir. Önceki zamanlayıcı da adayı seçebilir. Çekimser kaldığında kutuda son değerlendirdiği hedefin ölçümü gösterilir. Ölçümün üzerine gelmeden önce değer gizlidir. **Bekleme**, kayıt zaman ekseninde istekten seçime kadar geçen süredir. İşlemci gecikmesi bu değere dahil edilmez. Bir hareket türünün destek sayısı, son 48 kapalı isteğin kaçında o gruptan en az bir uygun gözlem bulunduğunu gösterir. Her istek iki gruba da girebilir. Durum istek başlangıcında sabitlenir.

Basit eşik yöntemi son bloğun RMS değeri 1,50 °/s veya altındaysa ilk böyle adayı seçer. Her iki yönteme de aynı dokuz aday ve aynı hedef koşulları verilir. Toplamlar son adayın hedefi kapandıktan sonra güncellenir. Doğrulamada, seçilen hedef ilk hedefe göre en çok 900 ms sonra kapanmalı ve ölçülen RMS 1,50 °/s’yi geçmemelidir.

| Gösterilen kayıt | İstek | V2.1 doğru / hatalı | Basit eşik doğru / hatalı |
|---|---:|---:|---:|
| H2OmniX 01–05 | 173 | 5 / 1 | 5 / 14 |
| DIMDA en uzun kesintisiz bölüm, 99,82 s | 20 | 2 / 0 | 12 / 2 |

Bu örnekler daha önce incelenen kayıtlardan seçildi. H2OmniX’te daha az hata var. DIMDA kesitinde çok sayıda fırsat kaçtı. [Tam karşılaştırma](../docs/final21/known/requests.csv) ve [V2.1 karar kayıtları](../docs/v21/replay/cautious/requests.csv) her istek için denetlenebilir.

## Kayıt, simülasyon ve bağlı kaynak

3B tekne ve görsel deniz simülasyondur. İvme ve jiroskop verisinden elde edilen göreli açı, [mevcut dijital ikizin](../web/ikiz/README.md) gövdesine uygulanır. Görselleştirmede kamera başlangıç yönü değişebilir. Gerçek gövde şekli, rota veya dalga yüksekliği çıkarımı yapılmaz. Tarayıcı kayıtlı sonuçları oynatır. Çıkarım Python aşamasında yapıldı.

Kart kutusunun varsayılan değerleri [O1-14 V1.6 arşivindeki](../docs/v16/health/long16/summary.json) 90 dakikalık sabit IMU deneyinden gelir. CPU değeri tüm sistemin ortalaması, RSS süreç belleğinin en yükseği, sıcaklık en sıcak bölgenin en yüksek örneğidir. Bu araştırma sürümünün kart performansı ayrıca ölçülmelidir.

İsteğe bağlı olarak yetkili kart oturumunda, gerçek zamanlı izleyicinin JSONL çıktısını yerel bilgisayarda `python3 -B demo-final/bridge.py` komutunun standart girdisine bağlayın. Yazdırılan yerel 127.0.0.1 adresini açın. Yardımcı program kendi başına kart bağlantısı kurmaz. Veriyi yalnız o bilgisayardaki tarayıcıya sunar. Dış IP’ye bağlanmaz ve dosyaya yazmaz. Kart kutusu ayrı akışı gösterir, kayıtlı tekne çizimi değişmez.

İzleyici her satırda `source` alanında `O1-21`, artan saniye cinsinden `t`, sistem CPU yüzdesi `cpu`, MiB cinsinden süreç belleği `rss` ve °C cinsinden en sıcak bölge `temp` alanlarını göndermelidir. Bulunamayan ölçümler için JSON null kullanılabilir. Altı saniye boyunca veri yoksa değerler gizlenir. Aynı bağlantıda [IMU gözlemcisinin](../training/observe110.py) anlık `block` çıktıları da mevcutsa ayrı bir RMS satırı görünür. Son 1,5 saniyede IMU alınmadığında bu satır gizlenir. Kaynak kimliği standart girdi üzerinden doğrulanamaz. Köprüye yalnız gerçek zamanlı kart çıktısını bağlayın. Kayıtları göstermek için bağımsız HTML dosyasını kullanın.

## Yeniden üretim

Takım dizininden Python için NumPy ile ONNX Runtime gerekir. Paketlenmiş HTML tüm kaynakları içerir. Yalnız yeniden derlemek için mevcut dijital ikizin sabitlenmiş Node bağımlılıkları gerekir.

```sh
python3 -B demo-final/prepare.py
python3 -B demo-final/verify.py
npm ci --prefix web/ikiz
node demo-final/build.cjs
```

Python denetimi 193 istekte iki yöntemin seçimlerini ve sonuçlarını [bilinen kayıt deneyine](../docs/final21/known/requests.csv) karşı sınar. Üretim sırasında V2.1 tahminleri ve geçmiş destek sayıları da denetlenir. Model dosyaları değiştirilmez.

## Kaynaklar ve lisanslar

- Matko Batoš ve Đula Nađ, [DMIAN](https://doi.org/10.1016/j.conengprac.2026.106991), [Apache 2.0](../docs/DMIAN-APACHE.txt). H2OmniX 01–05 jiroskop ve ivme kesitleri.
- Morgan Pierre André Louédec, Dimitrios Dagdilelis, Mogens Blanke, Rasmus H. Andersen ve Roberto Galeazzi, [DIMDA](https://doi.org/10.11583/DTU.35249317.v1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Her iki kaynakta on örneklik hareket özetleri, göreli zamanlar, kararlar ve tahminler Bahriyazılım tarafından üretildi. Ayrıntılar [veri bildiriminde](../NOTICE.md). [Three.js lisansı](../web/ikiz/THREE-LICENSE.txt) ve [ikiz kaynakları](../web/ikiz/LICENSE).
