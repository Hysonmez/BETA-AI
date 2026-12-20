# Ölçüm kanıtları

`karsilastirma.json` dört tamamlanmış ABBA koşusunu, sınıf AP50 değerlerini ve 493 alt kümenin hesabını içerir. `kart-kosulari/` altında aynı etiketlerden üretilmiş tahminler, per-frame süreler, model SHA256 ve ortam özetleri vardır. Ana/sonuç betiği `training/teslim_karsilastirma.py` dosyasıdır; paket kurmaz.

493/666 iç sonuçları teslim sürümü seçiminde kullanıldı; seçim sonrası bağımsız nihai test değildir. Buradaki `dogrulama-ozeti.json`, önceki karşılaştırma/ayrı teslim kopyası aşamasının tarihsel kaydıdır. İçindeki `commits_created: false` o aşamayı anlatır; daha sonraki yalnız yerel commit hazırlığıyla karıştırılmamalıdır.

`ic-test-666-etiketler.json` yalnız etiketleri içerir; 666 ham görüntü dağıtılmamıştır. Bu etiket/tahminlerle AP tekrar hesaplanabilir; FPS yeniden üretimi aynı içerikteki görüntüleri gerektirir. Kaynak görüntüler RDD2022, Roboflow Speed Bump v3 ve COCO verileridir; README'deki kaynak ve lisans koşulları geçerlidir.

`test_benchmark.py` boş sınıf ve negatif kare hesabını kontrol eder. `analyze_comparison.py` ve `audit_provenance-oturum.py` yerel oturum kaydıdır; kullanılan dış veri dizinleri başka ortamda uyarlanmalıdır. Test/dosya özetleri ile muhafazakâr 493 alt küme kimlikleri köken JSON'unda saklıdır.

Ham çıktılardaki `video180`, istenen üst sınırın adıdır. Mevcut video yalnız 38 kare/3 FPS olduğu için gerçek ölçüm 38 karedir; video doğruluğu ölçülmedi. FPS tarayıcı/IMU dahil uçtan uca hız değildir.
