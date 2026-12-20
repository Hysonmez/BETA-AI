# Operatör arayüzü

Ekran `ui/` altındadır. Statik HTML, CSS ve JavaScript'tir. Algoritma çalıştırmaz ve dört mesajın şemasını değiştirmez. Yerleşim tek sayfadır. Üst çubuk sabit kalır. Beş parçanın kart rengi montaj durumundan gelir: tam yeşil, kısmi amber, yok kırmızı. Altta kamera ve 1–4 sıra ile Predict, Detect, Recover, Verify durur. Ayrı menü sekmeleri ve parça şeması yoktur. Stitch taslağındaki yüzde, FPS, kullanıcı ve üretim adetleri bu ekrana yazılmaz.

Kayıtlar üç yoldan gelir:

- Canlı izleme, ana uygulamanın `oturum/karar_noktasi/` altındaki JSON kayıtlarını `src/ui_server.py` üzerinden okur. Sunucu yalnız `127.0.0.1` adresindedir.
- Temsilî düğme, `examples/` altındaki dört örneği ve `configs/assembly_recipe.json` reçetesini okur. Bu düğme canlı izlemeyi durdurur.
- Dosya seçiciler, operatörün seçtiği Observation, Decision, Recovery, Verification ve reçete dosyasını okur. Elle yükleme canlı izlemeyi durdurur.
- Görsel dosyası, proje klasörü veya seçilen klasör `src/vision/oynatici.py` ile YOLO V19 üzerinden işlenir. Rozet gerçek görüntü dosyası, temsilî senaryo ve fiziksel kamerayı ayırır. Mevcut klasörlerdeki kareler bağımsızdır; ilişkisiz görüntüler tek montaj oturumu sayılmaz ve geri sarma o karenin belleğini yeniden kurar. Durdurma, yolda kalan kare isteğinin indeksi ilerletmesini engeller. Görüntü dosyası açıkken yeniden kontrol aynı kareyi yeni kanıt diye çoğaltmaz. Kare süresi okuma, model yükleme, ön işleme, YOLO, son işleme ve karar aşamalarını ayrı gösterir. Model yükleme yalnız ilk karede büyür. Bu süre bu bilgisayarın ölçümüdür; O1 ölçümü değildir.

Boş alan boş kalır. Ölçü, kutu, risk, hata, plan veya doğrulama uydurulmaz. Kayıtlardaki oturum veya karar noktası farklıysa ekran bunu gösterir ve birleştirmez.

| Bileşen | Okuduğu yer |
| --- | --- |
| Kamera alanı | Observation `image` ve `bbox`. Dosya yolu yoksa görüntü dosyası yok yazılır. |
| Algılanan parçalar | Observation `parts` |
| Montaj durumları | Decision `parts`. `UNKNOWN` ve örtülü parça doğrulanmış sayılmaz. |
| Predict | Decision `risk` ve `blocked_actions` |
| Detect | Decision `error_codes` ve `findings` |
| MCRA planı | Recovery `status`, `target_state`, `addressed_error_codes` |
| Sıralı işlemler | Recovery `ordered_actions` ve `operation_count` |
| Verify | Verification `result`, `unresolved_errors`, `new_observation_ids` |
| Oturum | Dört mesajın `session_id`, `decision_point_id`, `timestamp_ms` |
| Reçete | `verification` ve `production_plan_allowed` |
| Bağlantı | Hangi kaydın yüklü olduğu. O1 bağlantı kaydı bu ekranda yoktur. |

`PLAN_FOUND` plan bulundu demektir. Uygulanmış düzeltme olarak gösterilmez. Recovery mesajı yoksa ekran `recovery_durum.json` içindeki nedeni yazar. Bu neden, yol bulunamadığı anlamına gelmez. `UNVERIFIED` kanıt yetersizliğidir. Temsilî `SUCCESS` gerçek montaj başarısı ve yarışma skoru değildir. Canlı kayıtta `cikarim_yapildi` yoktur.

Kısmi JSON okunmaz; ekrandaki son tutarlı kayıt durur. Oturum, karar noktası veya zaman sırası tutmuyorsa ekran kayıtları birleşik sonuç saymaz. Bağlantı kesilirse ve kayıt eskiyse bu durum yazılır. `expected.json` arayüze açılmaz.

Açma yöntemi `ui/README.md` içindedir.

## Denetim

Ekran yerel sunucuda açılır. Temsilî örnek, eksik Recovery, eksik doğrulama ve dar ekran ayrıca bakılır. Jüri ölçümü değildir. Python testleri algoritmayı ve kayıt akışını denetler; ekran onları değiştirmez.
