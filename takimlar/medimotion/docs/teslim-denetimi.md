# Teslim denetimi ve açık maddeler

Bu belge tam uygunluk sertifikası değildir. Kanıtı olanlar ve tamamlanmamış maddeler ayrıdır.

| Madde | Durum | Kanıt / kalan iş |
|---|---|---|
| Seçilen model ve sürüm | Hazır aday | Yeni kasis modeli; model/çıkarım 93f61a7, SHA256 dosyaları korundu. |
| Önceki çalışmaların korunması | Aşamalı kayıt | Önceki karşılaştırmada 91 kaynak dosyası ve HEAD korundu. Yayın öncesi aşama bu hazırlığı yalnız takım klasörüne uygular; önceki commitler ve ilgisiz değişiklikler korunur. |
| O1 üzerinde gerçek TIDL | Ölçüldü | Her çağrıda TI zamanları doğrulandı; sessiz CPU geri dönüşü kabul edilmedi. |
| Eş koşullu karşılaştırma | Ölçüldü | Ana–kasis–kasis–ana, aynı veri özetleri, kurulu aynı paketler, ağ yalıtımı. |
| Ana metrik ve sınıf AP50 | Ölçüldü | Çukur/kasis mAP50; araç AP50 ek tanı. |
| Paket kurulumu / Git yayını | Kısıtlı hazırlık | Yalnız yerel commit hazırlanır; apt/pip, push, force, PR veya yayın yapılmaz. |
| README şablonu ve kod kontrolleri | Geçti | Eksik Sonuçlar başlığı teslim kopyasında geri getirildi; resmî statik denetim ve sekiz mevcut kod testi geçti. |
| Ubuntu 22.04 Minimal + EdgeAI 11.0 | Doğrulanmadı | Fiziksel kart Ubuntu 24.04; referans ortamda temiz test gerekir. |
| 666 testin bağımsızlığı | Sağlanmıyor | Yeniden kurulan ilk eğitimle 31 birebir dosya, kaynak varyantı örtüşmeleri; mutlak saha doğruluğu diye sunulmaz. |
| 493 alt küme | Tanı | Kaynak örtüşmesi azaltılmış; bağımsız saha testi değildir. |
| Seçimde kullanılan iç veriler | Nihai kanıt değil | 493/666 ve önceden incelenmiş pilot sürüm kararına girdi verdi; seçim sonrası bağımsız son test yapılmadı. |
| Gerçek sensör / sentetik ayrımı | Etiketlendi | Canlı arayüzde SENTETİK IMU görünür; sentetik senaryo sonuçları gerçek sürüş sonucu sayılmaz. |
| Demo videosu | Elle teyit gerekiyor | URL var; yeni sürüm, kesintisizlik, 30–90 saniye ve görüntü/IMU kaynak ayrımı doğrulanmalı. |
| Demo akıcılığı | Kaynakla sınırlı | Kaynak 3 FPS; akış kaynak hızına göre zamanlandığı için tam kare gösterim de en fazla 3 FPS. Yüksek FPS kaynakta uçtan uca hız ölçülmedi. |
| Fork, upstream PR, form | Yayımlanmaya hazır plan | Şartname v1.3 s.3 PR ister; bu oturumda yayın yapılmadı. |
| Takım/forum/danışman/onay | Teyit edilmedi | Ekip kendi katılım koşullarını tamamlamalı. |
| Model ve veri hakları | Teyit gerekiyor | İlk TI ağırlık dosyasına özgü yeniden dağıtım ve görsel/video hakları kesinleştirilmedi. |

Kaynaklar: [resmî şartname v1.3](https://mth.tc/T3GS-EdgeAI), [değerlendirme](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/evaluation), [görev](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/task). Şartname, repo özetine göre önceliklidir. v1.3'ün upstream PR maddesi web/repo özetinde görünmeyebilir.

Resmî forum [IMU açıklaması](https://community.t3gemstone.org/t/uzaktan-o1-demosunda-canli-imu-verisi-ve-kopyaya-eklenen-cift-darbe/1090), gerçek sensör ile yapay kopyanın açık ayrımını ister. Kullanıcının aktardığı kayıtlı yol/sentetik IMU izni doğrultusunda bu kaynaklar gizlenmez; saha doğrulaması gibi gösterilmez.
