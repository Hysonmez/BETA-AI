# STABIL V1.6 · Ek yüzey teknesi seyri

**Hazırlık kapsamı** — Ayrı bir kaynakta yayımlanmış tek bir deniz denemesinden 1.910 ölçüm isteği hazırladık. Veriyi hazırlayan betik hiçbir tahminciyi çalıştırmıyor. Bu sayfa kaynak, lisans ve dönüştürme kaydıdır. İlk değerlendirmeden önceki [hazırlama planı](extra16-plan.md) ile [girdi özetleri](extra16-source.json) birlikte saklanıyor.

## Kaynak ve atıf

E. Shami ve M. Namvar, [85 km yüzey teknesi deneyi, Zenodo, DOI 10.5281/zenodo.18390431](https://doi.org/10.5281/zenodo.18390431). Yayın üst verisinin tarihi 27 Ocak 2026. İki yazara atıf ve ilgili çalışma adı kaynağın [kullanım belgesindeki](https://zenodo.org/api/records/18390431/files/Readme.txt/content) talebe dayanır. Çalışma adı *Drift-Bounded Geomagnetic Navigation Using Low-Cost Inertial Sensors and a Fluxgate Magnetometer*.

[Zenodo kayıt üst verisi](https://zenodo.org/api/records/18390431) açık erişim ve [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) lisansı belirtiyor. Kullanım belgesindeki lisans da aynı. [Türetilen kesitler](extra16-zenodo18390431.npz) için aynı atıf ve lisansı koruyoruz. Altta anlatılan birim dönüşümü, özetleme ve pencereleme STABIL ekibi tarafından yapıldı. Veri sahiplerinin onayı ima edilmez.

Tek ölçüm kaynağı, üç eksenli MEMS jiroskobunun [Gyro.txt](https://zenodo.org/api/records/18390431/files/Gyro.txt/content) dosyası. Kaynak ölçümlerin üretici kalibrasyonundan geçtiği belirtiliyor. GPS, diğer sensörler ve navigasyon çıktıları alınmadı. Bu girdilerde konum, mutlak saat, kimlik bilgisi, görüntü ve ses bulunmuyor. Zenodo’nun kaynak dosyalar için yayımladığı MD5 değerleri ve yerel SHA256 kayıtları doğrulandı.

## Dönüşüm

- Kaynakta 382.074 satır, üç gövde ekseni ve rad/s birimi var. Sırasıyla ileri, sağ ve aşağı yönleri koruduk. Her satırı °/s’ye çevirdik.
- Nominal 40 Hz akışta dört ardışık örnek bir 100 ms bloğu oluşturuyor. Blok giriş vektörü, dört üç boyutlu vektörün ortalaması. Hareket hedefi, bu dört vektörün büyüklüklerinin kare ortalamasının karekökü.
- İlk satırdan başlayarak her 200 satırda bir 124 satırlık tam pencere oluşturduk. Pencereler örtüşmüyor. Başlangıç, sıra veya pencere kabulü için hareket değerlerini kullanmadık. Kaynak hatası varsa betik durur.
- Her pencerede 20 geçmiş blok, bir hazırlık bloğu ve 10 aday hedef var. `training.extra16.datasets()` V1.4’ün beş alanlı arayüzünde kaynak adı, karar bloğu sırası, 29×3 jiroskop girişi, 10 hareket etiketi ve ilk hedefe göre 10 göreli süre döndürür. `j` adımında yalnız `g[i, j:j+20]` erişilebilir. Etiketler değerlendirme ve karar sonrasındaki gözlem içindir.

**Sınırlar** — Jiroskop dosyasında örnek başına zaman damgası bulunmuyor. Tüm zamanlar yayıncı tarafından belirtilen nominal 40 Hz üzerinden hesaplandı. Örnek kaybını, gerçek zaman sapmasını veya donanım gecikmesini bu kayıttan doğrulayamıyoruz. Son hedef nominal olarak ilk hedeften 900 ms sonra geliyor. Kaynak tek denemeden oluşuyor. 1.910 istek birbiriyle ilişkili olabilir. İstek sayısı, bağımsız tekne veya seyir sayısı olarak yorumlanmamalı.

## Doğrulama

Takım klasöründe NumPy ve Python 3.12 ile yerel girdiyi ve biçimi doğrulamak için aşağıdaki komutlar yeterlidir.

```bash
python3 -B -m training.extra16
python3 -B -m unittest tests.test_extra16
```

[Üretim betiği](../../../training/extra16.py) ağ bağlantısı açmaz. Baştan üretim için yukarıda bağlantısı verilen kayıt üst verisi `record18390431.json`, kullanım belgesi `Readme.txt` ve üç eksenli jiroskop kaydı `Gyro.txt` adlarıyla tek klasörde bulunmalıdır. Aşağıdaki çağrı yeni bir çıktı dizisinde çalışır.

```bash
python3 -B -m training.extra16 --build KAYNAK --out run/extra16
```

Çevrimdışı doğrulamada tüm kaydın biçimi ve bütünlüğü denetlenir. Sayısal birim, pencere hizası ve gelecek verinin başlangıç geçmişine sızmaması için yapay girdilerle yapılan sınamalar da [test dosyasında](../../../tests/test_extra16.py) bulunur.
