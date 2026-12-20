# 100 Hz jiroskop kesitleri ve süre denetimi

Önceki 10 Hz değerlendirmesindeki **4.706 isteğin tamamı** aynı ham kayıttaki örneklerle eşleştirildi. 20 dosyadan hiçbiri dışarıda kalmadı. İstek kimliği ve sırası [V1.8 oynatıcısıyla](../../../training/replay18.py) aynıdır. Aynı kayıtların farklı örnekleme hızlarında incelenmesi yeni bağımsız bir deney sayılmaz. Bu işlemde model eğitilmedi.

| Grup | Kaynak | İstek | Son okuma ile hedef başlangıcı arası | Hedef sonuyla hesaplanan ek beklemenin eski hesaptan en büyük farkı |
|---|---|---:|---:|---:|
| legacy | Pohang 04 ve 05 | 192 | 79,915–160,100 ms | 86,850 ms |
| legacy | CANOE, 1.600 ileri kesit dahil | 3.094 | 109,995–110,012 ms | 0,017 ms |
| fresh | CANOE | 859 | 109,996–110,012 ms | 0 ms |
| canoe17 | CANOE | 561 | 109,996–110,012 ms | 0 ms |

**Süre yorumu.** Ardışık bloklar on ham örnekten oluşur. Bir kararın son örneğiyle hedefin ilk örneği arasında on hazırlık örneği vardır. Pohang zaman damgaları düzensizdir. Bu kaynaktaki 1.728 adayın 979’unda son okumayla hedef arasında 100 ms’den az süre kaldı. Örneklerin saatleri yeniden düzenlenmedi. Sabit bir fiziksel hazırlık süresi varsayılamaz. Bu aralıklara kartın hesaplama süresi de sığmalıdır.

Eski `legacy` ölçümü ilk karar bloğu sonundan seçilen karar bloğu sonuna kadar geçen süreyi kullanır. `fresh` ve `canoe17` grupları ilk hedef sonuyla seçilen hedef sonunu karşılaştırır. Bu üç grubun tamamı için ayrıca [hedef bitiş süreleri](target-end.npz) hesaplandı. Dosyadaki `legacy.04` gibi `grup.anahtar` dizileri, ilk hedef bitişine göre dokuz bitiş farkını nanosaniye cinsinden taşır. 42.354 adayda ek bekleme en çok 850,006104 ms idi. 900 ms sınırı hiçbir adayda aşılmadı. Bu denetim yalnız kayıt zamanlarını ölçer.

## Veriyi kullanma

[Ham veri okuyucusu](../../../training/raw19.py) tanımsız grup ve anahtarlar için `None` döndürür. Dosya bütünlüğü veya saat tutarlılığı bozulursa hata verir. [Dosya listesi](../../../data/raw19/manifest.json) kaynak ve türetilmiş dosyaların SHA-256 özetlerini, [denetim kaydı](audit.json) zaman farklarını ve listenin özetini içerir.

```python
from training.raw19 import load

x, ns, start, ix = load("legacy", "04")
j = 0  # 0 ile 8 arasındaki karar adımı
history = x[:, 10*j:10*j+80, :]
```

| Dizi | Boyut | İçerik |
|---|---|---|
| `x` | N × 160 × 3 | Üç eksende derece/saniye, float32, 120–279. ham örnekler |
| `ns` | N × 160 | Her kesitin ilk kayıtlı örneğine göre nanosaniye, int64 |
| `start` | N × 9 | Aynı başlangıca göre aday hedeflerin ilk örnek zamanı, int64 nanosaniye |
| `ix` | N | Önceki isteğin özgün dizini, int64 |

Karar anında modele yalnızca `history` gider. İlk karar 120–199. örnekleri, son karar 200–279. örnekleri kullanır. Aday hedefin ilk örneği `210 + 10*j` konumundadır. İleriki adımlara ayrılan örnekler erken karara verilirse geleceğe ait bilgi sızar. `start`, hedef bitişleri, dosya adı ve istek dizini yalnız eşleme ve sonradan denetim içindir. Kesitlerde mutlak zaman, konum, ivmeölçer, görüntü veya etiket dizisi yoktur.

## Tekrar üretim ve sınamalar

Üretici, her istekte kaynak dosyadan 29 jiroskop ortalamasını, 10 RMS hedefini ve 10 eski gecikmeyi yeniden hesaplar. Hareket karşılaştırmalarında kabul edilen mutlak fark 0,000002 °/s, saatlerde 2 ns’dir. Gözlenen en büyük farklar hareketlerde 0,000001 °/s, saatlerde 1 ns altında kaldı. Yalnız eşleşen kesitler yazılır. Saklanan 160 örnekte yedi hedef bloğu tamamen görülebilir. Diğer hedeflerin denetimi özgün kayıttan yapılır.

Takım klasöründen `python -m unittest tests.test_raw19 -v` komutu özgün arşivler olmadan da çalışır. Önceki proje klasörlerinin tamamı yereldeyse `python -m training.raw19 ../../.. --audit-only` eski kaynakları yeniden okuyarak mevcut kesitleri doğrular ve süre raporunu yeniden oluşturur. Kesitleri de yeniden üretmek için `--audit-only` kaldırılır. Ağ bağlantısı gerekmez. Kaynağı bulunamayan veya hizalanamayan dosya üretimde atlanır, denetim sırasında hata verir.

## Kaynak ve kullanım koşulları

- [Pohang Canal Dataset](https://github.com/dhchung/pohang_canal_dataset), Dongha Chung, Jonghwi Kim, Changyu Lee ve Jinwhan Kim, KAIST MORIN Lab, 2023. [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) ticari olmayan kullanıma izin verir. `pohang04-nav.zip` ve `pohang05-nav.zip` içinde yalnız `navigation/ahrs.txt` zaman ve jiroskop sütunları işlendi.
- [CANOE](https://registry.opendata.aws/canoe/), University of Toronto Institute for Aerospace Studies, Autonomous Space Robotics Lab. [Veri lisansı](https://github.com/utiasASRL/pycanoe/blob/main/DATA_LICENSE.md) [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) kapsamındadır. IMU dosyalarındaki ilk dört sütun işlendi. Önceki sürümlerde olduğu gibi açısal hız rad/s varsayıldı ve derece/saniyeye dönüştürüldü. Değerler 1/131,072 °/s adımıyla uyumludur. Ölçekle ilgili sonuçlar bu varsayıma bağlıdır.
- Kayıtlar örnek aralığına göre kırpıldı ve zamanlar göreli hâle getirildi. Kaynak sahiplerinin bu çalışmayı onayladığı ima edilmez. Veriler için yukarıdaki lisanslar, takım kodu için [proje bildirimleri](../../../NOTICE.md) geçerlidir.
