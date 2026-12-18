# AQUA V5.6 · Gerçek dolumda kısa görüntü kesintileri

18 Aralık 2026 · T3 Gemstone O1-03 · 5 Hz · 0–15 cm · [Ana rapor](../../README.md)

Beyaz zeminli A2 dolumunda ana ölçümün boş bıraktığı 60 karenin 16’sında çizgi yeniden seçilebildi. Aynı üç kayıtta O1-03 [TIDL8](tidl8.json) ve [CPU](cpu.json) sonuçları aşağıda. Başlangıçta referans toplamak için ayrılan kareler paydaya girmiyor.

| Kayıt | Ölçüm denemesi | Ana okuma | Ek görsel okuma | Toplam |
|---|---:|---:|---:|---:|
| A1 · Kuru kontrol | 257 | 0 | 0 | 0 |
| A2 · Beyaz fon | 501 | 441 | 16 | 457 |
| A3 · Benekli fon | 446 | 358 | 0 | 358 |

A2 için görsel kapsama %88,0’dan %91,2’ye çıktı. Her iki motorda ilk ön uyarı 62,8 saniyede ve ilk eşik bildirimi 78,0 saniyede kaldı. [Mac CPU](mac.json) ile aynı üç kayda ek olarak kısmi dolum B1 ve kısaltılmış B2 de incelendi. Bu son iki kayıtta sırasıyla 299/303 ve 185/188 ana okuma var, ek okuma yok. Beş dosya dört çekime ait ve geliştirmede kullanıldı.

## Hangi durumda ek okuma üretiliyor?

[Algoritma](../../src/sureklilik.py) en az dört tutarlı ana okumadan sonra son çizginin çevresindeki 17 satırı on dikey şeritte saklar. Ana yöntem ortak yüzey bulamadığında 0,65 saniyeye kadar yakın çevrede aynı şekli arar. En az altı şeritte yeterli kontrast, benzerlik ve diğer konumlardan ayrışan bir tepe gerekir. Yeni kareden kanıt olmadan eski değer tekrarlanmaz. Yardımcı değer yeni bir referans oluşturmaz.

Panelde ≈, CSV’de yardımcı değer için `yardimci_cm` kullanılır. Ana ölçüm, alarm, hız ve süre tahminleri aynen korunur. Üç kayıt için iki motorun zaman, seviye, durum ve tahmin dizileri [önceki kart ölçümleriyle](../o1-03/izler.json) eşleşti. TIDL8 ile 1.204, CPU ile 1.204 ölçüm denemesi yapıldı. İki motorda da bu çalışmada 200 ms’yi aşan kare olmadı.

**Sınır** — 16 karenin bağımsız cetvel etiketi yok. Komşu geçerli ana okumalar arasındaki doğrusal geçişle en büyük fark 0,48 cm oldu. Bu yalnız bir tutarlılık kontrolüdür. Sonraki kareler çalışma sırasında kullanılmaz. Hızlı dolum ve uzun kesintilerde sistem değer vermeyebilir. Bu değişiklik referanslı paneli kapsar. Standart modun gerçek kayıtlardaki [düşük kapsaması](../o1-03-v55/README.md) devam ediyor.

## Doğrulama

[Kod özetleri](kaynak.sha256) · [Karşılaştırma betiği](../../training/sureklilik_kiyas.py) · [Testler](../../tests/test_sureklilik.py). Kartta yalnız görüntü işleme ve ölçüm kodu çalıştırıldı. Panel ve CSV entegrasyonu yerel sürümdedir. Özel çekimler teslimde yoktur. Mevcut özetleri doğrulamak ve kendi 5 Hz kayıtlarınızla tekrarlamak için takım klasöründe aşağıdaki komutları kullanabilirsiniz.

```bash
python3 -B training/rapor_dogrula.py
python3 -B -m unittest discover -s tests -p 'test_sureklilik.py'
python3 -B training/sureklilik_kiyas.py --motor cpu --kuru kuru.npz dolum.npz --out sonuc.json
```
