# Operatör ekranı

Statik HTML, CSS ve JavaScript. Karar, plan veya doğrulama üretmez. Harici kütüphane ve ağ bağlantısı gerekmez.

## Açma

Takım klasöründen:

```bash
py -3 src/ui_server.py --kayit kayitlar
```

Tarayıcıda `http://127.0.0.1:8765/ui/` adresini açın. Sunucu yalnız bu bilgisayardan erişilir. Başka bir dosya yolu, `expected.json` ve yarışma ölçüm dosyaları sunulmaz.

**Canlı kaydı izle**, ana uygulamanın yazdığı oturum klasörünü iki saniyede bir okur. Son dosya 120 saniyeden eskiyse ekran eski kayıt der. **Temsilî örnekleri yükle** düğmesi `examples/` ve `configs/assembly_recipe.json` dosyalarını okur ve canlı izlemeyi durdurur. Bu dosyalar değiştirilmez.

Dosya seçiciler, aynı dört mesajı ve reçeteyi elle yükler. Elle yükleme de canlı izlemeyi durdurur.

## Ayrım

Gözlem kaynağı `representative` ise ekran temsilî çalışmadır. Canlı kayıtta kamera veya model olsa bile çıkarım yapılmış yazılmaz. `PLAN_FOUND` uygulanmış düzeltme değildir. Recovery mesajı yoksa kayıtlı neden gösterilir; bu neden arama sınırı iddiasına çevrilmez.

Micro F1 bu ekranda hesaplanmaz.
