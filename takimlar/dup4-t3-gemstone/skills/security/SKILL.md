# Güvenlik taraması

## Skill adı

`security`

## Açıklama

Paylaşılacak dosya, notebook ve commit metninde erişim anahtarı ile kişisel bilgi arar. Bulguyu dosya yoluyla bildirir. Anahtarın kendisini rapora yeniden yazmaz.

## Kullanım koşulları

- Dosya commit veya pull request öncesinde taranacaksa
- Notebook, Drive yolu veya ortam dosyası eklendiyse
- Commit yazar bilgisinin repoya kişiyi tanımlayan veri taşıyıp taşımadığı soruluyorsa

Bu beceri hesap oluşturmaz, anahtar üretmez ve parolayı "daha güvenli bir yere" kopyalamaz.

## Görev kapsamı

- Metin dosyalarında API anahtarı, özel anahtar bloğu, bulut erişim anahtarı, parola ve kişisel e-posta arar.
- Notebook çıktılarında hesap yolu ve belirteç arar.
- Git yazar adı ve e-postasının kişiyi tanımlayıp tanımlamadığına bakar.
- Drive paylaşımının hesap parolası yerine klasör izni ve kısayol ile anlatıldığını kontrol eder.
- `olcum/kontrol.py` içindeki gizli bilgi kalıplarının hata üreteceğini hatırlatır. Kalıbın aramadığı gizli bilgi de kabul edilmez.

## Çalışma prensipleri

- Kural metni `rules/security.md` dosyasındadır.
- Bulgu raporunda gizli değer tekrarlanmaz. Dosya, satır ve tür yazılır.
- Düzeltme, değeri belgeden çıkarmaktır. Değeri başka bir dosyaya taşımak düzeltme değildir.
- Resmî ölçüm dosyası güvenlik gerekçesiyle takım dalında değiştirilmez.
- Yerel deneme, tarama sırasında silinmez. Gönderilmeyecekse stage edilmemesi istenir.
- Üyeler belgelerde GitHub kullanıcı adıyla anılır. Kullanıcı adı yokken rol adı kullanılır: kaptan, karar motoru, görüntü. Ad-soyad yazılmaz.
