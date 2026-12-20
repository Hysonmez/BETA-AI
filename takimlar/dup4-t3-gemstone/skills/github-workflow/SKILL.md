# GitHub iş akışı

## Skill adı

`github-workflow`

## Açıklama

Feature branch açma, tek klasörlük pull request hazırlama ve kaptan onayına bırakma adımlarını uygular. Geçmişi yeniden yazmaz, birleştirmez ve resmî depoya pull request açmaz.

## Kullanım koşulları

- Yeni bir iş dalı gerekiyorsa
- Pull request metni hazırlanacaksa
- Dalın `main` ve açık bir pull request ile ilişkisi kontrol edilecekse

Birleştirme isteği kaptandan gelmeden merge adımı çalıştırılmaz.

## Görev kapsamı

- Dalın `feature/<kisa-ad>` biçiminde olduğunu ve `rules/github.md` içindeki rol tablosuna uyduğunu kontrol eder.
- Değişen yolların `takimlar/dup4-t3-gemstone/` içinde kaldığını kontrol eder.
- `main` üzerinde doğrudan commit önermez.
- Pull request açıklamasına doğrulanan sonucu, çalışmayan denetimi ve yapılmayan işi yazar.
- Actions'taki takım klasörü denetiminin sonuç üretip üretmediğine bakar.

## Çalışma prensipleri

- Ayrıntılı kural `rules/github.md` dosyasındadır.
- Açık bir pull request'e, kaptan istemeden commit eklenmez.
- Force push, rebase ile geçmiş temizleme ve `git commit --amend` bu becerinin araçları değildir.
- Git çakışmasının olmaması hazır olma ölçütü değildir. Şablon denetiminin sonucu ayrıca yazılır.
- Kayıt dışı yerel dosyalar, ait oldukları iş seçilmeden stage edilmez. Takım dizinini bütün halinde eklemek, deneme kodunu da alır.
- Push ve merge ancak açık istek varsa yapılır.
