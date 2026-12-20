# GitHub çalışma kuralları

## Platform

Takımın sürüm kontrol platformu GitHub'dır. Yarışma geliştirmesi `t3gemstone/challenge-01` deposunun fork'u üzerinde yürür. Teslim, resmî depoya pull request ile yapılmaz. Fork bağlantısı başvuru formuyla iletilir. Ayrıntı `rules/competition.md` içindedir.

## Dallar

- `main`, resmî `main` ile aynı çizgide tutulur. Üzerinde doğrudan geliştirme yapılmaz.
- Her iş parçası `feature/<kisa-ad>` dalında yapılır.
- Dal adı küçük harf, rakam ve tire kullanır.
- Geçmiş yeniden yazılmaz. Force push, hazırlık belgelerinin yetkisi dışındadır.
- Açık bir pull request, kaptan istemeden yeni commit ile değiştirilmez.

| Dal | Rol |
|---|---|
| `feature/ai-vision` | Görüntü: YOLO, geometri, ONNX, Observation |
| `feature/decision-engine` | Karar motoru: DAMA, ADG, Predict, Detect, Decision |
| `feature/dataset-engineering` | Kaptan: veri seti ve sıralı oturumlar |
| `feature/edge-integration` | Kaptan: düzenek, kamera, O1, TIDL |
| `feature/system-integration` | Kaptan: sözleşme, MCRA, Verify, ekran, teslim |

## Pull request

- Bir pull request tek bir işi taşır ve `takimlar/dup4-t3-gemstone/` dışına çıkmaz.
- Başlık yapılan işi söyler.
- Açıklama, doğrulanan sonucu ve bilinçli olarak yapılmayan işi ayırır.
- Birleştirme kaptanın kontrolündedir. Onay yokken merge yapılmaz.
- Git çakışmasının olmaması, şablon denetiminin geçtiği anlamına gelmez. `.github/workflows/takim-kontrolu.yml` çalışıp sonuç vermeden pull request hazır sayılmaz.
- Fork'ta Actions kapalıysa, denetim çalışmadan önce bir kez etkinleştirilir. Bu ayar resmî dosyayı değiştirmez.

## Commit

- İleti, değişikliğin nedenini kısaca söyler.
- Yazar metadata'sına ve dosya içeriğine ad-soyad, kişisel e-posta, erişim anahtarı ve parola yazılmaz. Ayrıntı `rules/security.md` içindedir.
- Notebook commit'lenirken hücre çıktısı temizlenir. Ortam kanıtı pull request açıklamasında sürüm listesi olarak durur.
- Yarışma şablonunun zorunlu dosyaları silinerek "temizlik" yapılmaz.

## Yerel çalışma ağacı

Kayıt dışı yerel denemeler bu kuralların parçası sayılmaz ve silinmez. O denemeler ancak ayrı bir karar ve ayrı bir pull request ile takım klasörüne bağlanır. Hazırlık belgeleri GitHub'a, açık bir gönderme kararı olmadan gönderilmez.
