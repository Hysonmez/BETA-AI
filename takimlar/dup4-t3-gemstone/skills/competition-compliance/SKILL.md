# Yarışma uygunluğu

## Skill adı

`competition-compliance`

## Açıklama

Takım klasörünü yarışmanın doğrulanmış çerçevesine ve V1.3 kararına göre kontrol eder. Eksik şablon parçasını, klasör dışına taşan değişikliği ve kilitlenmemiş ürün iddiasını ayırır.

## Kullanım koşulları

- Takım klasörü gönderilmeden önce
- Pull request'in şablon denetimine hazır olup olmadığı soruluyorsa
- Yeni bir dosyanın şablonun neresine ait olduğu soruluyorsa

Ölçüm betiğini kartta çalıştırmak ve model eğitmek bu becerinin işi değildir.

## Görev kapsamı

- Klasör adının `dup4-t3-gemstone` olduğunu hatırlar.
- `README.md`, `LICENSE`, `degerlendir.sh`, `test-seti/`, `model/`, `src/`, `requirements.txt` ve `apt.txt` durumuna bakar.
- `AGENTS.md`, `rules/` ve `skills/` dosyalarını iç belge sayar; zorunlu şablon dosyasının yerine koymaz.
- Değişikliğin `olcum/`, `sablon/` ve `.github/` dışına çıktığını doğrular.
- `olcum/kontrol.py` çalıştırılacaksa dosyayı değiştirmeden çalıştırır ve çıktıyı olduğu gibi yazar.
- Teslim yolunun başvuru formu ve fork bağlantısı olduğunu hatırlatır.

## Çalışma prensipleri

- Çerçeve `rules/competition.md` dosyasındadır. Şartname erişilemezse eksik madde tahmin edilmez.
- Betiğin kaynak kodundan çıkarılan sonuç, çalıştırılmış sonuç diye yazılmaz.
- Actions sonucu yoksa "denetim geçti" denmez.
- Referans ortam Ubuntu 22.04 ve `t3-gem-o1-edgeai` 11.0 olarak anılır. Sürümlerin 20 Aralık 2026'ya kadar sabit olduğu depoda yazar.
- Çıkarımın kartta ve internetsiz yapılması yarışma kuralı olarak kalır. Seçilen model 320×320 YOLO'dur. Aktarım ONNX ve TIDL'dir. Kartta koşulmamış aktarım uyumlu diye yazılmaz.
- Malzeme, milimetre limiti ve veri örneği uydurulmaz.
