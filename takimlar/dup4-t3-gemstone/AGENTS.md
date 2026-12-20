# DUP4 T3 GEMSTONE — ortak çalışma belgeleri

Bu dosya, takımın genel hazırlık kurallarını ve becerilerini listeler. Belgeler düz metin olarak durur. Bir düzenleyicinin bu dosyayı kendiliğinden açtığı varsayılmaz. Çalışmaya başlamadan önce ilgili belgeyi açın veya görevi yürüten kişiye açıkça gösterin.

Ürün kararı V1.3'tür (13 Aralık 2026, üç rol). Mesaj alanları [docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md), A–D ölçümü [docs/EVALUATION_PROTOCOL.md](docs/EVALUATION_PROTOCOL.md) içindedir. Bu dosya o kararı yeniden tanımlamaz. Repoda ad-soyad yazılmaz. GitHub kullanıcı adları yarışma README'sine, bilindiğinde işlenir.

## Kilitlenen kapsam

Tek mekanik montaj düzeneği, tek kamera, T3 Gemstone O1. Eğitim Google Colab ve Google Drive üzerinde YOLO, Ultralytics ve PyTorch ile yapılır. Giriş 320×320'tir. Geometri OpenCV ve NumPy ile CPU'da kalır. Çıkarım kartta, bağlantısızdır. Aktarım biçimi ONNX ve ONNX Runtime'dır. Hızlandırıcı yolu TIDL'dir. Kartta bu aktarım henüz denenmedi. Denenmeden uyumlu diye yazılmaz.

Karar döngüsü Predict, Detect, Recover, Verify. Karar motoru DAMA ve ADG'dir. Düzeltme eşit maliyetli BFS ile MCRA'dır. MCRA kodu bu aşamada yoktur. Operatör ekranı statik HTML, CSS ve JavaScript'tir. Ana metrik karar noktası bazlı Micro F1'dir. Bağımsız test sıralı oturumlardır.

İlk teslimde yoktur: TensorFlow, Keras, TFLite, MobileNet, Next.js, FastAPI, SQLite. Ağırlıklı maliyet ve Dijkstra ileri kapsamdadır. Milimetre limiti ölçülmeden reçeteye yazılmaz.

## Roller

| Rol | Dal | Sorumluluk |
|---|---|---|
| Kaptan, sistem entegrasyonu | `feature/system-integration`, `feature/dataset-engineering`, `feature/edge-integration` | Veri sözleşmesi, mimari, MCRA, Recover, Verify, statik ekran, veri seti, fiziksel prototip, mekanik reçete, kamera, O1, TIDL, bilimsel doğrulama, ortak testler, GitHub ve yarışma teslimi |
| Karar motoru | `feature/decision-engine` | DAMA, ADG, Predict, Detect, montaj durumu, mantıksal hata, Decision |
| Görüntü | `feature/ai-vision` | YOLO eğitimi, OpenCV, geometrik ölçüm, ONNX dışa aktarımı, Observation |

## Çalışma sınırı

- Takım dosyaları `takimlar/dup4-t3-gemstone/` içindedir.
- Resmî yarışma dosyaları (`olcum/`, `sablon/`, `.github/`, kök `README.md`) takım işi sırasında değiştirilmez.
- Geliştirme feature branch üzerinde yapılır. `main` üzerinde iş yapılmaz.
- Pull request birleştirmesi kaptanın kontrolündedir.
- Sürüm kontrol platformu GitHub'dır. Üyeler kendi düzenleyicilerini kullanır.
- Google Colab ortak model eğitim ortamıdır. Google Drive veri ve eğitim çıktılarının saklandığı yerdir.
- Kişisel bilgi ve erişim anahtarı paylaşılmaz.

## Kurallar

| Belge | Konu |
|---|---|
| [rules/development.md](rules/development.md) | Günlük geliştirme ve kilitlenen yığın |
| [rules/github.md](rules/github.md) | Dal, pull request, birleştirme |
| [rules/colab.md](rules/colab.md) | Colab ve Drive |
| [rules/security.md](rules/security.md) | Gizli bilgi ve kişisel veri |
| [rules/documentation.md](rules/documentation.md) | Yazılı kayıt |
| [rules/competition.md](rules/competition.md) | Yarışma klasörü ve teslim çerçevesi |

## Beceriler

Her beceri `skills/<ad>/SKILL.md` dosyasındadır. Görev başlamadan önce ilgili dosya okunur.

| Beceri | Ne zaman |
|---|---|
| [skills/project-planning/SKILL.md](skills/project-planning/SKILL.md) | Kilitlenen V1.3 kapsamını yeniden açmadan iş parçalamak |
| [skills/github-workflow/SKILL.md](skills/github-workflow/SKILL.md) | Dal açmak, pull request hazırlamak |
| [skills/code-review/SKILL.md](skills/code-review/SKILL.md) | Değişikliği V1.3 ve yarışma çerçevesine göre okumak |
| [skills/colab-management/SKILL.md](skills/colab-management/SKILL.md) | Notebook ve Drive düzenini korumak |
| [skills/documentation/SKILL.md](skills/documentation/SKILL.md) | Türkçe ve izlenebilir belge yazmak |
| [skills/competition-compliance/SKILL.md](skills/competition-compliance/SKILL.md) | Takım klasörünü yarışma çerçevesine göre kontrol etmek |
| [skills/security/SKILL.md](skills/security/SKILL.md) | Paylaşılacak içeriği gizli bilgi açısından taramak |

## Doğrulanmış bilgi ve öneri

Doğrulanmış bilgi, bu depoda veya yarışmanın resmî belgesinde görülmüş olana dayanır. V1.3 ile kilitlenen teknoloji kesin cümledir. Kartta çalıştırılmamış aktarım, uyumlu diye yazılmaz. Çelişkide şartname geçerlidir; depo bunu kök `README.md` içinde belirtir.

## Bu belgelerin bilinçli olarak kapsamadığı işler

Hata kodları, mesaj alanları ve A–D protokolü `docs/DATA_CONTRACT.md` ile `docs/EVALUATION_PROTOCOL.md` içindedir. Bu dosya onları tekrar etmez.
