# Geliştirme kuralları

## Amaç

Takım üyelerinin aynı çalışma düzenini kullanması. Kilitlenen yığın V1.3'tür. Ayrıntı `AGENTS.md` ve `docs/DATA_CONTRACT.md` içindedir.

## Düzenleyici

Üyeler kendi düzenleyicilerini kullanır. Ortak belgeler `AGENTS.md`, `rules/` ve `skills/` altındaki düz Markdown dosyalarıdır. Bir düzenleyicinin bu dosyaları kendiliğinden yüklediği varsayılmaz. Göreve başlamadan önce ilgili dosya okunur.

## Nerede çalışılır

- Değişiklik `takimlar/dup4-t3-gemstone/` içinde kalır.
- `olcum/`, `sablon/`, `.github/` ve kök dosyalar takım işiyle değiştirilmez.
- Mevcut yerel denemeler ve kayıt dışı dosyalar, ayrı bir karar olmadan silinmez.
- Feature branch kullanılır. Ayrıntı `rules/github.md` içindedir.

## Kilitlenen yığın

- Eğitim: Google Colab, PyTorch, Ultralytics, YOLO. Giriş 320×320.
- Görüntü ve geometri: OpenCV, NumPy. Boşluk ölçümü kart CPU'sunda kalır.
- Aktarım: ONNX, ONNX Runtime, TIDL. Çıkarım T3 Gemstone O1 üzerinde ve bağlantısızdır.
- Karar: DAMA, ADG, Predict, Detect. Düzeltme: eşit maliyetli BFS ile MCRA, Recover, Verify.
- Ekran: statik HTML, CSS ve JavaScript.
- Ölçü: karar noktası bazlı Micro F1. Test verisi sıralı oturumdur.

İlk teslim yığınına TensorFlow, Keras, TFLite, MobileNet, Next.js, FastAPI ve SQLite girmez. Milimetre limiti ölçülmeden yazılmaz. MCRA bu kural dosyasının içinde kodlanmaz.

## Nasıl ilerlenir

- V1.3 ile kilitlenen bir seçim yeniden toplantı konusu yapılmaz.
- Kilitlenmemiş bir ayrıntı, belgede ve kodda kesinmiş gibi yazılmaz. YOLO paket sürümü ve kartta TIDL koşusu bu ayrıntılardandır. Kartta denenmemiş aktarım uyumlu diye yazılmaz.
- Yeni bağımlılık, ihtiyaç somutlaşmadan eklenmez. Sürüm, yarışma şablonunun istediği biçimde sabitlenir: Python paketinde `paket==sürüm`, sistem paketinde `paket=sürüm`.
- Eğitim ve araç betikleri, referans denetimin kullandığı Python 3.10 ile de çalışacak sözdiziminde yazılır. GitHub Actions takım denetimini Python 3.10 ile kurar.
- Ayrı bir test çerçevesi kurulmaz. Yarışmanın ölçüm girişi takım klasöründeki `degerlendir.sh` betiğidir. Sözleşme testi `tests/test_contracts.py` iç belgedir. Jüri ölçümünün yerine geçmez.
- Üretilen önbellek ve ölçüm çıktısı commit edilmez. Deponun kök `.gitignore` dosyası `__pycache__/` ve `sonuclar/` yollarını zaten yok sayar.

## İnceleme

Değişiklik pull request ile görünür olur. Birleştirme kaptanın kontrolündedir. İnceleme ölçütü `skills/code-review/SKILL.md` dosyasındadır.
