# Yarışma çerçevesi

Bu belge yarışma çerçevesini toplar. Ürün kararı V1.3'tür ve aşağıdaki bölümde durur. Çelişkide şartname geçerlidir.

## Doğrulanan çerçeve

Kaynak önceliği: resmî şartname, sonra `github.com/t3gemstone/challenge-01` içindeki kök `README.md`, `sablon/`, `olcum/` ve değerlendirme gereklilikleri, sonra V1.3. Çelişkide şartname geçerlidir. Şartname metnine erişilemezse madde uydurulmaz.

Şartname: `https://cdn.t3kys.com/media/uploads/2026/12/04/J4bQqry8vLltS0VfSmDe2QBpabTC2WSx.pdf`

Doğrulanan çerçeve ayrıca fork'un kök `README.md`, `olcum/README.md`, `sablon/` ve `https://docs.t3gemstone.org` üzerindeki Edge AI belgelerine dayanır.

- Geliştirme, `t3gemstone/challenge-01` fork'unda ve `takimlar/<takim-adi>/` altında yapılır. Bu takımın klasör adı `dup4-t3-gemstone` şeklindedir.
- Klasör `sablon/` yapısını izler: `README.md`, `LICENSE`, `degerlendir.sh`, isteğe bağlı `kurulum.sh`, `src/`, `model/`, `test-seti/`, `training/`, `requirements.txt`, `apt.txt`, `docs/`.
- Takımlar yalnızca kendi klasörlerinde değişiklik yapar.
- `olcum/kontrol.py` şablon uygunluğunu denetler. Aynı denetim `.github/workflows/takim-kontrolu.yml` ile Python 3.10 üzerinde çalışır. Pull request'te yalnızca değişen takım klasörüne bakılır.
- Jüri ölçümü `olcum/calistir.py` ile yapılır. Kurulumda internet açık olabilir. `degerlendir.sh` internetsiz çalışır ve `sonuc.json` yazar.
- Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) ve `t3-gem-o1-edgeai` 11.0. Depo, bu sürümlerin 20 Aralık 2026'ya kadar değişmeyeceğini yazar.
- Çıkarım kartın üzerindedir. Eğitim kart dışında yapılabilir. Repo dışındaki model dosyası yalnızca HuggingFace veya Kaggle'da durur ve `model/indir.txt` içinde SHA256 ile yazılır.
- README Türkçe yazılır. Lisans, referans repodaki MIT metnidir. Üçüncü taraf lisansları README'de belirtilir.
- Teslim, fork bağlantısı ve demo videosu ile başvuru formundan yapılır. Resmî depoya pull request açmak teslim sayılmaz.
- Depo, form teslimi için 20 Aralık 2026 23.59 tarihini yazar. Aşama tarihlerinin esas kaynağı şartnamedir.

## Takımın eklediği iç belgeler

`AGENTS.md`, `rules/` ve `skills/` yarışma şablonunun zorunlu parçası değildir. Takım klasörünün içinde dururlar ve resmî dosyaların yerine geçmezler. Zorunlu şablon dosyaları silinmez, yerleri değiştirilmez.

## Ürün kararı

V1.3 (13 Aralık 2026) şunları kilitler: tek düzenek, tek kamera, 320×320 YOLO, Colab üzerinde PyTorch ve Ultralytics, OpenCV ve NumPy, O1 üzerinde ONNX, ONNX Runtime ve TIDL, DAMA, ADG, eşit maliyetli BFS, Predict, Detect, Recover, Verify, statik HTML, CSS ve JavaScript, karar noktası Micro F1, A–D protokolü, sıralı oturum testi. İlk teslimde TensorFlow, Keras, TFLite, MobileNet, Next.js, FastAPI ve SQLite yoktur.

Mesaj alanları `docs/DATA_CONTRACT.md`, deney protokolü `docs/EVALUATION_PROTOCOL.md` içindedir. Fiziksel ölçüler reçeteye, ölçülmeden sayı yazılmaz. `examples/` biçim örneğidir. Ölçülmüş montaj diye kullanılmaz. TIDL aktarımı kartta denenene kadar uyumlu diye yazılmaz.

## Denetim

Klasör gönderilmeden önce `python3 olcum/kontrol.py --takim dup4-t3-gemstone` çalıştırılır. Betiğin kendisi takım tarafından değiştirilmez. Sonuç pull request açıklamasına yazılır.
