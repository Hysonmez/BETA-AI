# training/

Eğitim, ONNX'e dışa aktarma ve TIDL derleme betikleri. **Bu klasördeki betikler x86 bilgisayarda (PC) çalışır**, kartta çalışmaz. Kartta çalışan kod `src/` altındadır. Hafıza, puanlama ve AUROC için PC de kartla aynı kodu (`src/gosterogret`) kullanır; böylece PC'de ölçülen ile kartta çalışan mantık aynı koddur.

## Dosyalar

| Dosya | Ne yapar |
|---|---|
| `setup_pc.sh` | İki sanal ortam kurar: `venv-train` (torch) ve `venv-tidl` (edgeai-tidl-tools 11_00_06_00) |
| `prepare_data.py` | VisA'yı indirir, kategoriye göre ayırır, `data/splits.json` yazar |
| `models.py` | Öğrenci (ResNet18 + başlık), öğretmen (WideResNet50-2), taban çizgisi A |
| `train_distill.py` | Öğretmenin 128 boyuta indirilmiş (`--target random` ya da `pca`) yama özniteliklerini öğrenciye damıtır. Denendi, gönderilmedi; aşağıya bakın |
| `eval_fewshot_pc.py` | Ayrılmış kategorilerde az örnekli AUROC (K = 5, 10, 20); öznitelik kaynağı seçilebilir |
| `export_onnx.py` | Ağı sabit biçimli ONNX'e aktarır (`--ckpt`, `--untrained`, `--baseline`, `--teacher`), PyTorch ile farkı yazdırır |
| `compile_tidl.py` | ONNX'i AM67A hızlandırıcısı için derler (alt süreçte; `--skip-compile` yalnız denetler), `model/` klasörünü yazar |
| `make_smoke_model.py` | Rastgele ağırlıklı yer tutucu ağ (yalnızca boru hattı denemesi) |
| `tests/test_core.py` | `src/gosterogret` birim testleri (kartta da çalışır) |

## Sırayla yapılacaklar

Komutlar takım klasöründen (`takimlar/ktu-uzay-turkuaz/`) çalıştırılır.

```bash
# 0. Kurulum (bir kez)
bash training/setup_pc.sh

# 1. Boru hattı denemesi (Faz 1): EĞİTİLMEMİŞ öğrenciyi aktar ve derle, model/'i karta gönder
source ~/gosterogret/venv-train/bin/activate
python3 training/export_onnx.py --untrained --out build/student.onnx
python3 training/prepare_data.py --data-dir data          # kalibrasyon görüntüleri için de gerekli
deactivate
source ~/gosterogret/tidl_env.sh                           # venv-tidl + TIDL_TOOLS_PATH + LD_LIBRARY_PATH
python3 training/compile_tidl.py --onnx build/student.onnx --splits data/splits.json --version untrained-0
#   beklenen: tek alt graf (subgraph_0), ilk 4 bayt 29042520, "RESULT: OK"

# 2. Taban çizgisi A ve hafıza politikaları (Faz 2)
source ~/gosterogret/venv-train/bin/activate
python3 training/tests/test_core.py
python3 training/eval_fewshot_pc.py --features torch-resnet18 --policies all,random,novelty,coreset --json runs/baseline_a.json

# 3. Damıtma (Faz 3); ilk epoch süresini not edin
python3 training/train_distill.py --splits data/splits.json --out runs/distill
python3 training/eval_fewshot_pc.py --features torch-student --ckpt runs/distill/best.pt --policies all,random,novelty --json runs/student.json

# 4. Gönderilen ağ (Y8, 11 Aralık): eğitimsiz WideResNet50-2 + sabit rastgele izdüşüm
python3 training/eval_fewshot_pc.py --features torch-teacher --teacher-proj random --policies novelty
python3 training/export_onnx.py --teacher --out build/teacher_rand.onnx
source ~/gosterogret/tidl_env.sh
python3 training/compile_tidl.py --onnx build/teacher_rand.onnx --splits data/splits.json --version wrn50-rand128
#   gönderilen 320 giriş (14 Aralık): export_onnx.py --teacher --input-size 320, compile_tidl.py --version teacher-rand-320
python3 training/eval_fewshot_pc.py --features onnx-tidl --json runs/teacher_onnx_tidl.json   # INT8 emülasyonu

# 5. Kartta gerçek hızlandırıcıyla kalite (kartta, sudo)
sudo python3 training/eval_fewshot_pc.py --features board-tidl --model model --splits data/splits.json \
    --visa-root data/visa_holdout --policies all,random,novelty,coreset --json runs/board_policies.json
```

`model/` klasörünü commit edip karta gönderin. `build/`, `data/` ve `runs/` repoya girmez.

## Veri ayrımı

- Eğitim verisi: VisA (CC BY 4.0), yalnızca **sağlam** görüntüler. Kaynak: `github.com/amazon-science/spot-diff`.
- Ayırma kategoriye göredir. Varsayılan olarak ayrılan 3 kategori (yalnızca doğrulama): `candle`, `cashew`, `pcb4`.
- `test-seti/` ürünlerine benzeyen kategoriler `--exclude` ile tamamen çıkarılır. Test setinde baskılı devre kartı ya da konnektör varsa `--exclude pcb1,pcb2,pcb3 --holdout candle,cashew,pcb4` kullanın.
- Kalibrasyon görüntüleri yalnızca eğitim listesinden seçilir; test ürünleri kalibrasyonda kullanılmaz.

## Sonuçlar

Ayrılmış kategoriler (candle, cashew, pcb4) üzerinde görüntü düzeyinde AUROC, 10 sağlam örnekle (ortalama):

| Öznitelik kaynağı | AUROC@10 | Not |
|---|---|---|
| Taban çizgisi A: ImageNet ResNet18 + rastgele izdüşüm (float) | 0,913 | INT8'de 0,894 (candle 0,858) |
| Damıtılmış ResNet18 öğrenci, 5 denemenin en iyisi | 0,899 | A'yı geçemedi |
| Öğretmen (WideResNet50-2) + PCA-128, damıtma hedefinin kendisi | 0,909 | Hedef zaten A'nın altında |
| Öğrenci, rastgele izdüşüm hedefiyle | 0,898 | |
| **Öğretmen + rastgele-128, kartta INT8, novelty** | **0,935** | K=5: 0,928, K=20: 0,944; ağ 28,3 ms |

**Neden damıtılmış öğrenci gönderilmedi:** PCA en yüksek varyanslı 128 yönü tutar ve düşük varyanslı yönleri atar; kusurlar çoğu zaman tam bu yönlerde ayrışır. Bu yüzden damıtma hedefi (öğretmen + PCA-128) bile hazır ResNet18'in altında kaldı. Sabit rastgele izdüşüm, uzaklıkları her yönde yaklaşık korur (Johnson-Lindenstrauss); en yakın komşu araması için gereken budur. Öğrenciyi bu hedefe damıtmak da A'yı geçmedi (0,898). Hızlandırıcı WideResNet50-2'yi görüntü başına 28 ms'de çalıştırdığı için küçük bir öğrenciye gerek kalmadı; bu yüzden eğitimsiz öğretmen + rastgele izdüşüm gönderildi.

**Derleme:** edgeai-tidl-tools 11_00_06_00, INT8, 20 kalibrasyon görüntüsü (yalnız eğitim listesinden). 103 ONNX düğümünün 102'si tek alt grafta C7x/MMA'da (`allowedNode.txt`); `subgraph_0_tidl_net.bin` ilk 4 bayt `29042520`. `--output-16bit` TI derleyicisini çökerttiği için kullanılmadı.

**Giriş boyutu (14 Aralık, PC, float, novelty).** Karar ayrılmış VisA kategorilerinde verildi; test seti yalnızca rapor için ölçüldü:

| Giriş | AUROC K=5 / 10 / 20 (hafıza 4096) | K=10 kategori başına | Sınırsız hafıza | Test seti K=10 (rapor) |
|---|---|---|---|---|
| 256 | 0,932 / 0,941 / 0,945 | candle 0,938, cashew 0,960, pcb4 0,926 | 0,932 / 0,942 / 0,958 | 0,832 |
| **320** (seçilen) | **0,949 / 0,952 / 0,961** | candle 0,947, cashew 0,965, pcb4 0,943 | 0,950 / 0,954 / 0,967 | 0,849 |
| 384 | 0,946 / 0,952 / 0,957 | candle 0,955, cashew 0,959, pcb4 0,943 | 0,949 / 0,958 / 0,967 | 0,842 |

320 ile 384 hafıza 4096'da eşit (0,9517 / 0,9520); 320 daha hızlı olduğu için seçildi. Kartta INT8, 320 (resmi `calistir.py` ölçümü): ağ 43 ms, hafıza araması 122 ms (1600 yama), uçtan uca 5,7 FPS.

**Referans artırma denendi, kullanılmadı** (`eval_augment_pc.py`, giriş 256, VisA). Amaç rastgele yönlü ürünlerdi (MVTec vida). Hafıza 4096 ile sınırlıyken artırılmış kopyalar özgün yamaları dışarı itiyor ve sonuç çöküyor (K=10: yok 0,941, rot90 0,703, rot45 0,629, ayna 0,891). Adil karşılaştırma için sınırsız hafızada: yok 0,932 / 0,942 / 0,958, rot90 0,931 / 0,940 / 0,957, ayna 0,928 / 0,936 / 0,955. Hafıza rot90'da ~3,5, aynada ~2,7 kat büyüyor, arama o kadar yavaşlıyor; test setinde vida rot90 ile 0,539 → 0,466'ya düştü. Hafızayı 2048'e indirmek de ~0,010 kaybettiriyor; 4096 kaldı.

**Hafıza politikası: `novelty`** (11 Aralık). Öğretmen ağıyla AUROC@10: novelty 0,940, PatchCore'un açgözlü coreset seçimi 0,939; fark yok denecek kadar küçük, ama coreset kurulumu kartta çok yavaş (yer tutucu ağla 10 görüntüde ~60 sn). Novelty öğretme sırasında artımlı çalışır: her görüntü yalnızca hafızadakilere uzak yamaları ekler, böylece öğretme adımı bir denetleme kadar sürer ve "kaç yeni yama eklendi" sayısı operatöre yeterince örnek gösterildiğini söyler.

**Kartta, hızlandırıcıda INT8 (11 Aralık, `runs/board_policies.json`)**: ayrılmış kategorilerde ortalama AUROC ve hafızayı kurma süresi (K=10):

| Politika | K=5 | K=10 | K=20 | Kurulum, K=10 | Kurulum, K=20 |
|---|---|---|---|---|---|
| all (hepsi, 4096'yı aşınca rastgele seyreltme) | 0,926 | 0,926 | 0,929 | 0,06 sn | 0,15 sn |
| random (görüntü başına sabit rastgele alt küme) | 0,915 | 0,917 | 0,946 | 0,02 sn | 0,07 sn |
| **novelty** | **0,928** | **0,935** | 0,944 | 0,77 sn | 2,3 sn |
| coreset (PatchCore açgözlü seçim) | 0,925 | 0,935 | **0,952** | 65 sn | 125 sn |

Kategori başına, novelty K=10: candle 0,926, cashew 0,957, pcb4 0,923.

Novelty K=5'te en iyi, K=10'da coreset'le eşit (0,9351 / 0,9354). Coreset yalnızca K=20'de 0,008 önde, ama kurulumu 50-80 kat yavaş: canlı demoda operatör "Bitir"e bastıktan sonra 1-2 dakika beklerdi. Bu yüzden novelty seçildi. Çalışma günlüğü: `Final number of subgraphs created are : 1, - Offloaded Nodes - 102, Total Nodes - 102`.
