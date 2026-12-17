# KulakNöbet — T3-GEM-O1 üzerinde akustik drone tespiti

USB mikrofonla sürekli dinleyen, 0,96 saniyelik ses pencerelerini kart üzerindeki C7x/MMA hızlandırıcısında çalışan
bir CNN ile "drone / arka plan" olarak sınıflandıran ve drone duyduğunda alarm veren, tamamen çevrimdışı bir sistem.

> **Durum (17 Aralık):** model eğitildi, TIDL'ye derlendi ve PC'de TIDL emülasyonuyla doğrulandı. Kart üzerindeki
> ölçümler (gecikme, FPS, TIDL hızlanması), kendi salon kayıtlarımız, düzenek fotoğrafı ve demo videosu kart
> geldiğinde eklenecek. Kısa teknik rapor: [docs/teknik_rapor.md](docs/teknik_rapor.md).

## Problem ve kullanım senaryosu

Küçük dronelar havalimanı, cezaevi, enerji tesisi ve kalabalık etkinlikler için güvenlik riski oluşturuyor. Radar ve
RF tarayıcılar pahalıdır; RF tabanlı yöntemler otonom uçan dronelarda işe yaramaz. Pervane ve motorların ürettiği
karakteristik ses, ucuz bir mikrofonla yakalanabilen bir "ilk uyarı" katmanı sağlar.

Uçta (kart üzerinde) çalışmanın gerekçesi:
- **7/24 ve saniye altı karar:** her 0,25 saniyede bir karar; ağ gecikmesi ve bağlantı kopması yok.
- **Gizlilik:** ses yalnızca RAM'de işlenir, hiçbir zaman diske yazılmaz ya da dışarı gönderilmez.
- **Bağlantısız çalışma:** kırsal ve sınır bölgelerinde internet gerekmez; düşük güçle çalışır.

Kapsam (dürüst): sistem radarın yerini almaz; ucuz, dağıtılabilir bir erken uyarı sensörüdür.

## Donanım düzeneği

- **Kart:** T3-GEM-O1 (TI AM67A; 4× Cortex-A53, 2× C7x DSP + MMA).
- **Mikrofon:** Boya BY-LM40, tek, çok yönlü (omni) USB mikrofon; USB Audio Class (ALSA ile tak-çalıştır),
  AGC/gürültü bastırma kapalı, kazanç bütün kayıtlarda sabit.
- **Alarm çıkışı:** 40 pinli başlıktaki GPIO'ya bağlı LED/buzzer (pin numarası kart testlerinden sonra yazılacak) ve
  ekranda canlı gösterge.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: ek paket yok (requirements.txt ve apt.txt boş). Model dosyaları (model.onnx + TIDL
# artefaktları, ~5 MB) repoda model/ klasöründedir; indirme gerekmez.
pip install -r takimlar/kulaknobet/requirements.txt

# Uygulamayı çalıştırma (canlı mikrofon -> alarm); root olarak ve Edge AI ortamı yüklenmiş olmalı
sudo su
source /opt/t3-edgeai-env
cd takimlar/kulaknobet && python3 src/canli.py

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim kulaknobet
```

Not: elle yapılan denemelerde `sudo python3 ...` kullanmayın; ortam değişkenleri silinir ve model sessizce CPU'da
çalışır. Önce `sudo su`, sonra `source /opt/t3-edgeai-env`.

## Model

- **Mimari:** düz CNN — 4 aşama × [Conv3×3-BN-ReLU]×2 (32/64/128/256 kanal), her aşamadan sonra MaxPool 2×2,
  ardından GlobalAveragePool ve Gemm (2 çıkış). ~1,17 M parametre, ~0,31 GMAC. Giriş 1×1×96×64 (96 zaman karesi ×
  64 mel bandı).
- **Model biçimi:** ONNX (opset 13, statik giriş) + TIDL INT8 derlenmiş artefaktlar.
- **Model dosyaları:** repoda, `model/` klasöründe (`model.onnx`, `tidl_artifacts/`, `SHA256SUMS`).
- **Görev türü:** ikili ses sınıflandırma (`arka_plan` / `drone`), 0,96 s pencereler, 0,25 s adımla.
- **Başarım metriği ve gerekçesi:** `f1_drone_0p96s_pencere` — drone sınıfı için pencere düzeyinde F1. Gerçek
  hayatta drone nadir görülür; doğruluk (accuracy) bu dengesizlikte yanıltıcıdır. F1, kaçırılan droneları (güvenlik
  açığı) ve yanlış alarmları (operatör yorgunluğu) birlikte cezalandırır ve sahada kullanılan eşikle aynı eşikte
  hesaplanır. Ek olarak dengeli doğruluk (ITU ARIS ve DJI Flip makaleleriyle karşılaştırma için), ROC/PR-AUC, olay
  tespit oranı, saat başı yanlış alarm ve tespit gecikmesi `ek_metrikler` içinde raporlanır.
- **Eğitim verisi:** ITU ARIS Lab. Acoustic Drone Dataset (CC BY 4.0; 35 drone aralığı + 1.000 arka plan parçası,
  resmî `split_interval_disjoint` bölümlemesi), 16 kanallı DJI Flip veri seti (CC BY 4.0; kayıt bazında bölümleme,
  kayıt başına 2 kanal), FSD50K'nın yalnızca CC0/CC-BY lisanslı, konuşma ve müzik içermeyen zor negatifleri
  (yalnızca eğitim). Kendi kayıtlarımız (kapalı salonda DJI Mini 5 Pro uçuşları, uçuş öncesi/sonrası drone kapalı
  salon sesi) şu anki modelin eğitiminde **kullanılmadı**; yalnızca eşik kalibrasyonu ve ayrı tutulan test için
  planlanmıştır. Tüm ses 16 kHz monoya çevrilir; her örnek tam 15.360 örnektir ve hiçbir sınıf tek taraflı sıfırla
  doldurulmaz. Bölümleme kayıt/grup bazındadır (aynı kayıt iki bölüme düşmez).

  | Kaynak | Eğitim drone / arka plan | Doğrulama drone / arka plan | Test drone / arka plan |
  |---|---|---|---|
  | ITU ARIS | 16 aralık 0,44 sa / 700 parça 0,19 sa | 9 aralık 0,10 sa / 150 parça | 10 aralık 0,10 sa / 150 parça |
  | DJI Flip (2 kanal) | 280 klip 7,45 sa / 128 klip 2,74 sa | 60 klip 1,60 sa / 8 klip 0,37 sa | 60 klip 1,62 sa / 10 klip 0,66 sa |
  | FSD50K (CC0/CC-BY) | — / 5.776 klip 18,7 sa | — / 674 klip 2,5 sa | — |

  Etiketleme biçimi: klip düzeyinde `drone` / `arka_plan` (ITU ARIS: elle işaretlenmiş drone aralıkları; DJI Flip:
  veri setinin `design_scope` üst verisi; FSD50K: etiket listesinde drone/uçak/motor olmayan klipler).
- **Test verisi:** `test-seti/` — şu an **yalnızca ITU ARIS** test bölümünden (eğitim ve doğrulamada kullanılmayan
  aralıklar) 0,96 s pencereler
  (`ornekler/<sinif>/*.wav`, 16 kHz mono 16 bit) ve olay düzeyi değerlendirme için sürekli klipler (`surekli/`).
  Biçim `test-seti/README.md`, kaynak ve lisanslar `test-seti/atif.md` ve `test-seti/kaynaklar.csv` içinde.
- **Eğitim süreci:** Google Colab (GPU), PyTorch; AdamW, kosinüs öğrenme oranı, sınıf dengeli örnekleme; SNR
  karıştırma (−10…+20 dB), ±12 dB kazanç, rastgele EQ, sentetik oda yankısı, SpecAugment, mixup. Model seçimi
  doğrulama kümesinde sabit yanlış alarm bütçesinde F1 ile; eşik doğrulamada sabitlenir (`src/esik.json`), test
  setinde ayarlanmaz. Betikler: `training/`.
- **Hızlandırıcıya derleme:** TI **edgeai-tidl-tools 11_00_06_00** (`SOC=am67a`,
  `c7x_firmware_version 11_00_00_00`), INT8, 200 gerçek kalibrasyon penceresi; betik `training/derle.py`.
  FP32 ile INT8 karşılaştırması `training/tidl_karsilastir.py` (F1 farkı ≤ 2 puan, logit kosinüs ≥ 0,99).
- **Hızlandırıcıda / CPU'da çalışan kısım:** CNN'in tamamı (tüm Conv, BatchNorm (katlanmış), ReLU, MaxPool,
  GlobalAveragePool ve Gemm düğümleri) tek bir TIDL alt grafiği olarak C7x/MMA üzerinde çalışır. Derleme günlüğü:
  `Final number of subgraphs created are : 1, - Offloaded Nodes - 23, Total Nodes - 23`. CPU'da (Cortex-A53) kalanlar: ses
  yakalama, 16 kHz'e yeniden örnekleme, log-mel öznitelikleri (NumPy), softmax ve alarm mantığı.
- **Hazır model kullanıldıysa:** kart üzerinde hazır model kullanılmaz; model sıfırdan eğitilmiştir.

## Sonuçlar

Model `kn-20261216203751-s1234-a1`. Kart henüz elimizde olmadığı için aşağıdaki doğruluk sayıları PC'de ölçüldü
(INT8 için TI'nin TIDL host emülasyonu); kart üzerindeki gecikme/FPS/TIDL hızlanması `training/kart_kontrol.sh` ile
ölçülüp buraya yazılacak. Eşik doğrulama kümesinde sabitlendi (`src/esik.json`, t_on 0,659); test kümelerinde
ayarlanmadı.

**Jüri test seti** (`test-seti/`: 190 pencere + 3 sürekli klip, yalnızca ITU ARIS; INT8, TIDL emülasyonu):

| | Değer |
|---|---|
| f1_drone_0p96s_pencere | **0,989** |
| Kesinlik / duyarlılık / dengeli doğruluk | 1,000 / 0,978 / 0,989 |
| Olay tespiti (sürekli klipler) | 3/3, yanlış alarm 0, ortalama tespit gecikmesi 1,36 s |
| FPS, gecikme ortalama / p95 (kart) | kart gelince ölçülecek |

**Kaynağa göre test sonuçları** (eğitim betiğinin test bölümü, kayıt bazında ayrılmış, FP32):

| Kaynak | Pencere (drone / arka plan) | F1 | Duyarlılık | Dengeli doğruluk | Arka planda yanlış pozitif |
|---|---|---|---|---|---|
| ITU ARIS | 177 / 150 | 0,991 | 0,983 (174/177) | 0,992 | %0 (0/150) |
| DJI Flip | 1.200 / 200 | 0,878 | 0,803 (964/1.200) | 0,824 | **%15,5 (31/200; %95 GA %11–21)** |

Dürüst değerlendirme: jüri test seti şu an yalnızca en kolay kaynaktan (ITU ARIS) geliyor; asıl zorluk başka bir
mekân ve mikrofona genellemedir. DJI Flip'te hedefimiz pencere başına en fazla %2 yanlış pozitifti; gerçekleşen
%15,5. Eşik yalnızca 4 DJI doğrulama arka plan kaydında belirlendi ve yeni kayıtlara genellenmedi (doğrulamada %1,9).
Yanlış pozitifler kayıtlara eşit dağılmıyor: kampüs kapısı kaydı 5/120 (%4), iki tarihsiz oturum 18/40 ve 8/40.
Bir önceki modelde (full_01) DJI arka planındaki yanlış pozitif %50 idi; spektrogramlarda pervane harmoniği
olmayan trafik/rüzgâr sesleri "drone" sayılıyordu (mekân kısayolu). Kaynak dengeli örnekleme ve kaynağa duyarlı eşik
ile %15,5'e indi; tamamen çözülmedi. Sonraki adım: kendi salonumuzda uçuş öncesi drone kapalı kayıtla eşik
kalibrasyonu, uçuş sonrası kayıtla ayrı tutulmuş yanlış alarm ölçümü (yeniden eğitim yok; ölçüt %2).
Makalelerin bildirdiği dengeli doğruluk (ITU ARIS %99,2, DJI Flip 0,917) farklı değerlendirme kurulumlarıyla
elde edildi; doğrudan karşılaştırılamaz, ancak DJI Flip'te bu referansın altındayız.

**FP32 ↔ INT8** (ITU ARIS test bölümü, 501 pencere): F1 0,9957 / 0,9943 (fark 0,14 puan), logit kosinüs ortalama
0,9965 (en düşük 0,989), karar uyumu %99,8.

**Henüz ölçülmeyenler:** kart üzerinde TIDL ve yalnız CPU gecikmesi; kendi salon kayıtlarımızda yanlış alarm ve
mesafeye göre tespit oranı; farklı bir mekânda (eğitimde kullanılmayan salon) sıfır atış başarımı.

**Sınırlılıklar:** tek drone modeliyle kendi uçuşlarımız (DJI Mini 5 Pro, kapalı salon); kentsel gürültüde menzil
sınırlı; trafik/rüzgâr gibi geniş bantlı seslerde yanlış alarm riski (DJI Flip sonucu).

## Demo videosu

Video çekimden sonra eklenecek: eğitimde hiç kullanılmayan kapalı bir salonda tek parça, kurgusuz çekim; kart,
mikrofon ve alarm görünür; ağ kapalı; saç kurutma makinesi, elektrikli süpürge, fan gibi zor negatiflerde alarm
yok; drone yaklaşınca alarm, uzaklaşınca alarmın kapanması.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

- **Claude:** planlama, veri seti ve lisans araştırması, risk değerlendirmesi.
- **Claude Code:** kodlama (öznitelik çıkarımı, eğitim, derleme ve değerlendirme betikleri), testler ve belgeler.
Tüm kararlar ve sonuçlar takım tarafından gözden geçirilmiştir.

## Takım ve lisans

- **Takım:** KulakNöbet
- **Takım Kaptanı:** MusaabAlt
- **Üyeler:** MusaabAlt (diğer üyelerin GitHub kullanıcı adları eklenecek)
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - ITU ARIS Lab. Acoustic Drone Dataset — Muhacıroğlu ve Akgül, Zenodo 10.5281/zenodo.22682339, CC BY 4.0
    (eğitim + test).
  - A 16-Channel Acoustic Dataset for Passive Ground-Based Monitoring of Small Drones (DJI Flip) — Wang, Chen, Chen
    ve Liu, Zenodo 10.5281/zenodo.23613504, CC BY 4.0 (eğitim + test).
  - FSD50K — Fonseca vd., Zenodo 10.5281/zenodo.4060432; yalnızca CC0/CC-BY klipler, yalnızca eğitim.
  - TI edgeai-tidl-tools 11_00_06_00 (BSD-3-Clause), ONNX Runtime (MIT), NumPy (BSD-3-Clause),
    PyTorch (BSD-3-Clause, yalnızca eğitimde).
