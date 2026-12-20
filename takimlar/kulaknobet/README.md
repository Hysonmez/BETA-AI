# KulakNöbet — T3-GEM-O1 üzerinde akustik drone tespiti

**Takım: ATI-GEM · Proje: KulakNöbet** · Demo videosu: https://youtu.be/Ki8L0yUZsTA

USB mikrofonla sürekli dinleyen, 0,96 saniyelik ses pencerelerini kart üzerindeki C7x/MMA hızlandırıcısında çalışan
bir CNN ile "drone / arka plan" olarak sınıflandıran ve drone duyduğunda alarm veren, tamamen çevrimdışı bir sistem.

> **Durum (20 Aralık):** kurulu model `stage2b_01` (iki aşama: kamuya açık veri + kendi iki cihazlı salon
> kayıtlarımız), TIDL'ye derlendi, PC'de TIDL emülasyonuyla ve **kartta canlı** çalıştırıldı (tamamen TIDL C7x,
> karar başına ~30 ms, 0 xrun). 20 Aralık'ta denenen 3. aşama (oda arka planları) test setinde gerilediği için
> kurulmadı (bkz. "Sonuçlar"). Kısa teknik rapor: [docs/teknik_rapor.md](docs/teknik_rapor.md).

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
- **Mikrofon:** demo mikrofonu Hollyland Lark M2 (USB-C alıcı, tek verici; gürültü engelleme **kapalı** = sabit
  mavi LED, kazanç sabit; USB Audio Class, ALSA ile tak-çalıştır). Her zaman açık gürültü bastırması olan bir
  mikrofon (K9) drone'un sabit uğultusunu silebileceği için kullanılmadı. Drone kayıtlarımız aynı anda iki cihazla
  alındı: DJI kablosuz mikrofon (gürültü engelleme kapalı) ve iPhone 14 Pro (Sesli Notlar, Kayıpsız, Mono, "Kaydı
  İyileştir" kapalı); **model Lark mikrofonunu eğitimde hiç duymadı.** Amaç modelin belirli bir mikrofona bağlı
  olmaması (aşağıda "Mikrofondan bağımsızlık").
- **Alarm çıkışı:** 40 pinli başlıktaki GPIO'ya bağlı LED/buzzer (pin numarası kart testlerinden sonra yazılacak) ve
  ekranda canlı gösterge.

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

# Demo ekranı: aynı işlem hattı, tam ekran tarayıcıda (yalnızca 127.0.0.1; sayfaya ses değil sayılar gider)
python3 src/canli_ekran.py                    # sonra masaüstünde: firefox --kiosk http://127.0.0.1:8765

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
  (yalnızca eğitim). **2. aşamada** kendi kayıtlarımız eklendi (aşağıdaki veri kartı): boş bir kapalı salonda
  (`icsalon`) DJI Mini 5 Pro uçuşları ve drone kapalı salon sesi, iki cihazla aynı anda. Açık hava oturumumuz
  (`acikhava`) **yalnızca test** içindir; eğitimde ve eşik seçiminde hiç kullanılmadı. Tüm ses 16 kHz monoya
  çevrilir; her örnek tam 15.360 örnektir ve hiçbir sınıf tek taraflı sıfırla doldurulmaz. Bölümleme kayıt/grup
  bazındadır (aynı kayıt iki bölüme düşmez).

  | Kaynak | Eğitim drone / arka plan | Doğrulama drone / arka plan | Test drone / arka plan |
  |---|---|---|---|
  | ITU ARIS | 16 aralık 0,44 sa / 700 parça 0,19 sa | 9 aralık 0,10 sa / 150 parça | 10 aralık 0,10 sa / 150 parça |
  | DJI Flip (2 kanal) | 280 klip 7,45 sa / 128 klip 2,74 sa | 60 klip 1,60 sa / 8 klip 0,37 sa | 60 klip 1,62 sa / 10 klip 0,66 sa |
  | FSD50K (CC0/CC-BY) | — / 5.776 klip 18,7 sa | — / 674 klip 2,5 sa | — |
  | Kendi kaydımız `icsalon` (DJI mik.) | 16,9 dk / 6,9 dk | 4,3 dk / 1,8 dk | — |
  | Kendi kaydımız `icsalon` (iPhone) | 16,9 dk / 6,9 dk | 4,3 dk / 1,8 dk | — |
  | Kendi kaydımız `acikhava` (DJI mik.) | — | — | 2,3 dk / 4,4 dk |
  | Kendi kaydımız `acikhava` (iPhone) | — | — | 1,3 dk / 4,4 dk |

  **Kendi verimizin kartı (18.12.2026).** Drone: DJI Mini 5 Pro (tek model). Cihazlar: DJI kablosuz mikrofon
  (gürültü engelleme kapalı; 48 kHz, 32 bit kayan nokta WAV) ve iPhone 14 Pro Sesli Notlar (48 kHz mono; ikinci ve
  üçüncü oturum ALAC kayıpsız, **ilk salon oturumu AAC (kayıplı)** kaydedildi). Oturumlar: salon-1 (6,4 dk; drone
  neredeyse bütün kayıt boyunca açık, drone kapalı bölüm yok), salon-2 (30,7 dk; uçuş, ~9 dk drone kapalı, uçuş),
  açık hava (15,6 dk; uçuşlar ve bilerek drone kapalı kaydedilmiş boş mekân). Uçuş içeriği: farklı mesafelerde
  (~2 m yükseklik) havada asılı kalma, yaklaşma/uzaklaşma, yandan geçiş, yukarı/aşağı, rastgele hareket. Ham dosyalar
  değiştirilmedi; iki cihaz çapraz korelasyonla hizalandı (fark −24,80 / +6,63 / −15,00 s, saat kayması 12–15 ppm).
  **Etiketleme modelle yapılmadı:** fiziksel ipucu = pervane harmonik tarağının gücü (f0 ≈ 180–220 Hz,
  `training/etiket/`); bir an yalnızca **iki cihaz da** aynı şeyi gösteriyorsa etiketlendi (salonda anlaşmazlık
  0 dk); konuşma (Silero VAD, herhangi bir cihazda) ve belirsiz bölümler atıldı; her geçişin ve atılan bölümün
  ±3 s çevresi atıldı. Açık hava bantları iki spektrogramdan elle belirlendi ve kaydı alan kişi tarafından
  doğrulandı; iPhone'da 366–432 s yakın alan gürültüsü (tutma/drone çok yakın) olduğu için yalnızca iPhone için
  atıldı; 0–255 s (drone büyük olasılıkla uzakta, kesin değil) atıldı, yalnızca iki cihazda da tarağın göründüğü
  6 s ayrı bir "uzak menzil / belirsiz" dilim olarak raporlanır (başlık metriğine girmez). Bölümleme: salon
  kayıtları 60 s'lik zaman bloklarına ayrıldı, bir bloğun iki cihazdaki kopyası **her zaman aynı bölümde** (her 5.
  blok doğrulama), açık hava yalnızca test. Lisans: MIT (kendi kaydımız). Özet tablo ve spektrogram yöntemi:
  `training/etiket/`.

  Etiketleme biçimi: klip düzeyinde `drone` / `arka_plan` (ITU ARIS: elle işaretlenmiş drone aralıkları; DJI Flip:
  veri setinin `design_scope` üst verisi; FSD50K: etiket listesinde drone/uçak/motor olmayan klipler).
- **Test verisi:** `test-seti/` — eğitimde ve doğrulamada kullanılmayan kayıtlardan, çakışmayan 0,96 s pencereler
  (`ornekler/<sinif>/*.wav`, 16 kHz mono 16 bit; konuşma yok): ITU ARIS test bölümü 190 (90 drone / 100 arka plan),
  DJI Flip test kayıtları 160 (80/80, kayıt başına tek kanal), kendi açık hava oturumumuz 140 (cihaz başına 35/35;
  iki cihaz aynı anları kaydettiği için DJI çift, iPhone tek sıradaki 0,96 s yuvalarından alındı, böylece iki
  pencere aynı anı içermez). Toplam 490 pencere (%49 drone) + olay düzeyi değerlendirme için 3 sürekli klip
  (`surekli/`, ITU ARIS).
  Biçim `test-seti/README.md`, kaynak ve lisanslar `test-seti/atif.md` ve `test-seti/kaynaklar.csv` içinde.
- **Eğitim süreci:** Google Colab (GPU), PyTorch; iki aşama. 1. aşama (`full_02`): yalnızca kamuya açık veri, 40
  epok. 2. aşama (`stage2b_01`, kuruldu): 1. aşama ağırlıklarından, kendi salon kayıtlarımız eklenerek en fazla 8
  epok (erken durdurma), öğrenme oranı 1e-4. AdamW, kosinüs öğrenme oranı; **kaynak ve cihaz dengeli örnekleme**
  (önce kaynak seçilir; her kendi kaydımız cihaz başına ayrı kaynaktır, kaynak içinde 50/50 drone/arka plan);
  **tekrar (replay):** her yığının %67'si kamuya açık veridir (unutmayı önlemek için). **Gürültü karıştırma:** kendi
  mikrofon pencerelerimizin (drone ve salon arka planı) %60'ı FSD50K / DJI Flip / ITU arka planlarına −10…+20 dB
  SNR ile karıştırılır; böylece "bizim mikrofon + gürültülü ortam" iki etiketle de görülür. Ayrıca ±12 dB kazanç,
  rastgele EQ, mikrofon aktarım işlevi, sentetik oda yankısı, SpecAugment, mixup. İlk 2. aşama denemesi
  (`stage2_02`: 12 epok, öğrenme oranı 3e-4, yığının %55'i kendi verimiz, gürültü karıştırma yok) kamuya açık
  kaynakları kısmen unuttu ve açık havada çok yanlış alarm verdi; karşılaştırma "Sonuçlar"da.
  **Mikrofondan bağımsızlık (yalnızca eğitimde; öznitelikler ve kart üzerindeki grafik değişmedi):**
  Freq-MixStyle (log-mel üzerinde mel bandı başına istatistik karıştırma, p 0,6), daha güçlü sentetik cihaz tepkisi
  artırması (rastgele bant sınırlama, ±10 dB tepe/çentik, eğim, nadiren yumuşak sınırlayıcı; serbest lisanslı bir
  cihaz dürtü yanıtı seti kullanılmadı). Çıkarımda kayan ortalama / kepstral ortalama normalizasyonu bilerek
  **kullanılmadı** (drone'un sabit uğultusunu silebilir ve TIDL doğrulamasını yeniden gerektirir). Model seçimi ve
  eşik yalnızca doğrulama kümesinde: yanlış pozitif bütçesi %2, **her** doğrulama kaynağı (iki salon cihazı dahil)
  ayrı ayrı sağlamalı (`src/esik.json`, t_on 0,617). Epok seçimi: bu eşikte bütün doğrulama drone kaynaklarının
  ortalama duyarlılığı (bir kamu kaynağını unutmak, kendi drone'umuzu kaçırmak kadar cezalandırılır). Test setinde
  hiçbir şey ayarlanmaz. Betikler: `training/`.
- **Hızlandırıcıya derleme:** TI **edgeai-tidl-tools 11_00_06_00** (`SOC=am67a`,
  `c7x_firmware_version 11_00_00_00`), INT8, 200 gerçek kalibrasyon penceresi; betik `training/derle.py`.
  FP32 ile INT8 karşılaştırması `training/tidl_karsilastir.py` (F1 farkı ≤ 2 puan, logit kosinüs ≥ 0,99).
- **Hızlandırıcıda / CPU'da çalışan kısım:** CNN'in tamamı (tüm Conv, BatchNorm (katlanmış), ReLU, MaxPool,
  GlobalAveragePool ve Gemm düğümleri) tek bir TIDL alt grafiği olarak C7x/MMA üzerinde çalışır. Derleme günlüğü:
  `Final number of subgraphs created are : 1, - Offloaded Nodes - 23, Total Nodes - 23`. CPU'da (Cortex-A53) kalanlar: ses
  yakalama, 16 kHz'e yeniden örnekleme, log-mel öznitelikleri (NumPy), softmax ve alarm mantığı.
- **Hazır model kullanıldıysa:** kart üzerinde hazır model kullanılmaz; model sıfırdan eğitilmiştir.

## Sonuçlar

Model `kn-20261219194702-s1234-a2` (2. aşama, `stage2b_01`). Doğruluk sayıları PC'de ölçüldü (INT8 için TI'nin
TIDL host emülasyonu); kart üzerindeki canlı ölçümler aşağıda ("Kartta canlı test"). Eşik yalnızca doğrulama
kümesinde seçildi (`src/esik.json`, t_on 0,617, t_off 0,370, alarm kuralı 4 kararın 3'ü + histerezis); test setinde
ayarlanmadı.

**Metrik seçimi.** Başlık metriği pencere düzeyinde drone sınıfı F1'dir (`f1_drone_0p96s_pencere`): bir uyarı
sensöründe hem kaçan drone (duyarlılık) hem boş yere alarm (kesinlik) önemlidir ve test seti dengeli olduğundan
(%49 drone) F1 anlamlıdır. F1 yanlış alarmları gizleyebildiği için her tabloda arka plan pencerelerinde yanlış
pozitif oranını (YP) ayrıca veriyoruz; sürekli kliplerde olay düzeyi tespit ve saat başı yanlış alarm ölçülür.

**Jüri test seti** (`test-seti/`, 490 pencere; INT8, TIDL emülasyonu, `degerlendir.sh`):

| | Değer |
|---|---|
| f1_drone_0p96s_pencere (**başlık, tüm set**) | **0,832** |
| Kesinlik / duyarlılık / dengeli doğruluk / ROC AUC | 0,852 / 0,813 / 0,838 / 0,917 |
| Arka planda yanlış pozitif (tüm set) | %14 (34/250) |
| Yalnızca ITU ARIS (yayımlanmış temel çalışmayla karşılaştırma için) | F1 0,977, YP %0 |
| Olay tespiti (3 sürekli ITU klibi) | 3/3, yanlış alarm 0, ortalama tespit gecikmesi 1,36 s |
| TIDL etkin / yapılandırma uyumu | evet / evet (`TIDLExecutionProvider`) |
| Kartta canlı (Lark M2, 7 dk) | tamamen TIDL C7x; karar başına ~30 ms; saniyede 4 karar (0,25 s adım); 0 xrun |

**Kaynağa ve cihaza göre, üç model** (aynı 490 pencere; hücre: F1 / duyarlılık / YP). `full_02` = yalnızca kamuya
açık veri (FP32, t_on 0,659); `stage2_02` = ilk 2. aşama denemesi (INT8); `stage2b_01` = kurulu model (INT8):

| Kaynak | Pencere (drone / arka plan) | full_02 ("önce") | stage2_02 | **stage2b_01 (kurulu)** |
|---|---|---|---|---|
| ITU ARIS | 90 / 100 | 0,994 / 0,989 / %0 | 0,960 / 0,922 / %0 | **0,977 / 0,956 / %0** |
| DJI Flip | 80 / 80 | 0,795 / 0,800 / %21 | 0,735 / 0,763 / %31 | **0,750 / 0,713 / %19** |
| Açık hava, DJI mikrofon | 35 / 35 | 0,000 / 0 / %0 | 0,714 / 0,857 / %54 | **0,720 / 0,771 / %37** |
| Açık hava, iPhone | 35 / 35 | 0,000 / 0 / %0 | 0,683 / 0,800 / %54 | **0,758 / 0,714 / %17** |
| **Tümü** | 240 / 250 | 0,746 / 0,637 / %7 | 0,800 / 0,842 / %25 | **0,832 / 0,813 / %14** |

- **"Önce" (sıfır atış):** kamuya açık veriyle eğitilmiş model bizim drone'umuzu (DJI Mini 5 Pro) iki mikrofonda da
  tanımadı: salon ve açık hava uçuşlarında drone olasılığı 0,1–0,3; açık hava test setinde 70 drone penceresinden 0.
- **stage2_02 → stage2b_01:** veri aynı, yalnızca eğitim yöntemi değişti (tekrar, düşük öğrenme oranı, kendi
  mikrofon pencerelerini gerçek gürültüye karıştırma, geniş doğrulamayla epok seçimi). Açık havada yanlış pozitif
  %54 → %37 (DJI) ve %17 (iPhone); ITU ARIS ve DJI Flip kısmen geri kazanıldı; bedeli açık hava duyarlılığının
  0,83'ten 0,74'e düşmesi.
- **Kapalı → açık hava:** salon doğrulamasında (iki cihaz) duyarlılık 1,00 ve YP %0, açık havada duyarlılık
  0,71–0,77 ve YP %17–37. Salon doğrulaması aynı oturumların komşu bloklarından geldiği için genellemenin kanıtı
  değildir; açık hava sonucu gerçek genelleme ölçüsüdür.
- **Cihaza göre:** iki cihaz aynı oturumu kaydettiği için sonuçlar bağımsız değildir; cihaz başına 35+35 pencere →
  geniş hata payı (bir pencere ≈ 3 puan).
- **Sürekli açık hava ölçümü** (bilgi amaçlı, ayar girdisi değil; 0,25 s adımla, gerçek alarm mantığıyla, FP32):
  bilerek drone kapalı kaydedilen 6 dakikalık açık hava bölümünde kurulu model zamanın %53'ünde (DJI) ve %41'inde
  (iPhone) alarm durumundaydı (stage2_02: %67 / %63; full_02: ≤ %3 ama uçuşlarda hiç alarm yok). Uçuşlarda drone
  süresinin %69–100'ünde alarm.
- **Uzak menzil / belirsiz dilim** (açık hava 107,5–113,5 s, cihaz başına 6 pencere; başlık metriğine dahil değil;
  FP32): kurulu model DJI mikrofonda 6/6, iPhone'da 1/6 pencereyi drone saydı; full_02 ikisinde de 0/6.
- **FP32 ↔ INT8:** derleme kapısı (ITU ARIS test bölümü, 501 pencere) F1 0,9782 / 0,9782 (fark 0,00 puan), logit
  kosinüs 0,9994, karar uyumu %99,6. Jüri test setinde tüm set F1 FP32 0,835 / INT8 0,832.

**Dürüst değerlendirme.** Kurulu model açık havadaki drone'u buluyor (duyarlılık 0 → 0,74) ve başlık F1'i 0,746'dan
0,832'ye çıktı; ancak açık hava arka planında yanlış pozitif hâlâ %17–37 ve sürekli ölçümde drone yokken zamanın
%41–53'ünde alarm var: hedefimiz olan %2'nin çok üstünde, sistem açık havada bu hâliyle kullanılabilir değil. Olası
neden: eğitimdeki tek kendi-mikrofon arka planı sessiz kapalı salon; gerçek açık hava arka planı bu mikrofonlarla
hiç görülmedi (gürültü karıştırma bunu yalnızca kısmen telafi ediyor). Doğrulama kümesinde kendi mikrofonlarımızla
açık hava arka planı olmadığı için bu hata doğrulamada görünmüyor; eşiği test setine bakarak değiştirmedik ve tek
bir yapılandırma denedik. 3. aşama (oda arka planları, aşağıda) denendi ama test setinde gerilediği için
kurulmadı; asıl ihtiyaç farklı mekânlarda, demo mikrofonuyla, drone kapalı ve drone açık kayıtlar. Makalelerin
bildirdiği dengeli doğruluk (ITU ARIS %99,2, DJI Flip 0,917) farklı değerlendirme kurulumlarıyla elde edildi;
doğrudan karşılaştırılamaz.

**Kartta canlı test (20.12.2026, kurulu model, Lark M2, 7 dk, `src/canli.py`).** Çıkarım tamamen TIDL üzerinde
(`TIDLExecutionProvider`), karar başına ~30 ms, 7 dakikada 0 xrun (ses kaybı yok). Gerçek DJI Mini 5 Pro uçuşu
hemen algılandı (p 0,99–1,00). Fan ve saç kurutma makinesinde alarm yoktu; telefondan çalınan drone sesine tepki
zayıftı. **Ancak gerçekten sessiz bir odada ilk 60 saniyede zamanın ~%80'inde yanlış alarm** görüldü. Aynı gün aynı
odada üç cihazla (DJI, iPhone, Lark; Lark kaydı kartta değil, ayrı bir cihazda alındı) alınan 17 dakikalık drone'suz kayıtta ise
aynı model sessiz odada **hiç** alarm vermedi (üç cihazda %0), fan ve saç kurutmada verdi (aşağıdaki tablo).

**Sessiz oda alarmının nedeni ve çözümü (20.12.2026).** Sessiz oda, `canli.py` ile birebir aynı yakalama yolundan
(`plughw`, 48 kHz → 16 kHz) kartta 60 s kaydedildi; alarm çevrim dışı olarak yeniden üretildi (zamanın ~%70'i). Neden
**giriş seviyesi**: Lark alıcısı kartta sessiz odayı pencere başına ~−64 dBFS (medyan) verir; bu, eğitim verisindeki
seviyelerin çok altındadır ve log-mel + sabit normalizasyon kullanan model bu düzeyde güvenilir değildir (aynı kayıt
+20 dB yükseltilince alarm %6'ya iner; dijital sessizlik ve −90…−40 dBFS beyaz gürültüde alarm yoktur). Çözüm:
canlı uygulamaya **enerji kapısı** eklendi (`--sessiz-esik`, varsayılan −60 dBFS): RMS'i eşiğin altındaki pencere
modele gönderilmez, p = 0 sayılır; k-of-n + histerezis kuralı aynen çalışır. Sonuçlar (TIDL, canlı uygulamayla aynı
pencereleme):

| | Kapı yok | Kapı −60 dBFS |
|---|---|---|
| Kartta kaydedilmiş sessiz oda (60 s), alarmda geçen süre | %66,8 | %2,0 |
| Kartta canlı sessiz oda (60 s, Lark M2) | — | 0 alarm |
| Test seti drone pencereleri, eşiğin altında kalan | — | %2,1 (yalnız DJI Flip) |
| DJI Flip drone klipleri, alarmda geçen süre | %93,6 | %87,7 |

Kapı yalnızca canlı uygulamadadır (`src/canli.py`, `src/canli_ekran.py`); jüri değerlendirmesi (`src/degerlendir.py`)
değişmedi, test seti sonuçları aynıdır. Daha sağlam bir çözüm, kartta kaydedilmiş sessiz oda negatifleri ve rastgele
kazanç artırmasıyla yeniden eğitimdir.

**3. aşama denemesi (20.12.2026, kurulmadı).** Aynı 17 dakikalık oda oturumu (üç cihaz aynı anda, drone yok;
cihaz başına sessiz oda + kart ve dizüstü açık 5,0 dk, fan 4,1 dk, saç kurutma 2,4 dk, dizüstü hoparlöründen çalınan
sokak/motosiklet/yağmur/kuş sesi 4,4 dk; konuşma 5,7 s atıldı) cihaz başına ayrı arka plan kaynağı (`oda_dji`,
`oda_iphone`, `oda_lark`; hoparlör bölümü `oda_replay_*`, yalnızca eğitim) olarak eklendi; `stage2b_01`'den aynı
tarifle (yığının %68'i kamuya açık veri, öğrenme oranı 1e-4, erken durdurma, Freq-MixStyle, cihaz artırması)
eğitildi. Doğrulama: her cihazda aynı anlar — bir sessiz oda bloğu (60 s), bir fan bloğu (1,2 m, 80 s), bir saç
kurutma bloğu (50 s). Eşik yine yalnızca geniş doğrulamada seçildi (t_on 0,670; DJI Flip belirledi). Hücreler:
test seti F1 / duyarlılık / YP (FP32, aynı 490 pencere); oda: gerçek alarm kuralıyla alarmda geçen süre
(DJI / iPhone / Lark).

| | stage2b_01 (kurulu) | stage3_01 (denendi) |
|---|---|---|
| Test seti, tümü | 0,835 / 0,821 / %14 | 0,803 / 0,754 / %12 |
| ITU ARIS | 0,977 / 0,956 / %0 | 0,977 / 0,956 / %0 |
| DJI Flip | 0,763 / 0,725 / %18 | 0,742 / 0,700 / %19 |
| Açık hava, DJI mikrofon | 0,720 / 0,771 / %37 | 0,562 / 0,514 / %31 |
| Açık hava, iPhone | 0,754 / 0,743 / %23 | 0,700 / 0,600 / %11 |
| Oda doğrulama: sessiz oda | %0 / %0 / %0 | %0 / %0 / %0 |
| Oda doğrulama: fan 1,2 m | %82 / %14 / %73 | %0 / %0 / %0 |
| Oda doğrulama: saç kurutma | %81 / %0 / %0 | %0 / %0 / %0 |

Oda yanlış alarmları kayboldu; ancak oda doğrulama blokları eğitim bloklarıyla aynı oturumdan ve aynı fandan
geldiği için bu iyimser bir sonuçtur. Tamamen ayrı tutulan test setinde açık hava drone duyarlılığı 0,76'dan
0,56'ya düştü (başlık F1 −3,2 puan). Önceden belirlenen kurala göre (test tablosunda anlamlı düşüş varsa kurma)
`stage2b_01` kurulu kaldı.

**Sınırlılıklar:** tek drone modeli (DJI Mini 5 Pro); kendi eğitim verimiz yalnızca kapalı salonda (yankılı, yakın
alan); açık hava testi kısa (tek oturum, 15,6 dk) ve iki cihaz aynı anları kaydetti; açık havada yüksek yanlış alarm;
uzak menzil yalnızca 6 s; demo mikrofonu Lark M2 ile hiç drone kaydımız yok; kartta sessiz odadaki yanlış alarm
enerji kapısıyla büyük ölçüde giderildi (yukarıda). Hukuki not: kapalı alandaki uçuşlar SHT-İHA 2026 Madde 2(2)(b) kapsamında yapıldı.

## Demo videosu

**Video:** https://youtu.be/Ki8L0yUZsTA

Karta yalnızca klavye, fare, ekran, güç ve Lark M2 kablosuz mikrofonun alıcısı bağlı; kartta Wi-Fi yok (internet
kapalı). Uygulama terminalden başlatılıyor. Saç kurutma makinesi → alarm yok; telefondan (YouTube) çalınan drone
sesi → alarm; gerçek drone uçuşu → alarm; drone inince alarm kapanıyor.

Videoda kart üzerindeki tam ekran demo ekranı (`src/canli_ekran.py`) kullanıldı: büyük durum paneli (SESSİZ / DRONE
ALARMI), drone olasılığı p ve t_on eşiği, giriş seviyesi ve enerji kapısı, son 30 saniyenin p grafiği (alarm ve kapı
bölgeleri işaretli), TIDL sağlayıcısı, karar başına işlem süresi, xrun sayısı, internet durumu ve "Ses kaydedilmiyor"
göstergesi. Sayfa yalnızca 127.0.0.1 üzerinden sayısal değerleri alır; ses kaydedilmez ve hiçbir yere gönderilmez.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

- **Claude:** planlama, veri seti ve lisans araştırması, risk değerlendirmesi.
- **Claude Code:** kodlama (öznitelik çıkarımı, eğitim, derleme ve değerlendirme betikleri), testler, belgeler ve
  kendi kayıtlarımızın etiketleme önerisi (spektrogram/harmonik ipucu betikleri; bantlar kaydı alan kişi tarafından
  gözden geçirilip onaylandı), kartın canlı yakalama zincirinin tanısı (sessiz oda alarmı), enerji kapısı ve demo
  ekranı.
Tüm kararlar ve sonuçlar takım tarafından gözden geçirilmiştir.

## Takım ve lisans

- **Takım:** ATI-GEM (proje: KulakNöbet; klasör adı `takimlar/kulaknobet`)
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
    PyTorch (BSD-3-Clause, yalnızca eğitimde), SciPy (BSD-3-Clause) ve Silero VAD (MIT; konuşma bölümlerini atmak
    için, yalnızca etiketlemede), ffmpeg (yalnızca PC'de kayıt dosyalarını çözmek için). Kart üzerinde bunlardan
    yalnızca NumPy ve TI'nin ONNX Runtime'ı kullanılır.
  - Kendi kayıtlarımız (18.12.2026, DJI Mini 5 Pro; DJI kablosuz mikrofon + iPhone 14 Pro) — MIT.
  - Kendi oda kaydımız (20.12.2026, drone yok; DJI kablosuz mikrofon + iPhone 14 Pro + Hollyland Lark M2) — MIT;
    yalnızca kurulmayan 3. aşama denemesinde kullanıldı.
