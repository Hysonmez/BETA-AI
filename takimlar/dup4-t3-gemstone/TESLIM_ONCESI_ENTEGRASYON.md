# Teslim öncesi entegrasyon raporu

Tarih: 19 Aralık 2026. Dal: `feature/final-improvements`. Commit, push, merge ve PR yapılmadı. 8794 ve 8795 açık bırakıldı. Yeni eğitim başlatılmadı. Yeni V22 üretime alınmadı.

Bu rapor yerel ölçümdür. O1 kartı bu oturumda kullanılmadı. Sentetik kare fiziksel montaj değildir.

## Şartname ve sözleşme

Okunan kaynaklar: takım `AGENTS.md`, `rules/`, `skills/competition-compliance/SKILL.md`, `docs/EVALUATION_PROTOCOL.md`, `docs/DATA_CONTRACT.md`, `docs/ALGORITHMS.md`, CDN şartname PDF ve `https://mth.tc/T3GS-EdgeAI`.

Ayrılan maddeler:

- Şartname bölüm 5: takım metriği kendisi seçer ve gerekçesini yazar. Jüri `degerlendir.sh` ve `sonuc.json` bekler.
- Takım protokolü karar Micro F1 hedefler. İnsan doğrulamalı sıralı `expected.json` olmadığı için resmi karar skoru yazılmadı.
- Kutu F1, karar Micro F1 ve sentetik sonuç ayrı tutuldu.
- CDN PDF teslimi form ve fork bağlantısıdır. `mth.tc` v1.3 metni ayrıca “ana repoya pr atılması gerekmektedir” der. Çelişkide şartname PDF geçerlidir. Takım kuralı `rules/competition.md` form teslimini esas alır.
- Forumda ayrı bir “Sıkça Sorulan Sorular” başlığı bu taramada görünmedi. Kategori listesi tek tek sorulardan oluşuyor. SSS metni şartname maddesi gibi kullanılmadı.

## Aşama 1 — UNKNOWN

Önce, varsayılan `configs/yuva_kalibrasyon.json` ile:

| Küme | Kare | Pul ve segman UNKNOWN |
| --- | --- | --- |
| Test | 78 | 78 |
| Üretim | 15 | 15 |
| Bağımsız | 34 | 34 |

Kök neden YOLO’nun her kareyi kaçırması değildir. Varsayılan profilde yuva geometrisi boştur. `yuva` “Kalibre edilmis yuva geometrisi yok” der, kutuyu siler, Observation UNKNOWN gider, karar motoru E01 yazamaz.

Sonra dosya adındaki kamera numarası kendi profilini seçer. `c01` → `on-capraz15`. `k03` → `sabit-roi-k03`. `T01` gibi numarasız kare profil almaz.

| Küme | Önce | Sonra | Azalma |
| --- | --- | --- | --- |
| Test | 78 | 54 | 24 |
| Üretim | 15 | 11 | 4 |
| Bağımsız | 34 | 34 | 0 |

Kalan UNKNOWN uydurma FULL veya MISSING yapılmadı.

- c01 karelerinde segman 78/78 UNKNOWN. Gerekçe: “Referans govdesi hedef goruntuyle eslesmiyor.” `c01.json` kontrol merkezi y=721.8, görüntü 640 piksel. Kontrol diski kadraj dışındadır. V21 bu 78 karede segman kutusu üretmedi.
- c01 pul: 38 karede kutu yuvada, 40 karede aynı referans gerekçesi.
- Bağımsız v24 kareleri `T01.jpg` adını taşır. Kamera profili karıştırılmadı.

Kare kayıtları `gelistirme/unknown_kok.json` içindedir.

## Aşama 2 — Kalibrasyon

Kullanılan doğrulanabilir profiller:

- `configs/sabit_roi_k03.json`: pul ayrımı var, segman ve kapak ayrımı yok.
- `gelistirme/v20/on-gorunum/profiller/c00.json`–`c04.json`: sentetik, fiziksel ölçüm değil.
- Referanslar `gelistirme/v20/on-gorunum/referans/`. Bağımsız test görüntüsü kalibrasyona alınmadı.

Kamera profilleri birbirine uygulanmadı. Görünmeyen parça ve kapak altı parça otomatik MISSING yazılmadı.

Geçerli profil yoksa aday araç: `gelistirme/yuva_kalibre.py` ve `ui/kalibrasyon.html`. Aday `dogrulanmis: false` kalır. Mevcut profillerin üzerine yazılmaz. 8795 yeniden başlatılmadığı için çalışan ekran eski süreci kullanır.

c01 kontrol noktasının kadraj dışında kalması kanıtlandı. Yeni kontrol noktası uydurulmadı. Eşik değiştirilmedi.

## Aşama 3 — Reçete ve karar

Üretim reçetesi `configs/assembly_recipe.json` duruyor: `UNVERIFIED`, bağımlılık yok, sıra boş, `production_plan_allowed` false, `bearing_gap` ölçülmedi. Fiziksel form sırayı doğrulamadığı için üretim reçetesi açılmadı.

Doğrulama reçetesi `tests/fixtures/assembly_recipe_test.json` temsilîdir. Sıra: mil, rulman, pul, segman, kapak. Bağımlılık temsilîdir. Kapak kapalıyken segman yuvasına erişim temsilî kısıttır. Bu fiziksel doğrulama değildir.

Kanıt:

- E01: iki tutarlı görünür yokluk ve beklenen sıra. Tek kare yetmez.
- E02: ölçülmüş tolerans ve `gap_mm` yoksa yazılmaz.
- E03: `docs/ALGORITHMS.md` sonraki parça görünür ve öncül görünür yoksa yazar. İki gözlem kuralı zaten vardır. Ayrı bir zaman kapısı sözleşmeye eklenmedi.
- E04: kapatma önkoşulu doğrulanmadan yazılmaz.

`k03_eksik_pul_T02.jpg`: k03 profili pul yuvasını boş, segmanı dolu okudu. İkinci tutarlı karede pul MISSING, segman FULL. Temsilî reçete E01 ve E03 birlikte yazdı. Aynı kareler üretim reçetesinde kod üretmedi. Dosya adı yer gerçeği sayılmadı. `k03_eksik_pul_T03` ve `T04` üzerinde pul kutusu yeniden göründü.

## Aşama 4 — MCRA ve Verify

Görüntü zinciri k03 eksik pulda E01+E03 sonrası `NO_VALID_PLAN` / `e03_kanit_yok` verdi. Kapak yuvası ayrımı yok. YOLO kapağı kadrajın üstünde görüyor; kapak ROI merkezi bu kutunun içinde değil. Kapak durumu UNKNOWN kalınca segman sökümü kanıtlanamaz. Kapalı kapak kısıtı gevşetilmedi.

Temsilî birim testlerinde kapak MISSING ve segman eksikken minimum plan `INSTALL circlip` oldu. Kapak FULL iken aynı E03 `e03_kanit_yok` kaldı.

Verify, yeni gözlem olmadan SUCCESS yazmadı:

- SUCCESS: yeni `frame_006`, `gercek_basari` false, temsilî.
- FAILED: E01 sürüyor.
- UNVERIFIED: eski gözlem ve üretim kapısı.

Görüntü zinciri PLAN_FOUND üretmediği için Verify görüntüye uygulanmadı.

## Aşama 5 — Karar test seti

`test-seti/` kutu seti duruyor: 301 görüntü, `goruntuler/` ve `etiketler/`. Sıralı karar oturumu bu klasöre yazılmadı; jüri kutu yolu bozulmadı.

İnceleme kopyası `gelistirme/karar-testi/` altında `frames/` ve `manifest.json` taşır. `expected.json` yazılmadı. 13 kare `gelistirme/inceleme/liste.json` ve kontak sayfalarındadır. Eğitim, doğrulama, kutu testi ve bu inceleme kareleri arasında aynı bayt özeti bulunmadı.

Karar Micro F1 ölçülmedi.

## Aşama 6 — V21 ve eski V22

Seçim verisi doğrulama kümesidir: `gelistirme/v21/veri/images/val`, 94 görüntü, eşik 0.5. Bağımsız test eşiği değiştirilmedi. Üretim modeli değişmedi.

| | V21 | Eski V22 |
| --- | --- | --- |
| Kutu F1 | 0.9373 | 0.9222 |
| Pul F1 | 0.9106 | 0.9091 |
| Segman F1 | 0.9767 | 0.9440 |
| Yanlış kutu / kaçan | 14 / 30 | 22 / 33 |
| FPS, yerel CPU | 47.78 | 45.37 |
| Ortalama / P95 ms | 20.93 / 24.02 | 22.04 / 38.09 |
| RAM bayt | 343998464 | 355381248 |

Yanlış boş ve yanlış dolu, kutu FN ve FP olarak durur. Yuva doluluk yer gerçeği olmadığı için karar UNKNOWN ayrıca yazılır. Aynı c01 doğru montaj geliştirmesinde her iki modelde de pul+segman UNKNOWN 1/3 kaldı; segman V21’de 3/3, eski V22’de 1/3 UNKNOWN. Bu karar Micro F1 değildir.

Daha önce açılmış bağımsız testler model seçimine alınmadı. Öneri: geliştirme modeli V21 kalsın. Jüri modeli V19 kalsın. Yeni V22 üretime alınmasın.

## Aşama 7 — Jüri

`degerlendir.sh` V19 yolunu korur. `TEST_SETI`, `TAKIM_DIZINI` ve `CIKTI_DIZINI` yoksa durur ve takım klasörüne geçer. Git bash sözdizimi geçti. Windows `olcum/kontrol.py` yolu WSL bash’e ters bölüleri yedirerek düştü; bu, betik sözdizimi hatası olarak doğrulanmadı.

Yerel V19 kutu F1: 0.99884, 301 görüntü, 1296/2/1, `o1_olcumu` 0. Bu karar Micro F1 değildir. `calistir_v13.py` resmi karar `sonuc.json` yazmaz; bağımsız fiziksel oturum ve doğrulanmış reçete yoktur.

## Aşama 8 — O1

18 Aralık kaydı V19’dur. 19 Aralık kaydı karttaki ayrı V21 özetini `b7e99013...` taşır. Güncel geliştirme V21 özeti `9153252f...` ayrıdır. Eski sonuç güncel model sonucu gibi yazılmadı. Arşivler silinmedi.

Kart komutları `gelistirme/O1_KART_KOMUTLARI.md`, özetler `gelistirme/O1_SHA256.json`. TIDL sağlayıcı adı önceki kart kaydında listelenmişti. Derleme yok, `tidl_aktif` false.

## Aşama 9 — Teslim denetimi

| Madde | Durum |
| --- | --- |
| Türkçe README | TAMAM |
| Takım klasör yapısı | TAMAM |
| GitHub kullanıcı adları | EKSİK |
| Üçüncü taraf lisansları | KISMİ |
| Veri kaynakları | KISMİ |
| Model lisansı | KISMİ |
| Eğitim bilgileri | TAMAM |
| Bağımsız karar test seti | EKSİK |
| Başarı metriği | KISMİ |
| Çevrimdışı çalışma | KISMİ |
| Gerçek kamera | EKSİK |
| O1 ölçümleri | KISMİ |
| Demo videosu | EKSİK |
| Fork, form ve PR | DOĞRULANAMADI |

## Aşama 10 — Sorular

1. UNKNOWN pul ve segman birlikte: test 78’den 54’e, üretim 15’ten 11’e indi. Bağımsız 34 aynı kaldı. Segman UNKNOWN c01’de inmedi.
2. İnsan etiketli gerçek montaj hatası sayısı ölçülmedi. Temsilî k03 zincirinde T02, boş pul yuvası ve dolu segman kanıtıyla E01 ve E03 üretti. Bu resmi skor değildir.
3. E01 iki görünür yokluk ister. E02 ölçülmüş boşluk ister. E03 görünür öncül yokluğu ister. E04 doğrulanmış kapatma ister. Üretim reçetesi bu kodları yazmaz.
4. Görüntüdeki E03 için MCRA geçerli plan üretmedi. Temsilî kapak açık senaryoda plan üretildi.
5. Verify yeni gözlemle SUCCESS yazdı. Eski gözlem UNVERIFIED kaldı. Temsilî SUCCESS gerçek başarı değildir.
6. Karar Micro F1 ölçülemedi.
7. Geliştirme için V21 önerilir. Jüri V19 kalır. Yeni V22 önerilmez.
8. O1 paketinde kart koşusu, güncel V21 kart özeti, kamera, TIDL derlemesi ve karar `expected.json` eksiktir.
9. Teslimi engelleyenler: demo videosu, GitHub kullanıcı adları, fiziksel bağımsız karar seti, güncel O1 ölçümü, gerçek kamera kanıtı.
10. İnsan işi: kontak sayfalarını doğrulamak, numarasız kamera için referanstan kalibrasyon, fiziksel form, kart komutları, demo videosu, kullanıcı adları.

## Değişen dosyalar

- `src/vision/profil_sec.py`
- `src/vision/modul.py`
- `src/vision/oynatici.py`
- `degerlendir.sh`
- `gelistirme/yuva_kalibre.py`
- `gelistirme/unknown_kok.py`
- `gelistirme/unknown_kok.json`
- `gelistirme/entegrasyon_olc.py`
- `gelistirme/entegrasyon_sonuc/olcum.json`
- `gelistirme/entegrasyon_sonuc/verify.json`
- `gelistirme/entegrasyon_sonuc/ozet.json`
- `gelistirme/karar_inceleme.py`
- `gelistirme/karar-testi/`
- `gelistirme/inceleme/`
- `gelistirme/juri_yerel/sonuc.json`
- `gelistirme/O1_KART_KOMUTLARI.md`
- `gelistirme/O1_SHA256.json`
- `ui/kalibrasyon.html`
- `tests/test_profil_sec.py`
- `tests/test_yuva_kalibre.py`
- `tests/test_k03_karar.py`
- `TESLIM_ONCESI_ENTEGRASYON.md`

Tüm mevcut testler ve eklenen regresyonlar geçti.
