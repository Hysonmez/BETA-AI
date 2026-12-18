# AQUA V5.2 · Gölge ve parlama kontrolü

T3 Gemstone O1-03 · 18 Aralık 2026 · Aynı AQUA-Net ağı, aynı TIDL8 derlemesi. Değişiklikler standart moddaki görüntü işleme ve takip adımlarındadır. [Önceki rapor](../o1-03/README.md).

## Ne değişti?

1. [Optik filtre](../../src/optik.py) her dikey şeritte aday satırın üst ve alt komşularını karşılaştırır. Her iki bölgeden daha parlak, dar bir çıkıntıyı sınırlı bir koyu çizgiye dönüştürür. Böylece eğitilmiş ağın algıladığı çizgi yönüne yaklaşır. Ağ her karede bir kez çağrılır.
2. İki tarafta aynı tona dönen ince bir iz veya yavaş renk değişimiyle birlikte sert bir kararma varsa ilgili ağ tepelerini eler. Hedef güvenilir aday kalmadığında eski ölçümü tekrarlamamak. Aynı görünümü verebilen renkli ışık, köpük ve gerçek yüzeyler tek kareden kesin ayrılamaz.
3. [Süreklilik kontrolü](../../src/dogrulama.py) standart panel ve çevrimdışı testte aynı kuralla çalışır. Zayıf adaylar ve yeni bir akışta eşik üzerindeki adaylar için art arda üç uyumlu kare aranır. Yüksek adayda arayüz doğrulama mesajı verir. Ölçüm 5 Hz iken kararlı başlangıç yaklaşık 0,4 sn sürer. Giriş kesilirse süre uzayabilir. Ölçümler arasındaki boşluk 1,5 sn’yi aşarsa eski alarm durumu sıfırlanır. Takip edilen yükselişte eşik geçişinde tekrar başlangıç beklenmez.

## 500 karelik regresyon

[Resmî betik durumu](durum.json) · [TIDL8](sonuc.json) · [TI ortamı](ortam.json) · [CPU](cpu.json) · [CPU ortamı](cpu-ortam.json) · [Aday manifestosu](aday.sha256)

O1 üzerinde orijinal betik, ağ erişimi kapalıyken 500 TIDL çağrısını doğruladı. CPU’ya geri dönüş olmadı. CPU ayrıca doğrudan aynı değerlendirme betiğiyle çalıştırıldı. İki motor da 430 görünür karede ±0,5 cm toleransını sağladı. On kapalı ve 60 kuru karede sahte ölçüm yoktu. İki geçiş önceden uyarıldı. Yanlış olay yoktu. Bu yedi dizi hata ayıklamada kullanıldı, bağımsız doğrulama değildir.

| Standart mod | Ortalama ms | p95 ms | İşlem kare/sn |
|---|---:|---:|---:|
| CPU | 22,17 | 22,87 | 45,10 |
| TIDL8 | 10,45 | 11,01 | 95,70 |

## Tek karede ek sınamalar

[Üretici ve ölçüm kodu](../../training/optik_kiyas.py) · [CPU sayımları](optik-cpu.json) · [TIDL8 sayımları](optik-tidl8.json)

İki sürüm ve iki motor aynı 1.140 kareyi işledi. İlk iki gruptaki hatalar geliştirme sırasında görüldü. Üçüncü grup optik kod sabitlendikten sonra farklı bir üreticiyle oluşturuldu. Sonraki takip kontrolü tek kare karşılaştırmasına girmez. Gerçek suda genelleme iddiası yoktur. İlk grupta ±0,3 cm, diğerlerinde ±0,5 cm tolerans kullanıldı. Susuz karelerde düşük sayı daha iyidir. Görünür karelerde okuma yoksa isabet verilmez.

### Önceki 500 zor görüntü

| Senaryo | Kare | Ölçüt | CPU 5.1 → 5.2 | TIDL8 5.1 → 5.2 |
|---|---:|---|---:|---:|
| K1a gölge | 50 | Sahte ölçüm | 0 → 0 | 0 → 0 |
| K1b kenar | 50 | Sahte ölçüm | 48 → 0 | 47 → 0 |
| K1c çizgi | 50 | Sahte ölçüm | 50 → 0 | 50 → 0 |
| K2 parlak | 50 | İsabet | 0 → 50 | 0 → 50 |
| K3 loş | 50 | İsabet | 50 → 50 | 49 → 49 |
| K4 kırılma | 50 | İsabet | 7 → 6 | 1 → 0 |
| K5 iz | 50 | İsabet | 4 → 0 | 3 → 0 |
| K6 etiket | 50 | Sahte ölçüm | 0 → 0 | 0 → 0 |
| K7 köpük | 50 | İsabet | 0 → 18 | 0 → 13 |
| K8 ince | 50 | İsabet | 31 → 31 | 31 → 31 |

### 384 farklı ışık ve eğim örneği

| Senaryo | Kare | Ölçüt | CPU 5.1 → 5.2 | TIDL8 5.1 → 5.2 |
|---|---:|---|---:|---:|
| ince iz | 64 | Sahte ölçüm | 61 → 2 | 61 → 2 |
| gölge kenarı | 64 | Sahte ölçüm | 51 → 2 | 51 → 2 |
| renkli gölge | 64 | Sahte ölçüm | 59 → 20 | 58 → 20 |
| parlama | 64 | İsabet | 49 → 61 | 49 → 61 |
| parlama ve iz | 64 | İsabet | 25 → 58 | 23 → 57 |
| düşük kontrast | 64 | İsabet | 64 → 57 | 64 → 57 |

### Optik filtre sabitlendikten sonra üretilen 256 görüntü

| Senaryo | Kare | Ölçüt | CPU 5.1 → 5.2 | TIDL8 5.1 → 5.2 |
|---|---:|---|---:|---:|
| gölge | 64 | Sahte ölçüm | 49 → 12 | 47 → 10 |
| yansıma | 64 | İsabet | 6 → 60 | 7 → 60 |
| normal | 64 | İsabet | 64 → 64 | 64 → 64 |
| renkli gölge | 64 | Sahte ölçüm | 58 → 32 | 56 → 29 |


## Özel gerçek kayıtların yerel kontrolü

[A1 kuru kap](a1-mac.json) · [A kayıtları](mac-kuru.json) · [B kayıtları](mac-kismi.json)

Kuru kap videosunun 273 karesini Mac’te **referans olmadan** çalıştırdık. V5.1’de 19 ham aday, 17 gösterilen seviye ve 9 eşik alarmı karesi vardı. Yalnız optik filtre eklendiğinde 20 ham aday, 18 seviye ve 13 alarm karesi çıktı. Bu sorun üzerine süreklilik kontrolü eklendi. V5.2’de 20 adayın 8’i seviye olarak gösterildi, eşik ve ön uyarı karelerinin sayısı sıfıra indi. Dokuz alarm karesi dokuz bağımsız olay anlamına gelmez. Bu video geliştirme kaydıdır.

Aynı deneyin **boş kap referansı ile** ölçülebilen 257 karesinde iki sürüm de seviye vermedi. Sabit düzende başlangıçta kap boşsa referans almayı öneriyoruz. Beş özel kayıt dört fiziksel deneye aittir. Referanslı modda V5.2 yerel kararları V5.1 kart CPU kayıtlarıyla eşleşti. Bu deney için video veya ses yeniden karta gönderilmedi. Eski B1 demosu ve 30 dakikalık test V5.1 referanslı yola aittir.

## Yeniden üretme

Takım klasöründe çalıştırın. Son komut izinli O1 ortamı gerektirir. Test kümesi ve model dosya özetleri [V5.1](../o1-03/resmi-ortam.json) ile karşılaştırılabilir. Ölçümden sonra rapor ve test çıktıları eklendiği için son ZIP’in dosya listesi ile ölçüm anındaki liste farklıdır.

```bash
python3 -B training/rapor_dogrula.py
python3 -B -m unittest discover -s tests
python3 -B training/optik_kiyas.py optik-cpu.json
sudo bash -c 'source /opt/t3-edgeai-env && python3 -B training/optik_kiyas.py optik-tidl8.json --motor tidl8'
```

O1-03 üzerinde 11 optik ve takip testi geçti. Yerel 96 senaryodan 94’ü geçti. Dalgalı dolum ve aralıklı dolumda zamanında ön uyarıyla ilgili önceki iki bilinen hata sürüyor.
